"""
eval_visualize.py — Evaluate and compare multiple Magnus PPO checkpoints.

Usage (CLI):
    python eval_visualize.py --checkpoints checkpoints/iter_20 checkpoints/iter_60 \
        --episodes 10 --out plots/

Usage (notebook):
    from eval_visualize import evaluate_checkpoints, plot_comparison
    results = evaluate_checkpoints(["checkpoints/iter_20", "checkpoints/iter_60"], n_episodes=10)
    plot_comparison(results, out_dir="plots/")

Assumes:
    - envs/jsbsim_env.py defines JSBSimEnv with the info dict populated as in
      the version updated alongside this script (altitude_ft, reward_components).
    - Checkpoints are Ray RLlib PPO checkpoints saved via algo.save(), matching
      train_ppo_scaled.py (edit `load_policy` if using a different framework).
"""

import argparse
import json
import os
import sys
from collections import defaultdict, deque
import csv

import numpy as np
import matplotlib.pyplot as plt

# Silence Ray/RLlib's own console spam (env worker startup logs, deprecation
# warnings) so only this script's own print statements show up.
os.environ.setdefault("RAY_DEDUP_LOGS", "1")

# Add project root to sys.path so `envs.jsbsim_env` is importable regardless
# of where this script is invoked from (mirrors train_ppo_scaled.py).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- Project-specific imports ---
from envs.jsbsim_env import JSBSimEnv  # noqa: E402
from envs.rc_env import RCEnv  # noqa: E402
from baron.advisor import Baron  # noqa: E402
from envs.baron_wrapper import BaronWrapper  # noqa: E402

# Ray/RLlib is optional at import time so this file can be inspected/tested
# without a full Ray install.
try:
    import torch
    from ray.rllib.algorithms.algorithm import Algorithm
    from ray.rllib.core.columns import Columns
    import ray
    ray.init(log_to_driver=False, logging_level="ERROR", include_dashboard=False)
    _HAS_RLLIB = True
except ImportError:
    _HAS_RLLIB = False


# Keys we track per timestep across every episode. "pitch"/"roll" come from
# obs (converted rad -> deg); "airspeed"/"aoa" come straight from obs (already
# in kts/deg); "altitude" isn't in the observation, so it's read from info.
STATE_KEYS = ["pitch", "roll", "airspeed", "aoa", "altitude", "elevator", "aileron", "rudder", "p", "r", "q"]
# Must match the keys in JSBSimEnv._compute_reward's returned components dict.
REWARD_KEYS = ["alpha_shaping", "bank_shaping", "pitch_barrier", "departure_penalty", "terminal_bonus"]

# obs layout, per JSBSimEnv: [phi, theta, psi, p, q, r, alpha, beta, vc]
OBS_PHI_IDX = 0
OBS_THETA_IDX = 1
OBS_ALPHA_IDX = 6
OBS_VC_IDX = 8
# Nominal sensor noise (1-sigma) per obs channel:
# [phi, theta, psi (rad), p, q, r (rad/s), alpha, beta (deg), vc (kts)]
OBS_NOISE_STD = np.array([0.009, 0.009, 0.009, 0.02, 0.02, 0.02, 1.0, 1.0, 1.0], dtype=np.float32)

def load_policy(checkpoint_path):
    """Load an RLlib PPO policy from a checkpoint directory."""
    if not _HAS_RLLIB:
        raise RuntimeError(
            "ray[rllib] not installed. `pip install 'ray[rllib]'` or adapt "
            "load_policy() to your checkpoint format."
        )
    # Algorithm.from_checkpoint hands the path to pyarrow's FileSystem.from_uri,
    # which errors on relative paths ("URI has empty scheme") -- resolve to an
    # absolute path first so both relative and absolute inputs work.
    checkpoint_path = os.path.abspath(checkpoint_path)
    algo = Algorithm.from_checkpoint(checkpoint_path)
    return algo


def get_action(module, obs, deterministic=True):
    """Compute one action from an RLModule (new RLlib API stack) for a
    single observation. Replaces the deprecated
    Algorithm.compute_single_action / get_policy path, which no longer
    exists on this RLlib version.
    """
    obs_batch = {Columns.OBS: torch.from_numpy(obs).float().unsqueeze(0)}
    fwd_out = module.forward_inference(obs_batch)
    action_dist_cls = module.get_inference_action_dist_cls()
    action_dist = action_dist_cls.from_logits(fwd_out[Columns.ACTION_DIST_INPUTS])
    if deterministic:
        action_dist = action_dist.to_deterministic()
    action = action_dist.sample()[0].detach().numpy()
    return action


def rollout_episode(module, env, deterministic=True, max_steps=2000,
                    obs_noise=0.0, latency_steps=0, rng=None, obs_gain=None,
                    obs_latency_steps=0, obs_bias_deg=0.0, obs_bias_rate=0.0):
    """Run one episode, returning a dict of per-step traces plus outcome info.

    Reads pitch/roll/airspeed/aoa from `obs` (per JSBSimEnv's fixed layout),
    altitude and reward_components from `info` (added in jsbsim_env.py).
    """
    obs, info = env.reset()
    spawn_params = info.get("spawn_params", {})
    trace = {k: [] for k in STATE_KEYS}
    reward_trace = {k: [] for k in REWARD_KEYS}
    total_reward = 0.0
    termination_reason = "truncated"
    started_departed = info.get("started_departed", None)
    ever_departed = False
    departure_step = 0 if started_departed else None
    recovery_step = None
    unrecoverable_axis = None

    noise_std = OBS_NOISE_STD * obs_noise
    bias_rad = ((rng if rng is not None else np.random.default_rng()).uniform(-1, 1, 2)
                * np.deg2rad(obs_bias_deg)) if obs_bias_deg > 0 else None
    rate_sign = ((rng if rng is not None else np.random.default_rng()).choice([-1.0, 1.0], 2)
                 if obs_bias_rate > 0 else None)
    action_queue = None
    obs_queue = None
    baron = Baron() if hasattr(env.unwrapped, "fdm") else None
    baron_msgs = []

    for _ in range(max_steps):
        policy_obs = obs
        if obs_latency_steps > 0:
            if obs_queue is None:
                obs_queue = deque([obs] * obs_latency_steps)
            obs_queue.append(obs)
            policy_obs = obs_queue.popleft()
        if obs_noise > 0:
            policy_obs = (policy_obs + rng.normal(0.0, noise_std)).astype(np.float32)
        if bias_rad is not None:
            policy_obs = policy_obs.copy()
            policy_obs[0] += bias_rad[0]
            policy_obs[1] += bias_rad[1]
        if obs_bias_rate > 0:
            omega = float(np.sqrt(policy_obs[3] ** 2 + policy_obs[4] ** 2 + policy_obs[5] ** 2))
            policy_obs = policy_obs.copy()
            policy_obs[0] += rate_sign[0] * obs_bias_rate * omega
            policy_obs[1] += rate_sign[1] * obs_bias_rate * omega
        if obs_gain is not None:
            policy_obs = (policy_obs * obs_gain).astype(np.float32)
        action = get_action(module, policy_obs, deterministic=deterministic)
        if globals().get('BASELINE') == 'zero':
            action = np.array([0.0, 0.0, 0.0, 0.85], dtype=action.dtype)
        if latency_steps > 0:
            if action_queue is None:
                action_queue = deque([action] * latency_steps)
            action_queue.append(action)
            action = action_queue.popleft()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if baron is not None:
            f = env.unwrapped.fdm
            baron_msgs.append(baron.update(
                obs[0], obs[1], obs[2],
                f["velocities/v-north-fps"], f["velocities/v-east-fps"],
                f["velocities/v-down-fps"], info.get("g_load", 1.0)))        

        trace["roll"].append(np.rad2deg(obs[OBS_PHI_IDX]))
        trace["pitch"].append(np.rad2deg(obs[OBS_THETA_IDX]))
        trace["aoa"].append(obs[OBS_ALPHA_IDX])
        trace["airspeed"].append(obs[OBS_VC_IDX])
        trace["altitude"].append(info.get("altitude_ft", np.nan))
        trace["elevator"].append(float(action[1]))
        trace["aileron"].append(float(action[0]))
        trace["rudder"].append(float(action[2]))
        trace["p"].append(np.rad2deg(obs[3]))
        trace["r"].append(np.rad2deg(obs[5]))
        trace["q"].append(np.rad2deg(obs[4]))

        rc = info.get("reward_components", {})
        for k in REWARD_KEYS:
            reward_trace[k].append(rc.get(k, 0.0))

        if started_departed is None:
            started_departed = info.get("started_departed", None)
        was_departed_now = info.get("was_departed", False)
        if was_departed_now and not ever_departed and departure_step is None:
            departure_step = len(trace[STATE_KEYS[0]]) - 1  # step just recorded
        ever_departed = ever_departed or was_departed_now

        if terminated or truncated:
            if terminated:
                termination_reason = info.get("termination_reason") or "recovered"
                if termination_reason == "recovered":
                    recovery_step = len(trace[STATE_KEYS[0]]) - 1
                elif termination_reason == "unrecoverable_attitude":
                    # Which threshold actually got crossed -- pitch (85deg) or
                    # bank (150deg) -- since "unrecoverable_attitude" alone
                    # doesn't say which axis ran away.
                    final_pitch = abs(trace["pitch"][-1])
                    final_roll = abs(trace["roll"][-1])
                    pitch_over = final_pitch >= 85.0
                    bank_over = final_roll >= 150.0
                    if pitch_over and bank_over:
                        unrecoverable_axis = "both"
                    elif pitch_over:
                        unrecoverable_axis = "pitch_down" if trace["pitch"][-1] < 0 else "pitch_up"
                    elif bank_over:
                        unrecoverable_axis = "bank"
                    else:
                        unrecoverable_axis = "neither (borderline/race condition)"
            else:
                termination_reason = "truncated"
            break

    if termination_reason == "truncated" and not (started_departed or ever_departed):
        termination_reason = "never_departed"

    return {
        "trace": trace,
        "reward_trace": reward_trace,
        "total_reward": total_reward,
        "termination_reason": termination_reason,
        "length": len(trace[STATE_KEYS[0]]),
        "started_departed": bool(started_departed),
        "ever_departed": ever_departed,
        "departure_step": departure_step,
        "recovery_step": recovery_step,
        "recovery_time_steps": (
            (recovery_step - departure_step)
            if (recovery_step is not None and departure_step is not None) else None
        ),
        "spawn_params": spawn_params,
        "unrecoverable_axis": unrecoverable_axis,
        "baron": baron_msgs,
    }


def _print_correlation_breakdown(episodes):
    """Split recovery rate by spawn-parameter sign/magnitude, for episodes
    that started already departed (spawn_params is only meaningful there).
    Helps distinguish "genuine severity cliff" from "got a bad/good draw of
    bank direction, yaw rate, or wind this seed" -- see the 33deg seed-0 vs
    seed-100 discrepancy that motivated this."""
    departed_eps = [ep for ep in episodes if ep["started_departed"] and ep["spawn_params"]]
    if not departed_eps:
        return

    def recovery_rate(subset):
        if not subset:
            return None
        n_recovered = sum(1 for ep in subset if ep["termination_reason"] == "recovered")
        return n_recovered, len(subset)

    print("  --- spawn-parameter correlation (departed-start episodes only) ---")

    for label, key in [("bank sign", "phi_deg"), ("yaw rate sign", "r_rad")]:
        pos = [ep for ep in departed_eps if ep["spawn_params"].get(key, 0) > 0]
        neg = [ep for ep in departed_eps if ep["spawn_params"].get(key, 0) < 0]
        rp, rn = recovery_rate(pos), recovery_rate(neg)
        if rp and rn:
            print(f"    {label}: positive {rp[0]}/{rp[1]} recovered, "
                  f"negative {rn[0]}/{rn[1]} recovered")

    # Yaw-rate magnitude, split at the median of what was actually sampled --
    # tests whether harder spins (higher |r|) specifically fail more.
    yaw_mags = sorted(abs(ep["spawn_params"].get("r_rad", 0)) for ep in departed_eps)
    if yaw_mags:
        median_mag = yaw_mags[len(yaw_mags) // 2]
        low = [ep for ep in departed_eps if abs(ep["spawn_params"].get("r_rad", 0)) <= median_mag]
        high = [ep for ep in departed_eps if abs(ep["spawn_params"].get("r_rad", 0)) > median_mag]
        rl, rh = recovery_rate(low), recovery_rate(high)
        if rl and rh:
            print(f"    yaw rate magnitude: low (<= {median_mag:.2f} rad/s) "
                  f"{rl[0]}/{rl[1]} recovered, high {rh[0]}/{rh[1]} recovered")


def _print_unrecoverable_axis_breakdown(episodes):
    """Among unrecoverable_attitude failures, count which axis (pitch, bank,
    or both) actually crossed its threshold -- motivated by a specific pair
    of episodes where both looked like pitch runaway rather than bank
    divergence despite being tagged the same generic failure reason."""
    unrec = [ep for ep in episodes if ep["termination_reason"] == "unrecoverable_attitude"]
    if not unrec:
        return
    counts = defaultdict(int)
    for ep in unrec:
        counts[ep["unrecoverable_axis"] or "unknown"] += 1
    print(f"  unrecoverable_attitude breakdown (of {len(unrec)}): {dict(counts)}")

def _print_baron_summary(episodes):
    """How often Baron warns, split by episode type."""
    for label, subset in [("started departed", [e for e in episodes if e["started_departed"]]),
                          ("normal start", [e for e in episodes if not e["started_departed"]])]:
        msgs = [m for e in subset for m in e["baron"]]
        if not msgs:
            continue
        n = len(msgs)
        print(f"  baron ({label}): stall warning {sum(m['stall'] != 'ok' for m in msgs) / n:.0%} of steps, "
              f"g warning {sum(m['g_status'] != 'ok' for m in msgs) / n:.0%}, "
              f"wind trusted {sum(m['wind_trusted'] for m in msgs) / n:.0%}")
        gs = np.array([m["g_load"] for m in msgs])
        print(f"    g load: min {gs.min():.1f}, median {np.median(gs):.1f}, max {gs.max():.1f}")

def _save_baron_log(results, out_dir):
    """Write every Baron message from every episode to one CSV file."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "baron_log.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["checkpoint", "episode", "step", "outcome", "started_departed",
                    "true_alpha", "alpha_est", "alpha_band", "stall",
                    "g_load", "g_status", "wind_trusted"])
        for ck, res in results.items():
            for ei, ep in enumerate(res["episodes"]):
                for si, m in enumerate(ep["baron"]):
                    w.writerow([ck, ei, si, ep["termination_reason"], ep["started_departed"],
                                round(float(ep["trace"]["aoa"][si]), 2),
                                round(m["alpha"], 2), round(m["alpha_band"], 2), m["stall"],
                                round(m["g_load"], 2), m["g_status"], m["wind_trusted"]])
    print(f"Saved Baron log to {path}")

def evaluate_checkpoints(checkpoint_paths, n_episodes=10, seed=0, departed_start_prob=0.5,
                          aircraft="c172p", departed_alpha_range_deg=(16, 25),
                          departed_bank_range_deg=(0, 30), obs_noise=0.0, latency_steps=0,
                          obs_latency_steps=0,
                          env_kwargs=None, obs_gain=None, obs_bias_deg=0.0, obs_bias_rate=0.0, baron_obs=False):
    """Run n_episodes for each checkpoint. Returns {checkpoint_path: {...}}.

    departed_start_prob must match (or intentionally differ from) what the
    checkpoint was trained with -- JSBSimEnv defaults to 0.0, but
    train_ppo_scaled.py trains with 0.5, so leaving this at the JSBSimEnv
    default here would silently test a totally different distribution of
    episodes than what the policy was trained/is meant to handle.

    aircraft/departed_alpha_range_deg/departed_bank_range_deg let you push
    beyond what training used (aircraft="c172p", alpha 16-25deg, bank 0-30deg)
    to stress-test generalization and recovery under harsher conditions.
    """
    results = {}
    for ckpt in checkpoint_paths:
        print(f"Evaluating checkpoint: {ckpt}")
        algo = load_policy(ckpt)
        module = algo.get_module()  # default policy's RLModule
        env_args = dict(
            aircraft=aircraft,
            departed_start_prob=departed_start_prob,
            departed_alpha_range_deg=departed_alpha_range_deg,
            departed_bank_range_deg=departed_bank_range_deg,
            **(env_kwargs or {}),
        )
        # sensor-corruption settings only exist on RCEnv
        use_rc = any(k.startswith("vc_") or k == "smooth_coef" for k in env_args)
        env = RCEnv(env_args) if use_rc else JSBSimEnv(**env_args)
        if baron_obs:
            env = BaronWrapper(env)        
        rng = np.random.default_rng(seed)
        episodes = []
        for ep in range(n_episodes):
            env.reset(seed=seed + ep)
            episodes.append(rollout_episode(module, env, obs_noise=obs_noise,
                                            latency_steps=latency_steps, rng=rng,
                                            obs_latency_steps=obs_latency_steps,
                                            obs_gain=obs_gain,
                                            obs_bias_deg=obs_bias_deg,
                                            obs_bias_rate=obs_bias_rate))
            

        outcome_counts = defaultdict(int)
        started_departed_count = 0
        ever_departed_count = 0
        for ep in episodes:
            outcome_counts[ep["termination_reason"]] += 1
            started_departed_count += int(ep["started_departed"])
            ever_departed_count += int(ep["ever_departed"])

        results[ckpt] = {
            "episodes": episodes,
            "outcome_counts": dict(outcome_counts),
            "n_episodes": n_episodes,
        }
        print(f"  outcomes: {dict(outcome_counts)}")
        print(f"  started already departed: {started_departed_count}/{n_episodes}")
        print(f"  ever departed (started or during episode): {ever_departed_count}/{n_episodes}")
        for label, subset in [
            ("started departed", [e for e in episodes if e["started_departed"]]),
            ("normal start",     [e for e in episodes if not e["started_departed"]]),
        ]:
            counts = defaultdict(int)
            for e in subset:
                counts[e["termination_reason"]] += 1
            print(f"  {label} (n={len(subset)}): {dict(counts)}")

        fast = [e for e in episodes if not e["started_departed"]
                and e["termination_reason"] == "recovered"]
        if fast:
            print(f"  normal-start 'recoveries': {len(fast)}, "
                  f"median length {np.median([e['length'] for e in fast]):.0f} steps")        

        bad = [(i, e) for i, e in enumerate(episodes)
               if e["termination_reason"] == "unrecoverable_attitude"]
        for i, e in bad:
            sp = e["spawn_params"]
            print(f"    fail ep {i}: axis={e['unrecoverable_axis']}, len={e['length']}, "
                  f"phi0={sp.get('phi_deg', 0):.0f}, r0={sp.get('r_rad', 0):.2f}, "
                  f"alpha0={sp.get('alpha_deg', 0) or 0:.0f}, v0={sp.get('airspeed_kts', 0):.0f}, "
                  f"pitch@step0={e['trace']['pitch'][0]:.0f}, "
                  f"pitch_end={e['trace']['pitch'][-1]:.0f}")

        trivial = [e for e in fast if e["length"] < 40]
        if trivial:
            peak = [max(abs(a) for a in e["trace"]["aoa"][:5]) for e in trivial]
            print(f"  fast normal-start 'recoveries': {len(trivial)}, "
                  f"peak |alpha| in first 5 steps: median {np.median(peak):.1f}, max {max(peak):.1f}")

        dep_times = [e["recovery_time_steps"] for e in episodes
                     if e["started_departed"] and e["recovery_time_steps"] is not None]
        if dep_times:
            print(f"  departed-start recovery time: min {min(dep_times)}, "
                  f"median {np.median(dep_times):.0f}, mean {np.mean(dep_times):.0f}, "
                  f"max {max(dep_times)} (n={len(dep_times)})")

        rec_dep = [e for e in episodes if e["started_departed"]
                   and e["termination_reason"] == "recovered"]
        if rec_dep:
            alt_lost = [e["trace"]["altitude"][0] - min(e["trace"]["altitude"]) for e in rec_dep]
            min_pitch = [min(e["trace"]["pitch"]) for e in rec_dep]
            max_v = [max(e["trace"]["airspeed"]) for e in rec_dep]
            print(f"  recovery quality (n={len(rec_dep)}): "
                  f"altitude lost median {np.median(alt_lost):.0f} ft, max {max(alt_lost):.0f}; "
                  f"min pitch median {np.median(min_pitch):.0f}, worst {min(min_pitch):.0f} deg; "
                  f"peak airspeed median {np.median(max_v):.0f}, max {max(max_v):.0f} kts")

        p0 = [e["trace"]["pitch"][0] for e in episodes if e["started_departed"]]
        if p0:
            print(f"  departed spawn pitch@step0: median {np.median(p0):.0f}, max {max(p0):.0f} deg")

        _print_correlation_breakdown(episodes)
        _print_unrecoverable_axis_breakdown(episodes)
        _print_baron_summary(episodes)

        algo.stop()
        env.close()

    return results

def _best_worst_episode(episodes):
    by_reward = sorted(episodes, key=lambda e: e["total_reward"])
    best = by_reward[-1]
    failures = [e for e in episodes
                if e["termination_reason"] in ("unrecoverable_attitude", "crashed")]
    worst = min(failures, key=lambda e: e["total_reward"]) if failures else by_reward[0]
    return best, worst


def plot_comparison(results, out_dir="plots"):
    """Generate and save two summary figures instead of one-per-checkpoint:
    an outcome bar chart, and a single overlaid trajectory plot (worst
    episode per checkpoint) so there's a small, fixed number of files to
    look through regardless of how many checkpoints you pass in."""
    os.makedirs(out_dir, exist_ok=True)
    figures = {}

    # 1. Outcome summary bar chart across checkpoints
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(results.keys())
    reasons = sorted({r for res in results.values() for r in res["outcome_counts"]})
    x = np.arange(len(labels))
    width = 0.8 / max(len(reasons), 1)
    for i, reason in enumerate(reasons):
        counts = [results[ck]["outcome_counts"].get(reason, 0) for ck in labels]
        ax.bar(x + i * width, counts, width, label=reason)
    ax.set_xticks(x + width * (len(reasons) - 1) / 2)
    ax.set_xticklabels(["/".join(os.path.normpath(l).split(os.sep)[-2:]) for l in labels],
                   rotation=20, ha="right")
    ax.set_ylabel("Episode count")
    ax.set_title("Outcome distribution by checkpoint")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "outcome_summary.png"), dpi=150)
    figures["outcome_summary"] = fig

    # 2. One overlaid trajectory plot: worst episode per checkpoint, all on
    # the same axes per state variable, so checkpoints are directly comparable.
    fig, axes = plt.subplots(len(STATE_KEYS), 1, figsize=(9, 11), sharex=True)
    for ck, res in results.items():
        _, worst = _best_worst_episode(res["episodes"])
        t = np.arange(worst["length"])
        label = f"{'/'.join(os.path.normpath(ck).split(os.sep)[-2:])} ({worst['termination_reason']})"
        for ax, key in zip(axes, STATE_KEYS):
            ax.plot(t, worst["trace"][key], label=label)
            ax.set_ylabel(key)
            ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("step")
    fig.suptitle("Worst episode per checkpoint, overlaid")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "worst_episode_comparison.png"), dpi=150)
    figures["worst_episode_comparison"] = fig

    print(f"Saved {len(figures)} figures to {out_dir}/")
    return figures


def plot_bank_sign_comparison(results, out_dir="plots"):
    """For departed-start episodes, pick one representative failed episode
    from positive-bank spawns and one from negative-bank spawns (per
    checkpoint) and overlay their trajectories. Only meaningful when the
    correlation breakdown showed a real bank-sign gap in recovery rate."""
    os.makedirs(out_dir, exist_ok=True)
    figures = {}

    for ck, res in results.items():
        departed_eps = [
            ep for ep in res["episodes"]
            if ep["started_departed"] and ep["spawn_params"]
        ]
        pos_failed = [ep for ep in departed_eps
                      if ep["spawn_params"].get("phi_deg", 0) > 0
                      and ep["termination_reason"] != "recovered"]
        neg_failed = [ep for ep in departed_eps
                      if ep["spawn_params"].get("phi_deg", 0) < 0
                      and ep["termination_reason"] != "recovered"]
        if not pos_failed or not neg_failed:
            print(f"  (skipping bank-sign plot for {ck}: not enough failed "
                  f"episodes on both sides -- pos={len(pos_failed)}, neg={len(neg_failed)})")
            continue

        # Longest-running failure on each side -- most informative to look at.
        pos_ep = max(pos_failed, key=lambda e: e["length"])
        neg_ep = max(neg_failed, key=lambda e: e["length"])

        fig, axes = plt.subplots(len(STATE_KEYS), 1, figsize=(9, 11), sharex=True)
        for label, ep in [("positive bank spawn", pos_ep), ("negative bank spawn", neg_ep)]:
            t = np.arange(ep["length"])
            phi0 = ep["spawn_params"].get("phi_deg", 0)
            r0 = ep["spawn_params"].get("r_rad", 0)
            full_label = (f"{label} (phi0={phi0:.0f}deg, r0={r0:.2f}rad/s, "
                           f"outcome={ep['termination_reason']})")
            for ax, key in zip(axes, STATE_KEYS):
                ax.plot(t, ep["trace"][key], label=full_label)
                ax.set_ylabel(key)
                ax.grid(alpha=0.3)
        axes[0].legend(loc="upper right", fontsize=7)
        axes[-1].set_xlabel("step")
        fig.suptitle(f"{os.path.basename(ck)} — failed recovery, positive vs negative bank spawn")
        fig.tight_layout()
        fname = f"{os.path.basename(ck)}_bank_sign_comparison.png".replace("/", "_")
        fig.savefig(os.path.join(out_dir, fname), dpi=150)
        figures[f"{os.path.basename(ck)}_bank_sign"] = fig

    if figures:
        print(f"Saved {len(figures)} bank-sign comparison figure(s) to {out_dir}/")
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True,
                         help="One or more checkpoint directory paths to compare")
    parser.add_argument("--episodes", type=int, default=10,
                         help="Episodes to roll out per checkpoint")
    parser.add_argument("--out", default="plots", help="Output directory for PNGs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--departed-start-prob", type=float, default=0.5,
                         help="Fraction of eval episodes that spawn already-departed "
                              "(stalled/spun). Should match training's env_config "
                              "unless you're deliberately testing a different mix "
                              "(default 0.5, matching train_ppo_scaled.py)")
    parser.add_argument("--aircraft", default="c172p",
                         help="JSBSim aircraft model to evaluate against (default "
                              "c172p, matching training). Try another JSBSim-bundled "
                              "aircraft name to test cross-airframe generalization.")
    parser.add_argument("--departed-alpha-min", type=float, default=16.0)
    parser.add_argument("--departed-alpha-max", type=float, default=25.0,
                         help="Departed-spawn AoA range in degrees (default 16-25, "
                              "matching training). Raise --departed-alpha-max to "
                              "stress-test recovery from more extreme departures.")
    parser.add_argument("--departed-bank-max", type=float, default=30.0,
                         help="Max departed-spawn bank angle in degrees (default 30, "
                              "matching training). Raise to stress-test steeper "
                              "departures.")
    parser.add_argument("--bank-sign-analysis", action="store_true",
                         help="Also generate a plot comparing a representative "
                              "failed recovery from positive-bank vs negative-bank "
                              "departed spawns.")
    parser.add_argument("--obs-noise", type=float, default=0.0,
                         help="Sensor noise multiplier on policy inputs (0=none, 1=nominal, 3=harsh)")
    parser.add_argument("--obs-latency-steps", type=int, default=0,
                         help="Delay the policy's observations by this many agent steps")
    parser.add_argument("--latency-steps", type=int, default=0,
                         help="Delay actions by this many agent steps (1 step = 50 ms at 20 Hz)")
    parser.add_argument("--env-kwargs", default="{}",
                         help="Extra JSBSimEnv settings as JSON, e.g. '{\"agent_hz\": 60}'")
    parser.add_argument("--obs-bias-rate", type=float, default=0.0,
                        help="Extra roll/pitch error (rad) per rad/s of total rotation rate, random sign per episode")
    parser.add_argument("--obs-bias-deg", type=float, default=0.0,
                        help="Constant random roll/pitch error (+/-N deg) on policy inputs, fixed per episode")
    parser.add_argument("--obs-gain", default="",
                         help="9 comma-separated multipliers on the policy's inputs "
                              "[phi,theta,psi,p,q,r,alpha,beta,vc]")
    parser.add_argument("--rc", choices=["raw", "similar"], default=None,
                         help="Preset for the c172p_rc airframe (use with --aircraft c172p_rc)")
    parser.add_argument('--baseline', choices=['zero'], default=None,
                        help='Ignore the policy and send zero actions')
    parser.add_argument("--baron-obs", action="store_true",
                        help="Evaluate a checkpoint trained with --baron (13-value observation)")
    args = parser.parse_args()
    globals()['BASELINE'] = args.baseline
    env_kwargs = json.loads(args.env_kwargs)
    obs_gain = [float(x) for x in args.obs_gain.split(",")] if args.obs_gain else None
    if args.rc:
        base = dict(initial_altitude_ft=500, altitude_randomization_ft=100,
                    initial_airspeed_kts=30, airspeed_randomization_kts=4,
                    departed_airspeed_range_kts=(12, 18),
                    departed_yaw_rate_range=(1.5, 3.0),
                    wind_randomization_fps=4)
        if args.rc == "similar":
            base["agent_hz"] = 60
            if obs_gain is None:
                obs_gain = [1, 1, 1, 0.425, 0.425, 0.425, 1, 1, 3.6]
        else:
            base["agent_hz"] = 20
        env_kwargs = {**base, **env_kwargs}
    if obs_gain is not None:
        obs_gain = np.array(obs_gain, dtype=np.float32)

    results = evaluate_checkpoints(
        args.checkpoints, n_episodes=args.episodes, seed=args.seed,
        departed_start_prob=args.departed_start_prob,
        aircraft=args.aircraft,
        departed_alpha_range_deg=(args.departed_alpha_min, args.departed_alpha_max),
        departed_bank_range_deg=(0, args.departed_bank_max),
        obs_noise=args.obs_noise,
        latency_steps=args.latency_steps,
        obs_latency_steps=args.obs_latency_steps,
        env_kwargs=env_kwargs,
        obs_gain=obs_gain,
        obs_bias_deg=args.obs_bias_deg,
        obs_bias_rate=args.obs_bias_rate,
        baron_obs=args.baron_obs,
    )
    plot_comparison(results, out_dir=args.out)
    _save_baron_log(results, args.out)
    if args.bank_sign_analysis:
        plot_bank_sign_comparison(results, out_dir=args.out)


if __name__ == "__main__":
    main()