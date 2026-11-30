# Magnus

Magnus is an AI flight-control copilot for RC aircraft. It is trained in simulation (JSBSim) to recover from stalls and spins and to protect the flight envelope, with the goal of one policy that works on many airframes, including unknown or unstable ones.

The repo currently compares two PPO policies trained on the same set of planes:
- **control**: a plain policy
- **memory8**: the same policy with a short history of recent observations and actions

Both train with sensor noise and latency (`--perturb`) and without airspeed, angle of attack or sideslip (`--hide alpha beta vc`), because the first physical build has no sensors for them.

## Setup

Requires Python 3.14. Tested with jsbsim 1.3.1, ray 2.58.0, torch 2.14.0, numpy 2.5.3 and gymnasium 1.2.2.

```
git clone https://github.com/OHChicago12/Magnus.git
cd Magnus
python -m venv .venv
```

Activate the venv: `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows). Then:

```
pip install -r requirements_full.txt
```

### Custom aircraft (required)

Some planes, such as `c172p_rc`, are not in the pip package. Copy their folders into JSBSim's aircraft folder inside your venv. Find it with:

```
python -c "import jsbsim; print(jsbsim.get_default_root_dir())"
```

The planes go in the `aircraft` folder inside that path. Without them, training stops with `Could not open file ... c172p_rc.xml`.

## Planes

- **Train:** c172p_rc, c182, pa28, pc7, p51d, DHC6, Camel
- **Held-out test:** J3Cub, c310, t6texan2, L410, wrightFlyer1903

## Training

Run from the repo root. Set `PYTHONPATH` first: `export PYTHONPATH=.` (macOS/Linux) or `$env:PYTHONPATH="."` (Windows PowerShell).

Quick test (a few minutes):

```
python scripts/train_memory_experiment_v8.py --run memory8 --iterations 5 --episodes 10 --perturb --hide alpha beta vc --tag _smoke
```

Full run:

```
python scripts/train_memory_experiment_v8.py --run memory8 --seed 1 --perturb --hide alpha beta vc --tag _v8hid_s1
```

- `--run`: `memory8` or `control`
- `--seed`: training seed
- `--tag`: name suffix for the outputs, so runs don't overwrite each other
- `--iterations`: training iterations (full runs go to 1200)
- `--episodes`: episodes per plane in the end-of-run evaluation

Results land in `memexp_results_v8_<run><tag>.json` in the repo root, and checkpoints in `checkpoints_memexp/` (git-ignored). A full run takes roughly 1.5 hours on a recent MacBook and 5 to 6 hours on an older Windows laptop.

`scripts/run_v8_seeds.sh` runs memory8 and control for a list of seeds (edit the `for s in ...` line). It uses `caffeinate` to keep a Mac awake, so remove that word on other systems.

## Looking at results

- `python scripts/summarize.py` prints a table of percent recovered (out of 100) per plane. The `PATTERN` line at the top picks which result files to include.
- `scripts/log_flight_sim.py` flies one policy and saves a flight CSV to `logs/flights/`:

```
python scripts/log_flight_sim.py --ckpt checkpoints_memexp/<run>/iter_1200 --plane t6texan2 --seed 4000 --hide alpha beta vc --tag _example
```

- `scripts/replay_flight2.py <csv>` animates a flight in 3D. The black dot is the nose, red and green are the left and right wing tips, and the blue fin points up when the plane is upright. Red trail dots and an "UPSIDE DOWN" label mark inversion. Use `--follow 150` to track the plane and `--stride 2` to play faster.

## How grading works

The sim environment is in `envs/jsbsim_env.py`. An episode ends as:
- **recovered:** the plane holds a near-level, non-diving attitude with low rotation rates for a sustained stretch after a departure
- **crashed, unrecoverable_attitude or sim_blowup:** failures, including flipping over or diving too steeply

The exact limits are in `_check_termination` and `__init__`. They have changed between experiment versions, so results from different versions are not directly comparable.

## Layout

- `envs/`: simulation environments (JSBSim wrapper, RC scaling, multi-plane, airframe randomization)
- `scripts/`: training, evaluation, flight logging, replay and summary scripts
- `controllers/`: classical controller data (trim point, LQR gains)
- `logs/`: evaluation results, flight CSVs and training logs
- `archive/`: stopped or old runs

## Windows notes

- In PowerShell, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once if venv activation is blocked.
- Turn off sleep during long runs. Sleeping kills the Ray workers and the run stalls.