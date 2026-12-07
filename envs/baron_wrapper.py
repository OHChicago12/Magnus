import numpy as np
import gymnasium as gym
from gymnasium import spaces
from baron.advisor import Baron

class BaronWrapper(gym.Wrapper):
    """Adds Baron's 4 outputs to the end of the observation (9 -> 13 values)."""

    def __init__(self, env, noise_std=0.0):
        super().__init__(env)
        low = np.concatenate([env.observation_space.low, [-5, 0, -5, 0]]).astype(np.float32)
        high = np.concatenate([env.observation_space.high, [5, 5, 5, 1]]).astype(np.float32)
        self.scale = ((env.observation_space.high - env.observation_space.low) / 2).astype(np.float32)
        self.observation_space = spaces.Box(low=low, high=high)
        self.baron = Baron()
        self.noise_std = noise_std
        self.rng = np.random.default_rng()

    def _extend(self, obs, g_load):
        f = self.env.unwrapped.fdm
        t = self._tau()
        msg = self.baron.update(obs[0], obs[1], obs[2],
                                f["velocities/v-north-fps"] / t, f["velocities/v-east-fps"] / t,
                                f["velocities/v-down-fps"] / t, g_load)
        extra = np.array([msg["alpha"] / 20, msg["alpha_band"] / 20,
                          msg["g_load"] / 4, float(msg["wind_trusted"])])
        extra = np.clip(extra, [-5, 0, -5, 0], [5, 5, 5, 1]).astype(np.float32)
        noisy = obs
        if self.noise_std > 0:
            noisy = (obs + self.rng.normal(0, 1, obs.shape) * self.noise_std * self.scale).astype(np.float32)   
        return np.concatenate([noisy, extra])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.baron = Baron()
        g = self.env.unwrapped.fdm["accelerations/Nz"]
        return self._extend(obs, g), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._extend(obs, info["g_load"]), reward, terminated, truncated, info

    def _tau(self):
        u = self.env.unwrapped
        taus = getattr(u, "taus", None)
        return taus[u.plane] if taus else 1.0

class NoisyObs(gym.ObservationWrapper):
    """Adds random sensor error to every observation value (for the no-Baron side)."""

    def __init__(self, env, noise_std=0.0):
        super().__init__(env)
        self.noise_std = noise_std
        self.rng = np.random.default_rng()
        self.scale = ((env.observation_space.high - env.observation_space.low) / 2).astype(np.float32)

    def observation(self, obs):
        if self.noise_std <= 0:
            return obs
        return (obs + self.rng.normal(0, 1, obs.shape) * self.noise_std * self.scale).astype(np.float32)