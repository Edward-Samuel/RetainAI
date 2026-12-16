import gymnasium as gym
import numpy as np

from src.rl.dqn import Simulator


class RetentionEnv(gym.Env):
    """Gym adapter with an explicit action mask in reset and step info."""

    action_space = gym.spaces.Discrete(4)
    observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(13,), dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.session = Simulator(self.np_random)
        state, mask = self.session.reset()
        return state, {"action_mask": mask}

    def step(self, action):
        (state, mask), reward, done, retained = self.session.step(action)
        return (
            state,
            float(reward),
            bool(done),
            False,
            {
                "action_mask": np.zeros_like(mask) if done else mask,
                "retained": retained,
            },
        )
