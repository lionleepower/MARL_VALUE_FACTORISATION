"""Two-agent coordination matrix game with mismatch penalties."""

import numpy as np

from envs.multiagentenv import MultiAgentEnv


class MatrixGame(MultiAgentEnv):
    def __init__(self, episode_limit: int = 25, seed: int = 0, **_: object) -> None:
        self.n_agents = 2
        self.n_actions = 2
        self.episode_limit = int(episode_limit)
        self.payoff_matrix = np.asarray([[2.0, -2.0], [-2.0, 5.0]], dtype=np.float32)
        self._rng = np.random.default_rng(seed)
        self.step_count = 0

    def reset(self):
        self.step_count = 0
        return self.get_obs(), self.get_state()

    def step(self, actions):
        action_values = np.asarray(actions).reshape(-1)
        if action_values.size != self.n_agents:
            raise ValueError(f"expected {self.n_agents} actions, got {action_values.size}")
        if np.any(action_values < 0) or np.any(action_values >= self.n_actions):
            raise ValueError(f"actions must be in [0, {self.n_actions})")
        reward = float(self.payoff_matrix[int(action_values[0]), int(action_values[1])])
        self.step_count += 1
        terminated = self.step_count >= self.episode_limit
        return reward, terminated, {"episode_limit": terminated}

    def get_obs(self):
        return [np.zeros(1, dtype=np.float32) for _ in range(self.n_agents)]

    def get_obs_agent(self, agent_id):
        if not 0 <= agent_id < self.n_agents:
            raise IndexError(agent_id)
        return np.zeros(1, dtype=np.float32)

    def get_obs_size(self):
        return 1

    def get_state(self):
        return np.zeros(self.n_agents, dtype=np.float32)

    def get_state_size(self):
        return self.n_agents

    def get_avail_actions(self):
        return [self.get_avail_agent_actions(i) for i in range(self.n_agents)]

    def get_avail_agent_actions(self, agent_id):
        if not 0 <= agent_id < self.n_agents:
            raise IndexError(agent_id)
        return np.ones(self.n_actions, dtype=np.int32)

    def get_total_actions(self):
        return self.n_actions

    def render(self):
        return None

    def close(self):
        return None

    def seed(self, seed=None):
        self._rng = np.random.default_rng(seed)
        return seed

    def save_replay(self):
        return None

    def get_stats(self):
        return {"episode_step": self.step_count}
