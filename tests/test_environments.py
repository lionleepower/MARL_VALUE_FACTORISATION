import numpy as np
import pytest

from envs.matrix_game import MatrixGame
from envs.matrix_game_sparse import MatrixGameSparse
from envs.predator_prey import PredatorPreyEnv


@pytest.mark.parametrize(
    ("env_class", "expected"),
    [
        (MatrixGame, {(0, 0): 2.0, (0, 1): -2.0, (1, 0): -2.0, (1, 1): 5.0}),
        (MatrixGameSparse, {(0, 0): 2.0, (0, 1): 0.0, (1, 0): 0.0, (1, 1): 5.0}),
    ],
)
def test_matrix_payoffs(env_class, expected):
    env = env_class(episode_limit=2)
    for actions, reward in expected.items():
        env.reset()
        actual, terminated, info = env.step(actions)
        assert actual == reward
        assert not terminated
        assert not info["episode_limit"]


def test_matrix_episode_limit_and_shapes():
    env = MatrixGame(episode_limit=2)
    observations, state = env.reset()
    assert np.asarray(observations).shape == (2, 1)
    assert state.shape == (2,)
    assert np.asarray(env.get_avail_actions()).shape == (2, 2)
    assert not env.step([0, 0])[1]
    reward, terminated, info = env.step([1, 1])
    assert reward == 5.0
    assert terminated and info["episode_limit"]


def test_predator_prey_exposes_only_cooperating_predators():
    env = PredatorPreyEnv(episode_limit=3, seed=7)
    observations, state = env.reset(seed=7)
    assert env.n_agents == 3
    assert all(name.startswith("adversary_") for name in env.possible_agents)
    assert len(observations) == env.n_agents
    assert all(obs.shape == (env.get_obs_size(),) for obs in observations)
    assert state.shape == (env.get_state_size(),)
    assert np.asarray(env.get_avail_actions()).shape == (env.n_agents, env.n_actions)

    terminated = False
    for _ in range(3):
        reward, terminated, info = env.step([0] * env.n_agents)
        assert np.isfinite(reward)
    assert terminated
    assert info["episode_limit"]
    assert env.prey_policy == "seeded_random"
    env.close()


def test_predator_prey_seed_reproduces_trajectory():
    first = PredatorPreyEnv(episode_limit=3, seed=11)
    second = PredatorPreyEnv(episode_limit=3, seed=11)
    first.reset(seed=11)
    second.reset(seed=11)
    for _ in range(3):
        first_step = first.step([1, 2, 3])
        second_step = second.step([1, 2, 3])
        assert first_step == second_step
        np.testing.assert_allclose(first.get_state(), second.get_state())
    first.close()
    second.close()
