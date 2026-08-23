"""Environment registry for the portfolio experiments."""

from functools import partial

from .matrix_game import MatrixGame
from .matrix_game_sparse import MatrixGameSparse
from .predator_prey import PredatorPreyEnv


def env_fn(env, **kwargs):
    return env(**kwargs)


REGISTRY = {
    "matrix_game": partial(env_fn, env=MatrixGame),
    "matrix_game_sparse": partial(env_fn, env=MatrixGameSparse),
    "predator_prey": partial(env_fn, env=PredatorPreyEnv),
}
