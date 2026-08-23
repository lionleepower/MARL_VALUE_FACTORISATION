"""Mixing networks used by the actor-critic experiments."""

from .qmix import QMixer


REGISTRY = {"qmix": QMixer}
