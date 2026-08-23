"""Critic registry for MAPPO variants."""

from .mappo import MAPPOCritic
from .mappo_vdn_critic import MAPPOVDNCritic


REGISTRY = {
    "mappo": MAPPOCritic,
    "vdn_style": MAPPOVDNCritic,
}
