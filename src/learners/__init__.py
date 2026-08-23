"""Learners evaluated by this project."""

from .mappo_learner import MAPPOLearner
from .mappo_qmix_learner import MAPPOQMIXLearner
from .mappo_vdn_learner import MAPPOVDNLearner


REGISTRY = {
    "mappo_learner": MAPPOLearner,
    "mappo_qmix_learner": MAPPOQMIXLearner,
    "mappo_vdn_learner": MAPPOVDNLearner,
}
