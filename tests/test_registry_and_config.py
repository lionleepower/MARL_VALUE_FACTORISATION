from pathlib import Path

import yaml

from envs import REGISTRY as ENV_REGISTRY
from learners import REGISTRY as LEARNER_REGISTRY


ROOT = Path(__file__).resolve().parents[1]


def test_public_registries_are_intentionally_small():
    assert set(ENV_REGISTRY) == {"matrix_game", "matrix_game_sparse", "predator_prey"}
    assert set(LEARNER_REGISTRY) == {
        "mappo_learner",
        "mappo_vdn_learner",
        "mappo_qmix_learner",
    }


def test_algorithm_configs_reference_registered_learners():
    config_dir = ROOT / "src" / "config" / "algs"
    for path in config_dir.glob("*.yaml"):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert config["learner"] in LEARNER_REGISTRY


def test_environment_configs_reference_registered_environments():
    config_dir = ROOT / "src" / "config" / "envs"
    for path in config_dir.glob("*.yaml"):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert config["env"] in ENV_REGISTRY
