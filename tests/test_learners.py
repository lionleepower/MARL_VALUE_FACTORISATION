from types import SimpleNamespace

import numpy as np
import pytest
import torch

from components.episode_buffer import EpisodeBatch
from controllers.basic_controller import BasicMAC
from learners import REGISTRY


class RecordingLogger:
    def __init__(self):
        self.values = {}

    def log_stat(self, key, value, _t):
        self.values[key] = float(value)


def make_args(learner_name):
    critic_types = {
        "mappo_learner": "mappo",
        "mappo_vdn_learner": "vdn_style",
        "mappo_qmix_learner": "qmix",
    }
    return SimpleNamespace(
        n_agents=2,
        n_actions=2,
        state_shape=3,
        agent="rnn",
        rnn_hidden_dim=8,
        obs_last_action=True,
        obs_agent_id=True,
        agent_output_type="pi_logits",
        action_selector="multinomial",
        mask_before_softmax=True,
        epsilon_start=0.0,
        epsilon_finish=0.0,
        epsilon_anneal_time=1,
        test_greedy=True,
        lr=1e-3,
        critic_lr=1e-3,
        critic_type=critic_types[learner_name],
        gamma=0.99,
        td_lambda=0.95,
        ppo_epoch=1,
        clip_param=0.2,
        entropy_coef=0.01,
        grad_norm_clip=10.0,
        target_update_interval=10,
        learner_log_interval=1,
        mixing_embed_dim=8,
        hypernet_layers=1,
        hypernet_embed=8,
    )


def make_batch():
    scheme = {
        "state": {"vshape": 3},
        "obs": {"vshape": 2, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
        "actions_onehot": {"vshape": (2,), "group": "agents"},
        "avail_actions": {"vshape": (2,), "group": "agents", "dtype": torch.int64},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": torch.uint8},
    }
    batch = EpisodeBatch(scheme, {"agents": 2}, batch_size=2, max_seq_length=4)
    batch.data.transition_data["state"].normal_()
    batch.data.transition_data["obs"].normal_()
    batch.data.transition_data["avail_actions"].fill_(1)
    batch.data.transition_data["filled"].fill_(1)
    batch.data.transition_data["reward"][:, :-1].normal_()
    actions = torch.randint(0, 2, (2, 4, 2, 1))
    batch.data.transition_data["actions"].copy_(actions)
    batch.data.transition_data["actions_onehot"].copy_(
        torch.nn.functional.one_hot(actions.squeeze(-1), num_classes=2).float()
    )
    return scheme, batch


@pytest.mark.parametrize("learner_name", sorted(REGISTRY))
def test_learner_completes_one_cpu_update(learner_name):
    torch.manual_seed(3)
    np.random.seed(3)
    scheme, batch = make_batch()
    args = make_args(learner_name)
    mac = BasicMAC(scheme, {"agents": 2}, args)
    logger = RecordingLogger()
    learner = REGISTRY[learner_name](mac, scheme, logger, args)
    learner.train(batch, t_env=1, episode_num=1)
    assert {"critic_loss", "policy_loss", "advantage_mean"} <= logger.values.keys()
    assert all(np.isfinite(value) for value in logger.values.values())
