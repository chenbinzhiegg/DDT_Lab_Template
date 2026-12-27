"""Single-variable example. Only the initial learning rate changes."""
from .baseline import runner_type


def configure(env_cfg, agent_cfg):
    agent_cfg["algorithm"]["learning_rate"] = 0.0003
