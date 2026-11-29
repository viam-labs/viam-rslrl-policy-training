"""MugPush-SO101 mjlab task. Importing this registers it."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import TaskParams, mug_push_env_cfg
from .runner import MugPushRunner, mug_push_ppo_cfg

TASK_ID = "MugPush-SO101"

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=mug_push_env_cfg(),
    play_env_cfg=mug_push_env_cfg(play=True),
    rl_cfg=mug_push_ppo_cfg(),
    runner_cls=MugPushRunner,
)

__all__ = ["TASK_ID", "TaskParams", "mug_push_env_cfg", "MugPushRunner", "mug_push_ppo_cfg"]
