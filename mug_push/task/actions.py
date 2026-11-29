"""Joint deltas as the deploy loop sends them: one target per policy step, held over the substeps.

target = measured joints + clip(action * scale), set in process_actions and held in apply_actions. The real
follower and the mujoco-sim cell get exactly this: one MoveToJointPositions / set per 50 ms.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions.actions import BaseAction, RelativeJointPositionActionCfg


class HeldJointDeltaAction(BaseAction):
    def __init__(self, cfg: HeldJointDeltaActionCfg, env):
        super().__init__(cfg=cfg, env=env)
        self._target = self._entity.data.default_joint_pos[:, self._target_ids].clone()

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)  # _processed_actions = clip(actions * scale)
        self._target[:] = self._entity.data.joint_pos[:, self._target_ids] + self._processed_actions

    def apply_actions(self) -> None:
        self._entity.set_joint_position_target(self._target, joint_ids=self._target_ids)


@dataclass(kw_only=True)
class HeldJointDeltaActionCfg(RelativeJointPositionActionCfg):
    def build(self, env) -> HeldJointDeltaAction:
        return HeldJointDeltaAction(self, env)
