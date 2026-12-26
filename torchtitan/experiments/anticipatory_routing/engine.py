# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Forward-only capture and loss-triggered rollback for non-pipelined training."""

import logging
from collections import deque
from typing import Any

import torch
import torch.distributed as dist

from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.distributed import utils as dist_utils
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.common.forward_stats import discard_forward_stats
from torchtitan.models.common.moe import TokenChoiceTopKRouter
from torchtitan.training_engine import StepCommit, TrainingEngine

from .recovery import Recovery, RecoveryLog
from .router import AnticipatoryRouter, RoutingCache, RoutingSlot
from .schedule import AnticipatoryRoutingConfig, AnticipatorySchedule


logger = logging.getLogger(__name__)


class AnticipatoryTrainingEngine(TrainingEngine):
    def setup_routing(self, config: AnticipatoryRoutingConfig) -> None:
        self.ar = config
        self.detector = config.detector.build()
        self.recovery = RecoveryLog(self.checkpointer)
        self.schedule: AnticipatorySchedule | None = None
        self.cache = RoutingCache()
        self.slots: deque[RoutingSlot] = deque()
        found = False
        for name, module in self.model_parts[0].named_modules():
            if isinstance(module, AnticipatoryRouter):
                module.cache = self.cache
                module.key = name
                found = True
            elif isinstance(module, TokenChoiceTopKRouter):
                raise ValueError(f"AR router override missing at {name}")
        if not found:
            raise ValueError("AR requires DeepSeek-V3 MoE layers")

    def load_checkpoint(self) -> bool:
        config = self.config.checkpointer
        assert config is not None
        record, trigger, loaded = self.recovery.resume(config.load_step)
        if trigger is not None:
            self.detector.last_trigger = trigger
        if record is not None:
            self._arm(record)
        elif self.ar.always_on:
            self.schedule = AnticipatorySchedule(
                start=self.num_completed_steps,
                end=self.config.training.steps,
                delay=self.ar.delay_steps,
            )
        return loaded

    def _arm(self, record: Recovery) -> None:
        self.detector.reset()
        self.schedule = AnticipatorySchedule(
            start=record.target,
            end=min(record.end, self.config.training.steps),
            delay=record.delay,
        )
        logger.info(
            "AR rollback %d: step %d -> %d, active through %d, delay %d",
            record.attempt,
            record.trigger,
            record.target,
            self.schedule.end,
            record.delay,
        )

    def save_checkpoint(self, *, last_step: bool = False) -> bool:
        if self.schedule is not None:
            return False
        return super().save_checkpoint(last_step=last_step)

    @torch.no_grad()
    def capture(self, batch: TrainingMicrobatch) -> RoutingSlot:
        model = self.model_parts[0]
        # eval suppresses the router counters and auxiliary loss. Restore even
        # individually frozen submodules, as the validator does.
        modes = [(m, m.training) for m in model.modules()]
        slot: RoutingSlot = {}
        try:
            model.eval()
            self.cache.capture = slot
            with self.parallelism_context.activate_spmd():
                inputs, _, kwargs, _ = model.preprocess_inputs(
                    batch.to_input_dict(self.device, non_blocking=True),
                    parallelism_context=self.parallelism_context,
                    parallelism=self.config.parallelism,
                    max_num_documents=self.max_num_documents,
                    **self.preprocess_inputs_kwargs,
                )
            with self.parallelism_context.activate_spmd(
                typechecking=self.config.debug.spmd_typechecking,
            ):
                model(inputs, **kwargs)
        finally:
            self.cache.capture = None
            for module, training in modes:
                module.training = training
        if self.ar.offload_indices_to_cpu:
            return {key: ids.cpu() for key, ids in slot.items()}
        return slot

    def _non_pp_forward_backward_microbatch(self, **kwargs: Any) -> torch.Tensor:
        if self.schedule is None:
            return super()._non_pp_forward_backward_microbatch(**kwargs)
        slot = self.slots.popleft()
        if self.ar.offload_indices_to_cpu:
            slot = {
                key: ids.to(self.device, non_blocking=True) for key, ids in slot.items()
            }
        self.cache.replay = slot
        try:
            return super()._non_pp_forward_backward_microbatch(**kwargs)
        finally:
            self.cache.replay = None

    def optim_step(self) -> StepCommit | None:
        if self.schedule is None and self._maybe_rollback(self.num_completed_steps + 1):
            return None

        assert not self.slots, "Unconsumed routing slots after gradient accumulation"
        commit = super().optim_step()
        assert commit is not None
        if self.schedule is not None and commit.step == self.schedule.end:
            assert not self.schedule.queue
            self.schedule = None
        return commit

    def _maybe_rollback(self, step: int) -> bool:
        if (
            self.recovery.attempt >= self.ar.max_rollbacks
            or step % self.ar.detector.check_every
        ):
            return False

        # The loss is already divided by the global token count. Match the
        # trainer's reduction even on steps that don't emit metrics.
        context = self.parallelism_context
        loss = dist_utils.dist_sum_tensor(self.loss, context.get_optional_mesh("loss"))
        if context.tp > 1:
            loss = loss.clone()
            dist.broadcast(loss, src=0)
        onset = self.detector.observe(step, loss.item())
        if onset is None:
            return False
        record = self.recovery.begin(
            onset=onset,
            trigger=step,
            duration=self.ar.active_steps,
            delay=self.ar.delay_steps,
        )
        if record is None:
            logger.warning(
                "No full checkpoint before spike onset %d, continuing", onset
            )
            return False

        discard_forward_stats(self.model_parts)
        # The last committed metrics belong to the abandoned trajectory.
        AuxLoss.group_acc.clear()
        self._arm(record)
        return True
