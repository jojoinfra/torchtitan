# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data.loader import GrainDataLoader
from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.moe import TokenChoiceTopKRouter
from torchtitan.models.deepseek_v3.moe import DeepSeekV3Router
from torchtitan.tools import filesystem
from torchtitan.trainer import Trainer

from .engine import AnticipatoryTrainingEngine
from .router import AnticipatoryRouter, RoutingSlot
from .schedule import AnticipatoryRoutingConfig


class AnticipatoryTrainer(Trainer):
    engine_cls = AnticipatoryTrainingEngine

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        anticipatory: AnticipatoryRoutingConfig = field(
            default_factory=AnticipatoryRoutingConfig
        )

        def __post_init__(self) -> None:
            Trainer.Config.__post_init__(self)
            if (
                self.parallelism.pipeline_parallel_degree != 1
                or self.sdc_replayer is not None
            ):
                raise ValueError(
                    "AR requires one forward per microbatch without PP or SDC replay"
                )
            if not self.training.disable_accelerator_graphs:
                raise ValueError("AR requires training.disable_accelerator_graphs=True")
            if not isinstance(self.dataloader, GrainDataLoader.Config):
                raise ValueError("AR needs Grain to rewind the live data iterator")
            cp = self.checkpointer
            if (
                not isinstance(cp, CheckpointManager.Config)
                or cp.load_only
                or cp.exclude_from_loading
                or cp.last_save_model_only
            ):
                raise ValueError(
                    "AR requires writable DCP checkpoints with full state restoration"
                )
            if filesystem.is_remote(cp.folder) or filesystem.is_remote(
                self.dump_folder
            ):
                raise ValueError("AR recovery requires a shared local filesystem")
            routers = [
                cfg
                for _, cfg, _, _ in self.model.traverse(TokenChoiceTopKRouter.Config)
            ]
            if not routers or any(
                type(cfg) not in (DeepSeekV3Router.Config, AnticipatoryRouter.Config)
                for cfg in routers
            ):
                raise ValueError("AR only supports DeepSeekV3Router")

    def __init__(self, config: Config):
        super().__init__(config)
        assert isinstance(self.engine, AnticipatoryTrainingEngine)
        self.engine.setup_routing(config.anticipatory)

    def microbatch_generator(
        self, data_iterable: Iterable[TrainingMicrobatch]
    ) -> Iterator[TrainingMicrobatch]:
        engine = self.engine
        assert isinstance(engine, AnticipatoryTrainingEngine)
        capture_routes = engine.capture
        metrics = self.metrics_processor
        estimate = engine.flops_estimator
        if isinstance(engine.loss_fn, ChunkedLossWrapper):
            # A chunked LM head runs in the loss, outside the capture forward.
            model = engine.model_parts[0]
            assert isinstance(model, Decoder)
            estimate = model.config.build_flops_estimator(
                model,
                seq_len=model.config.max_context_length,
                excluded_submodules=(model.lm_head,),
            )

        def capture(batch: TrainingMicrobatch) -> RoutingSlot:
            # Decoder training counts one forward and two backward matmuls.
            metrics.num_flops_since_last_log += estimate(batch.as_input_dict()) // 3
            return capture_routes(batch)

        data = iter(data_iterable)
        normal = super().microbatch_generator(data)
        while True:
            schedule = engine.schedule
            if schedule is None:
                yield next(normal)
                continue

            step = schedule.next_step(
                engine.num_completed_steps,
                data,
                self.gradient_accumulation_steps,
                capture,
            )
            engine.slots.extend(step.slots)
            step.slots.clear()
            # Credit the consumed batches after Trainer.train_step resets its
            # metrics window. Future batches are still pending in the queue.
            for batch, elapsed in zip(step.batches, step.load_times, strict=True):
                metrics.ntokens_since_last_log += (
                    self.config.training.num_tokens_per_microbatch_per_dp_rank
                )
                metrics.data_loading_times.append(elapsed)
                yield batch
