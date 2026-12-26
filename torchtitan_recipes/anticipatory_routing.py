# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V3 recipes for the anticipatory routing experiment."""

from dataclasses import replace

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.config import derive
from torchtitan.experiments.anticipatory_routing.detector import LossSpikeDetector
from torchtitan.experiments.anticipatory_routing.router import anticipatory_router
from torchtitan.experiments.anticipatory_routing.schedule import (
    AnticipatoryRoutingConfig,
)
from torchtitan.experiments.anticipatory_routing.trainer import AnticipatoryTrainer
from torchtitan.trainer import Trainer

from torchtitan_recipes.tests.models.deepseek_v3 import (
    deepseek_v3_16b,
    deepseek_v3_debugmodel,
)


def to_anticipatory_config(
    base: Trainer.Config, *, anticipatory: AnticipatoryRoutingConfig, interval: int
) -> AnticipatoryTrainer.Config:
    target = f"{anticipatory_router.__module__}.{anticipatory_router.__name__}"
    return derive(
        base,
        AnticipatoryTrainer.Config,
        training=replace(base.training, disable_accelerator_graphs=True),
        override=replace(base.override, imports=[*base.override.imports, target]),
        checkpointer=replace(
            base.checkpointer or CheckpointManager.Config(),
            interval=interval,
            last_save_model_only=False,
        ),
        anticipatory=anticipatory,
    )


def anticipatory_deepseek_v3_debugmodel() -> AnticipatoryTrainer.Config:
    return to_anticipatory_config(
        deepseek_v3_debugmodel(),
        interval=2,
        anticipatory=AnticipatoryRoutingConfig(delay_steps=2, always_on=True),
    )


def anticipatory_deepseek_v3_debugmodel_spike() -> AnticipatoryTrainer.Config:
    return to_anticipatory_config(
        deepseek_v3_debugmodel(),
        interval=2,
        anticipatory=AnticipatoryRoutingConfig(
            delay_steps=2,
            active_steps=4,
            detector=LossSpikeDetector.Config(
                warmup_steps=2,
                z_threshold=2.0,
                onset_z_threshold=1.0,
                cooldown_steps=4,
            ),
        ),
    )


def anticipatory_deepseek_v3_16b() -> AnticipatoryTrainer.Config:
    return to_anticipatory_config(
        deepseek_v3_16b(),
        interval=100,
        anticipatory=AnticipatoryRoutingConfig(),
    )
