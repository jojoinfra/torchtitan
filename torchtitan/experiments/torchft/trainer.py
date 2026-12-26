# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, cast

import torch

from torchtitan.config import PrecisionConfig
from torchtitan.distributed import ParallelismContext, utils as dist_utils
from torchtitan.distributed.accelerator_graph import accelerator_graphs_supported
from torchtitan.experiments.torchft.checkpoint import TorchFTCheckpointManager
from torchtitan.experiments.torchft.config.job_config import FaultTolerance
from torchtitan.experiments.torchft.manager import (
    maybe_semi_sync_training,
    TorchFTManager,
)
from torchtitan.experiments.torchft.optimizer import (
    TorchFTOptim,
    TorchFTOptimizersContainer,
)
from torchtitan.models.base import BaseModel
from torchtitan.observability import structured_logger as sl
from torchtitan.observability.metrics import build_device_memory_monitor
from torchtitan.tools import utils
from torchtitan.trainer import Trainer
from torchtitan.training_engine import StepCommit, TrainingEngine


logger = logging.getLogger(__name__)


class FaultTolerantTrainingEngine(TrainingEngine):
    """Training engine with TorchFT process groups and component adapters."""

    def __init__(
        self,
        config: "FaultTolerantTrainer.Config",
        *,
        model_config: BaseModel.Config,
        precision: PrecisionConfig,
        max_num_documents: int | None,
        output_dir: str,
    ) -> None:
        if config.optim.enable_accelerator_graph:
            raise ValueError("Optim accelerator graphs are not supported with TorchFT.")
        # The base constructor invokes the distributed-runtime hook.
        self.fault_tolerance = config.fault_tolerance
        if self.fault_tolerance.enable:
            self.log_subfolder = f"replica_{self.fault_tolerance.replica_id}"
        super().__init__(
            config,
            model_config=model_config,
            precision=precision,
            max_num_documents=max_num_documents,
            output_dir=output_dir,
        )

    def _initialize_distributed_runtime(self) -> None:
        device_module = utils.device_module
        # pyrefly: ignore [read-only]
        self.device = utils.get_local_device()
        device_module.set_device(self.device)

        global_ranks = []
        if self.fault_tolerance.enable:
            first_rank = (
                self.fault_tolerance.replica_id * self.fault_tolerance.group_size
            )
            last_rank = first_rank + self.fault_tolerance.group_size - 1
            global_ranks = list(range(first_rank, last_rank + 1))

        config = self.config
        dist_utils.configure_nccl_for_ulysses(
            self.model_config,
            device_type=self.device.type,
            comm_backend=config.comm.backend,
        )
        topology = dist_utils.init_distributed(
            config.comm,
            enable_cpu_backend=config.parallelism.storage_sharding.enable_cpu_offloading,
            base_folder=self.output_dir,
            ranks=global_ranks,
            pipeline_parallel_degree=config.parallelism.pipeline_parallel_degree,
        )
        self.ft_manager = self.fault_tolerance.build()
        if self.fault_tolerance.enable:
            # TORCHFT_TIMEOUT_SEC overrides fault_tolerance.timeout_ms.
            ft_timeout = self.ft_manager.manager._timeout.total_seconds()
            if ft_timeout >= config.comm.train_timeout_seconds:
                logger.warning(
                    f"torchft manager timeout ({ft_timeout} s) should be below "
                    f"comm.train_timeout_seconds ({config.comm.train_timeout_seconds}); "
                    "a slow process group reconfiguration can otherwise abort the replica."
                )
        self.parallelism_context = ParallelismContext.from_config(
            config.parallelism,
            topology,
            dump_folder=self.output_dir,
            process_group_options=config.comm.process_group_options,
        )
        dist_utils.set_pg_timeouts(
            timeout=timedelta(seconds=config.comm.init_timeout_seconds),
            parallelism_context=self.parallelism_context,
        )
        self.garbage_collector = config.garbage_collector.build()
        dist_utils.set_determinism(
            self.parallelism_context,
            self.device,
            config.debug,
            distinct_seed_mesh_axes=config.debug.distinct_seed_mesh_axes,
        )
        self.device_memory_monitor = build_device_memory_monitor()

    def _initialize_model(
        self,
        *,
        hf_assets_path: str,
        create_seed_checkpoint: bool = False,
    ) -> None:
        super()._initialize_model(
            hf_assets_path=hf_assets_path,
            create_seed_checkpoint=create_seed_checkpoint,
        )
        self.ft_manager.maybe_set_all_reduce_hook(self.model_parts)

    def _initialize_optim(self) -> None:
        super()._initialize_optim()
        if isinstance(self.optim, TorchFTOptim):
            self.optim.configure_fault_tolerance(self.ft_manager)
        if isinstance(self.optim.optimizers, TorchFTOptimizersContainer):
            self.optim.optimizers.configure_fault_tolerance(self.ft_manager)

    def optim_step(self) -> StepCommit | None:
        """Apply the quorum vote to the train state loaded by any recovery."""
        if not (self.ft_manager.enabled and self.ft_manager.use_async_quorum):
            return super().optim_step()
        assert isinstance(self.optim.optimizers, TorchFTOptimizersContainer)
        with sl.log_trace_span("optim_step"):
            if hasattr(self, "checkpointer"):
                self.checkpointer.maybe_wait_for_staging()
            grad_norm = self.optim.step(
                self.loss, current_step=self.num_completed_steps + 1
            )
            # TorchFTOptim.step advances the LR schedule only on a commit, so a
            # voted-out step runs again with the same step and LR.
            if not self.optim.optimizers.step_committed:
                return None
            # should_commit() can load a different step during optim.step().
            self.num_completed_steps += 1
            if self.optim.ema is not None:
                self.optim.ema.step(self.num_completed_steps)
            return StepCommit(self.num_completed_steps, grad_norm)

    def _initialize_checkpointer(
        self,
        *,
        extra_states: dict[str, torch.distributed.checkpoint.stateful.Stateful] | None,
        sd_adapter: Any | None,
    ) -> None:
        checkpointer_config = self.config.checkpointer
        if checkpointer_config is None:
            return
        self.checkpointer = checkpointer_config.build(
            model_parts=self.model_parts,
            optimizers=self.optim.optimizers,
            lr_schedulers=self.optim.lr_schedulers,
            ema=self.optim.ema,
            extra_states={"train_state": self, **(extra_states or {})},
            sd_adapter=sd_adapter,
            base_folder=self.output_dir,
            ft_manager=self.ft_manager,
        )


class FaultTolerantTrainer(Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        checkpointer: TorchFTCheckpointManager.Config | None = None
        fault_tolerance: FaultTolerance = field(default_factory=FaultTolerance)

        def __post_init__(self):
            Trainer.Config.__post_init__(self)
            # optim_step reads the commit vote of a per-step quorum from the
            # TorchFT optimizer container.
            if (
                self.fault_tolerance.enable
                and self.fault_tolerance.semi_sync_method is None
                and not (
                    isinstance(self.optim, TorchFTOptim.Config)
                    and isinstance(
                        self.optim.optimizer, TorchFTOptimizersContainer.Config
                    )
                )
            ):
                raise ValueError(
                    "Fault tolerance with a per-step quorum needs optim to be a "
                    "TorchFTOptim.Config and optim.optimizer a "
                    "TorchFTOptimizersContainer.Config, not "
                    f"{type(self.optim).__name__} and "
                    f"{type(self.optim.optimizer).__name__}."
                )

    engine_cls = FaultTolerantTrainingEngine

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        if self._ft_manager.enabled and self._ft_manager.use_async_quorum:
            # Complete pending loss reductions before the next quorum can
            # reconfigure the replica process group.
            optimizers = self.engine.optim.optimizers
            assert isinstance(optimizers, TorchFTOptimizersContainer)
            optimizers.register_pre_quorum_hook(self.metrics_processor.flush)
            self.metrics_pg = self._ft_manager.loss_sync_pg

    @property
    def _ft_manager(self) -> TorchFTManager:
        return cast(FaultTolerantTrainingEngine, self.engine).ft_manager

    def _get_dp_info(self) -> tuple[int, int, list[int] | None]:
        degree, rank, ranks = super()._get_dp_info()
        world_size, shard = self._ft_manager.get_dp_info(degree, rank)
        # Local DP ranks cannot exchange data across replica groups.
        return world_size, shard, ranks if world_size == degree else None

    def _get_gradient_accumulation_steps(self, num_tokens_per_iteration: int) -> int:
        steps = super()._get_gradient_accumulation_steps(num_tokens_per_iteration)
        if (
            steps > 1
            and self._ft_manager.enabled
            and self.engine.parallelism_context.fsdp_enabled
            and not self.config.training.disable_accelerator_graphs
            and accelerator_graphs_supported()
        ):
            raise ValueError(
                "TorchFT does not support accelerator-graphed FSDP gradient accumulation."
            )
        return steps

    @property
    def _validation_accelerator_graph_enabled(self) -> bool:
        if super()._validation_accelerator_graph_enabled:
            logger.warning("TorchFT validation runs without accelerator graphs.")
        return False

    def _optim_step_with_lr(self) -> tuple[StepCommit | None, dict[str, float]]:
        optimizers = self.engine.optim.optimizers
        lr = optimizers.optimizers[0].param_groups[0]["lr"]
        commit = self.engine.optim_step()
        # A quorum can load a different LR during optim_step. The container
        # records the actual LR immediately after the vote, before the update.
        if (
            isinstance(optimizers, TorchFTOptimizersContainer)
            and optimizers.step_lr is not None
        ):
            lr = optimizers.step_lr
        return commit, {"lr": lr}

    def _train_loop(self) -> None:
        engine = cast(FaultTolerantTrainingEngine, self.engine)
        with maybe_semi_sync_training(
            engine.fault_tolerance,
            ft_manager=engine.ft_manager,
            model=engine.model_parts[0],
            n_layers=len(getattr(engine.model_config, "layers", ())),
            optimizer=engine.optim.optimizers,
            fragment_fn=getattr(engine.model_cls, "_fragment", None),
        ):
            super()._train_loop()
