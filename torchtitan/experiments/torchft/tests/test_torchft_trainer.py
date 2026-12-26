# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from contextlib import nullcontext
from datetime import timedelta
from functools import partial
from importlib import import_module
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import call, MagicMock, Mock, patch

import pytest
import torch

import torchtitan.experiments.torchft.trainer as ft
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import AdamW, LRSchedulersContainer
from torchtitan.components.validator import Validator
from torchtitan.config import override
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import LoRATransform
from torchtitan.distributed import DistributedTopology, ParallelismContext
from torchtitan.experiments.torchft.manager import TorchFTManager
from torchtitan.experiments.torchft.optimizer import (
    TorchFTOptim,
    TorchFTOptimizersContainer,
)
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.llama3 import build_model_config
from torchtitan.models.muse_glimmer import (
    build_model_config as build_muse_glimmer_config,
)
from torchtitan.observability.metrics import MetricsProcessor, TensorBoardLogger
from torchtitan.training_engine import ForwardBackwardResult, StepCommit, TrainingEngine


def test_decoder_accepts_wrapped_transformer_blocks() -> None:
    class WrappedBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = SimpleNamespace(inner_attention=torch.nn.Identity())
            self.attention_metadata: object | None = None

        def forward(
            self,
            x: torch.Tensor,
            attention_metadata: object,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None,
            aux_loss_denominator: torch.Tensor | None,
        ) -> torch.Tensor:
            del aux_loss_denominator
            self.attention_metadata = attention_metadata
            return x + 1

    model = object.__new__(Decoder)
    torch.nn.Module.__init__(model)
    model.tok_embeddings = torch.nn.Identity()
    wrapped_block = WrappedBlock()
    model.layers = torch.nn.ModuleDict({"0": wrapped_block})
    model.norm = torch.nn.Identity()
    model.lm_head = torch.nn.Identity()
    model._skip_lm_head = False

    tokens = torch.zeros(2, 3)
    output = model(
        tokens,
        positions=torch.arange(2),
        attention_metadata=cast(Any, {torch.nn.Identity: "metadata"}),
    )

    torch.testing.assert_close(output, tokens + 1)
    assert wrapped_block.attention_metadata == "metadata"


def test_ft_applies_ffn_lora_override_before_model_build(monkeypatch):
    # Restore shared registration and distributed state after this test.
    monkeypatch.setattr(import_module("torchtitan.config.override"), "_REGISTRY", {})

    @override(target=DenseFeedForward.Config)
    def ffn_lora(config):
        return LoRATransform(rank=1, alpha=1.0).transform(config)

    config = ft.FaultTolerantTrainer.Config(
        model=build_model_config(
            "debugmodel",
            seq_len=2048,
            attn_backend="flex",
            parallelism=ParallelismConfig(),
        ),
        tokenizer=None,
        loss=CrossEntropyLoss.Config(),
    )
    config.override.imports = [f"{__name__}.ffn_lora"]

    def initialize_distributed_runtime(engine):
        engine.device = torch.device("cpu")
        engine.parallelism_context = ParallelismContext.from_config(
            config.parallelism,
            DistributedTopology(world_size=1),
            dump_folder=config.dump_folder,
            process_group_options={},
        )
        engine.ft_manager = config.fault_tolerance.build()
        engine.garbage_collector = None
        engine.device_memory_monitor = SimpleNamespace()

    class ModelBuildReachedError(Exception):
        """Stop FT initialization at the model-build boundary."""

    built_ffns = []

    def build_model(model_config):
        built_ffns.append(model_config.layers[0].feed_forward.build())
        raise ModelBuildReachedError

    # Bypass hardware/data setup, but keep config updates and FFN building real.
    monkeypatch.setattr(
        ft.FaultTolerantTrainingEngine,
        "_initialize_distributed_runtime",
        initialize_distributed_runtime,
    )
    monkeypatch.setattr(
        ParallelismContext,
        "activate_spmd",
        lambda self: nullcontext(),
    )
    monkeypatch.setattr(
        type(config.dataloader),
        "build",
        lambda self, **kwargs: SimpleNamespace(max_num_documents=None),
    )
    monkeypatch.setattr(
        type(config.metrics),
        "build",
        lambda self, **kwargs: SimpleNamespace(color=""),
    )
    monkeypatch.setattr(type(config.model), "build", build_model)

    with (
        patch.object(ft.FaultTolerantTrainingEngine, "close") as close,
        pytest.raises(ModelBuildReachedError),
    ):
        ft.FaultTolerantTrainer(config)
    close.assert_called_once()

    assert hasattr(built_ffns[0].w13, "lora_a"), "FT ignored the FFN LoRA override"


@pytest.mark.parametrize("pp_degree, training_graphs", [(1, True), (2, False)])
def test_ft_initializes_replica_data_and_eager_validation(pp_degree, training_graphs):
    parallelism = ParallelismConfig(
        pipeline_parallel_degree=pp_degree, num_pp_microbatches=2
    )
    config = ft.FaultTolerantTrainer.Config(
        model=build_muse_glimmer_config(
            "debugmodel", seq_len=2048, attn_backend="flex", parallelism=parallelism
        ),
        tokenizer=None,
        loss=CrossEntropyLoss.Config(),
        parallelism=parallelism,
        fault_tolerance=ft.FaultTolerance(
            enable=True, group_size=3, replica_id=1, semi_sync_method="diloco"
        ),
        validator=Validator.Config(steps=1),
        metrics=MetricsProcessor.Config(loggers=[TensorBoardLogger.Config()]),
    )
    config.training.disable_accelerator_graphs = not training_graphs
    tokens = config.training.num_tokens_per_microbatch_per_dp_rank
    # Two local DP ranks on each of three replicas, accumulating two iterations.
    config.training.num_tokens_per_train_step = tokens * pp_degree * 6 * 2

    def initialize_runtime(engine):
        manager = engine.ft_manager = object.__new__(TorchFTManager)
        manager._manager = Mock()
        manager.use_async_quorum = False
        manager.group_size = engine.fault_tolerance.group_size
        manager.replica_id = engine.fault_tolerance.replica_id
        engine.device = torch.device("cpu")
        engine.device_memory_monitor = Mock(device_name="cpu")
        engine.parallelism_context = Mock(
            dp_enabled=True,
            pp_enabled=pp_degree > 1,
            fsdp_enabled=False,
            pp=pp_degree,
            world_size=2 * pp_degree,
        )
        mesh = engine.parallelism_context.get_mesh.return_value
        mesh.size.return_value = 2
        mesh.get_local_rank.return_value = 1

    def initialize(engine, **kwargs):
        engine.optim = Mock()
        engine.model_parts = []
        engine.model_device_mem_stats = Mock(max_reserved_gib=0, max_reserved_pct=0)
        engine._forward_backward_accelerator_graph_enabled = training_graphs
        engine.loss_fn = Mock()
        engine.pp_schedule = engine.pp_has_first_stage = engine.pp_has_last_stage = None

    with (
        patch.object(
            ft.FaultTolerantTrainingEngine,
            "_initialize_distributed_runtime",
            initialize_runtime,
        ),
        patch.object(ft.FaultTolerantTrainingEngine, "initialize", initialize),
        patch.object(torch.distributed, "get_process_group_ranks", return_value=[0, 1]),
        patch.object(torch.distributed, "get_rank", return_value=2 * (pp_degree - 1)),
        patch.object(type(config.dataloader), "build") as loader,
        patch.object(TensorBoardLogger.Config, "build") as logger,
        patch(
            "torchtitan.components.validator.accelerator_graphs_supported",
            return_value=True,
        ),
    ):
        trainer = config.build()

    data = loader.call_args.kwargs
    assert data["dp_world_size"] == trainer.validator.dp_world_size == 6
    assert data["dp_rank"] == trainer.validator.dp_rank == 3
    assert data["dp_ranks"] is None
    assert data["tokenizer"] is None
    assert trainer.gradient_accumulation_steps == 2
    assert not trainer.validator._accelerator_graph_enabled
    assert logger.call_args.kwargs["log_dir"].endswith("/replica_1")


def test_ft_rejects_accelerator_graphed_fsdp_gradient_accumulation(monkeypatch) -> None:
    config = ft.FaultTolerantTrainer.Config(
        model=build_model_config(
            "debugmodel",
            seq_len=2048,
            attn_backend="flex",
            parallelism=ParallelismConfig(),
        ),
        tokenizer=None,
        loss=CrossEntropyLoss.Config(),
    )
    config.fault_tolerance.enable = True
    config.training.disable_accelerator_graphs = False
    config.training.num_tokens_per_train_step = (
        2 * config.training.num_tokens_per_microbatch_per_dp_rank
    )
    engine = SimpleNamespace(
        parallelism_context=SimpleNamespace(
            dp_enabled=False,
            pp_enabled=False,
            fsdp_enabled=True,
        ),
        ft_manager=SimpleNamespace(
            enabled=True, get_dp_info=lambda degree, rank: (degree, rank)
        ),
        device_memory_monitor=SimpleNamespace(),
    )

    monkeypatch.setattr(
        ft.FaultTolerantTrainer, "engine_cls", Mock(return_value=engine)
    )
    monkeypatch.setattr(ft, "accelerator_graphs_supported", lambda: True)

    with pytest.raises(
        ValueError,
        match="does not support accelerator-graphed FSDP gradient accumulation",
    ):
        ft.FaultTolerantTrainer(config)


def test_ft_training_engine_rejects_optimizer_accelerator_graph() -> None:
    config = SimpleNamespace(
        optim=SimpleNamespace(enable_accelerator_graph=True),
    )

    with (
        patch.object(TrainingEngine, "__init__") as init,
        pytest.raises(ValueError, match="not supported with TorchFT"),
    ):
        ft.FaultTolerantTrainingEngine(
            config,
            model_config=MagicMock(),
            precision=MagicMock(),
            max_num_documents=None,
            output_dir="",
        )

    init.assert_not_called()


@pytest.mark.parametrize(
    ("dp_degree", "cp_degree", "use_ft_pg", "committed"),
    [
        (1, 1, True, True),
        (1, 2, True, True),
        (2, 2, True, True),
        (1, 2, False, True),
        (2, 2, False, True),
        (2, 2, True, False),
    ],
)
def test_ft_averages_logged_loss_and_flops_by_active_replica_count(
    monkeypatch, dp_degree, cp_degree, use_ft_pg, committed
):
    dp_cp_enabled = dp_degree * cp_degree > 1
    loss_mesh = SimpleNamespace(size=lambda: dp_degree * cp_degree)
    dp_mesh = (
        Mock(size=lambda: dp_degree, get_local_rank=lambda: 0)
        if dp_degree > 1
        else None
    )
    ft_pg = Mock(size=lambda: 2) if use_ft_pg else None
    cp_mesh = SimpleNamespace()
    meshes = {"dp": dp_mesh, "cp": cp_mesh, "loss": loss_mesh}
    optimizers, lr_schedulers = _optimizer_and_lr_schedulers()
    engine = Mock(
        spec=ft.FaultTolerantTrainingEngine,
        config=Mock(training=Mock(disable_accelerator_graphs=True)),
        device=torch.device("cpu"),
        parallelism_context=Mock(
            dp_enabled=dp_degree > 1,
            dp_cp_enabled=dp_cp_enabled,
            pp_enabled=False,
            ep_enabled=False,
            dp_replicate=1,
            dp_shard=dp_degree,
            cp=cp_degree,
            get_mesh=Mock(side_effect=meshes.__getitem__),
            get_optional_mesh=Mock(side_effect=meshes.__getitem__),
        ),
        ft_manager=Mock(
            enabled=True,
            use_async_quorum=use_ft_pg,
            loss_sync_pg=ft_pg,
            group_size=4,
            get_dp_info=Mock(return_value=(dp_degree * 4, 0)),
        ),
        device_memory_monitor=Mock(device_name="cpu"),
        model_device_mem_stats=Mock(max_reserved_gib=0, max_reserved_pct=0),
        model_parts=[],
        has_quantization=False,
        optim=Mock(optimizers=optimizers, lr_schedulers=lr_schedulers),
        num_completed_steps=1,
        ntokens_seen=4,
        model_config=SimpleNamespace(mtp_layers=None),
    )

    def forward_backward(**kwargs):
        optimizers.zero_grad()
        return ForwardBackwardResult(torch.tensor(2.0), [], 400)

    def optim_step():
        if not committed:
            return None
        engine.num_completed_steps += 1
        return StepCommit(engine.num_completed_steps, torch.tensor(0.0))

    engine.forward_backward.side_effect = forward_backward
    engine.optim_step = Mock(side_effect=optim_step)
    optimizers.configure_fault_tolerance(engine.ft_manager)
    config = Mock(
        override=Mock(imports=[]),
        validator=None,
        training=Mock(
            num_tokens_per_microbatch_per_dp_rank=4, num_tokens_per_train_step=-1
        ),
    )
    config.metrics.build.return_value.gpu_peak_flops = None
    config.metrics.build.return_value.num_commits_since_last_log = 0
    config.metrics.build.return_value.num_flops_since_last_log = 0
    with (
        patch.object(ft.FaultTolerantTrainer, "engine_cls", return_value=engine),
        patch.object(
            torch.distributed,
            "get_process_group_ranks",
            return_value=list(range(dp_degree)),
        ),
    ):
        trainer = ft.FaultTolerantTrainer(config)

    # When enabled, the FT group has two active replicas, despite group_size=4.
    logged_sums = [
        torch.tensor(4.0),
        torch.tensor(8),
        torch.tensor([400.0, 1.0], dtype=torch.float64)
        * dp_degree
        * (2 if use_ft_pg else 1),
    ]

    def dist_sum_tensor(value, mesh, *ft_pg):
        # Token counts are summed over DP only; logged values also take ft_pg.
        if mesh is cp_mesh:
            return value * cp_degree
        return logged_sums.pop(0) if ft_pg else value * dp_degree

    monkeypatch.setattr(
        ft.dist_utils, "dist_sum_tensor", Mock(side_effect=dist_sum_tensor)
    )
    monkeypatch.setattr(
        ft.dist_utils, "dist_max_tensor", Mock(return_value=torch.tensor(2.0))
    )
    monkeypatch.setattr(
        "torchtitan.trainer.collect_aux_loss_metrics", Mock(return_value={})
    )

    microbatch = SimpleNamespace(
        labels=torch.arange(4),
        loss_token_counts=torch.tensor(4),
        routing_token_counts=torch.tensor([4]),
        as_input_dict=lambda: {
            "positions": torch.arange(4),
            "padding_mask": torch.zeros(4, dtype=torch.bool),
        },
    )
    # The previous log's reductions must finish before quorum reconfiguration.
    call_order = Mock()
    call_order.attach_mock(trainer.metrics_processor.flush, "flush")
    call_order.attach_mock(engine.ft_manager.manager.start_quorum, "start_quorum")
    trainer.train_step(iter([microbatch]))
    if use_ft_pg:
        assert call_order.mock_calls[:2] == [call.flush(), call.start_quorum()]
    else:
        assert call_order.mock_calls == [call.flush()]

    engine.forward_backward.assert_called_once()
    forward_backward_args = engine.forward_backward.call_args.kwargs
    assert forward_backward_args["microbatch_groups"] == [[microbatch]]
    torch.testing.assert_close(
        forward_backward_args["global_loss_token_counts"], torch.tensor(4 * dp_degree)
    )
    torch.testing.assert_close(
        forward_backward_args["global_routing_token_counts"],
        torch.tensor([4 * dp_degree]),
    )
    if not committed:
        # A voted-out step runs again as the same step: no log, no reduction.
        trainer.metrics_processor.log_async.assert_not_called()
        assert [c.args[1] for c in ft.dist_utils.dist_sum_tensor.call_args_list] == [
            dp_mesh
        ]
        ft.dist_utils.dist_max_tensor.assert_not_called()
        return
    trainer.metrics_processor.log_async.assert_called_once()
    step, logged_loss, *_ = trainer.metrics_processor.log_async.call_args.args
    assert step == 2
    assert logged_loss == (4.0 if dp_cp_enabled and not use_ft_pg else 2.0)
    logged = trainer.metrics_processor.log_async.call_args.kwargs
    assert logged["num_flops"] == 400
    assert logged["trace_scalars"]["global_valid_tokens"] == 4 * dp_degree
    reduces_flops = dp_cp_enabled and (dp_degree > 1 or use_ft_pg)
    logged_sum_calls = [
        call.args
        for call in ft.dist_utils.dist_sum_tensor.call_args_list
        if len(call.args) == 3
    ]
    assert len(logged_sum_calls) == 2 * dp_cp_enabled + reduces_flops
    if reduces_flops:
        _, reduced_mesh, reduced_ft_pg = logged_sum_calls[-1]
        assert reduced_mesh is dp_mesh
        assert reduced_ft_pg is ft_pg


class _CommittedStepManager:
    """TorchFT's Manager as the engine sees it: votes, and the committed step."""

    def __init__(self, votes, use_async_quorum=True):
        self.votes = iter(votes)
        self.use_async_quorum = use_async_quorum
        self.step = 0
        # A recovery to the healthy replica's TorchFT step, whose TorchTitan
        # step is that plus source_step_offset.
        self.recover_to = None
        self.source_step_offset = 0
        self.load_train_state = None

    def _recover(self):
        if self.recover_to is not None:
            self.step, self.recover_to = self.recover_to, None
            self.load_train_state(
                {"step": self.step + self.source_step_offset, "ntokens_seen": 4}
            )

    def start_quorum(self):
        # The synchronous quorum applies the healthy replica's step and state
        # in start_quorum, before the forward pass.
        if not self.use_async_quorum:
            self._recover()

    def should_commit(self):
        # The async quorum applies them in should_commit, before the vote.
        self._recover()
        vote = next(self.votes)
        self.step += vote
        return vote

    def current_step(self):
        return self.step


def _optimizer_and_lr_schedulers():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.grad = torch.ones_like(model.weight)
    optimizers = TorchFTOptimizersContainer(
        TorchFTOptimizersContainer.Config(
            optimizers=[AdamW.Config(pattern=r".*", lr=0.1, fused=False)],
        ),
        model_parts=[model],
    )
    lr_schedulers = LRSchedulersContainer.Config(warmup_steps=30).build(
        optimizers=optimizers, training_steps=30
    )
    return optimizers, lr_schedulers


def _train_state_loader(engine, lr_schedulers):
    """Load a train state as a checkpoint load or a recovery does: the step
    (TRAIN_STATE), the LR epoch (LR_SCHEDULER) and the learning rate in the
    optimizer's param groups (OPTIMIZER)."""

    def load(state_dict):
        ft.FaultTolerantTrainingEngine.load_state_dict(engine, state_dict)
        lr_schedulers.load_state_dict({"last_epoch": state_dict["step"]})
        for scheduler in lr_schedulers.schedulers:
            for group, lr in zip(
                scheduler.optimizer.param_groups, scheduler.get_last_lr(), strict=True
            ):
                group["lr"] = lr

    return load


# A param-group LR from a checkpoint's optimizer state, unlike any scheduled LR.
_CHECKPOINT_LR = 0.0777


def _replica_group_logs(
    monkeypatch,
    votes,
    recover_to=None,
    source_step_offset=0,
    loaded_step=None,
    recover_attempt=-1,
    load_lr_schedule=True,
):
    """Run train_step on one replica group for each vote, with the engine's
    real optim_step, and return whether each attempt ran the log-step
    reduction over loss_sync_pg. The attempt at index ``recover_attempt`` (by
    default the last) recovers to ``recover_to``; ``loaded_step`` is the step
    of a checkpoint loaded first, with its LR schedule if ``load_lr_schedule``,
    or else with only the param groups' LR the checkpoint's optimizer state
    holds (``_CHECKPOINT_LR``)."""
    manager = _CommittedStepManager(votes=votes)
    manager.source_step_offset = source_step_offset
    optimizers, lr_schedulers = _optimizer_and_lr_schedulers()
    optimizers.configure_fault_tolerance(
        SimpleNamespace(manager=manager, use_async_quorum=True)
    )
    ft_pg = Mock(size=lambda: 3)
    loss_mesh = SimpleNamespace(size=lambda: 2)
    meshes = {"dp": None, "cp": None, "loss": loss_mesh}
    engine = Mock(
        spec=ft.FaultTolerantTrainingEngine,
        config=Mock(training=Mock(disable_accelerator_graphs=True)),
        device=torch.device("cpu"),
        parallelism_context=Mock(
            dp_enabled=False,
            dp_cp_enabled=True,
            pp_enabled=False,
            ep_enabled=False,
            dp_replicate=1,
            dp_shard=1,
            cp=2,
            get_mesh=Mock(side_effect=meshes.__getitem__),
            get_optional_mesh=Mock(side_effect=meshes.__getitem__),
        ),
        ft_manager=SimpleNamespace(
            enabled=True,
            use_async_quorum=True,
            manager=manager,
            loss_sync_pg=ft_pg,
            group_size=4,
        ),
        optim=SimpleNamespace(
            optimizers=optimizers,
            lr_schedulers=lr_schedulers,
            ema=None,
            _quorum_manager=manager,
            _is_first_step_call=False,
        ),
        num_completed_steps=0,
        ntokens_seen=4,
        loss=torch.tensor(2.0),
        model_config=SimpleNamespace(mtp_layers=None),
        forward_backward=Mock(
            return_value=ForwardBackwardResult(torch.tensor(2.0), [], 400)
        ),
    )

    # Exercise the real vote and update without computing gradients.
    def run_update(loss):
        optimizers.step_with_quorum()
        return torch.tensor(0.0)

    engine.optim._run_update = run_update
    engine.optim.step = partial(TorchFTOptim.step, engine.optim)
    engine.optim_step = lambda: ft.FaultTolerantTrainingEngine.optim_step(engine)
    engine.sdc_replayer = None
    manager.load_train_state = _train_state_loader(engine, lr_schedulers)
    if loaded_step is not None:
        if load_lr_schedule:
            manager.load_train_state({"step": loaded_step, "ntokens_seen": 4})
        else:
            # lr_scheduler excluded from loading: the LR epoch stays 0, and
            # the OPTIMIZER load restores the param groups' LR.
            ft.FaultTolerantTrainingEngine.load_state_dict(
                engine, {"step": loaded_step, "ntokens_seen": 4}
            )
            for group in optimizers.optimizers[0].param_groups:
                group["lr"] = _CHECKPOINT_LR
    metrics_processor = MetricsProcessor.Config(log_freq=10).build(
        parallelism_context=engine.parallelism_context,
        device_memory_monitor=Mock(device_name="cpu"),
    )
    metrics_processor.flush = Mock()
    metrics_processor.log_async = Mock(wraps=metrics_processor.log_async)
    metrics_processor.reset = Mock(wraps=metrics_processor.reset)
    reduced = []
    resets = []
    end_to_end_divisors = []
    trainer = object.__new__(ft.FaultTolerantTrainer)
    trainer.engine = engine
    trainer.metrics_processor = metrics_processor
    trainer.metrics_pg = ft_pg
    trainer.gradient_accumulation_steps = trainer.num_pp_microbatches = 1
    # A new tensor per call: the trainer divides the results in place.
    dist_sum = Mock(
        side_effect=lambda value, *args: value * 3 if value.ndim else torch.tensor(6.0)
    )
    monkeypatch.setattr(ft.dist_utils, "dist_sum_tensor", dist_sum)
    monkeypatch.setattr(
        ft.dist_utils, "dist_max_tensor", Mock(return_value=torch.tensor(2.0))
    )
    monkeypatch.setattr(
        "torchtitan.trainer.collect_aux_loss_metrics", Mock(return_value={})
    )
    microbatch = SimpleNamespace(
        labels=torch.arange(4),
        loss_token_counts=torch.tensor(4),
        routing_token_counts=torch.tensor([4]),
        as_input_dict=lambda: {
            "positions": torch.arange(4),
            "padding_mask": torch.zeros(4, dtype=torch.bool),
        },
    )
    recover_attempt %= len(votes)
    for attempt in range(len(votes)):
        if attempt == recover_attempt:
            manager.recover_to = recover_to
        dist_sum.reset_mock()
        commit = trainer.train_step(iter([microbatch]))
        if metrics_processor.reset.call_count > len(resets):
            resets.append(attempt)
        if metrics_processor.log_async.call_count > len(end_to_end_divisors):
            end_to_end_divisors.append(metrics_processor._pending.num_commits)
        assert (commit is not None) == votes[attempt]
        if commit is not None:
            assert commit.step == engine.num_completed_steps
        reduced.append(any(c.args[2:] == (ft_pg,) for c in dist_sum.call_args_list))
    log_async = metrics_processor.log_async
    log_async.end_to_end_divisors = end_to_end_divisors
    log_async.resets = resets
    return reduced, engine.num_completed_steps, log_async, lr_schedulers


def test_ft_replica_groups_agree_on_the_log_step(monkeypatch) -> None:
    """Replica groups whose attempt counts differ agree on should_log.

    In the last quorum, all three groups commit step 20, a log step (every 10
    steps): A after 20 committed attempts, B after 21 attempts of which one
    was not committed, and C, which committed two steps of its own, then
    healed to step 19. All of them must run the reduction over loss_sync_pg
    there, or one of them waits in it while the others are in the next step's
    quorum.
    """
    a, a_step, a_log, _ = _replica_group_logs(monkeypatch, [True] * 20)
    b, b_step, _, _ = _replica_group_logs(
        monkeypatch, [True] * 18 + [False, True, True]
    )
    # C commits two steps of its own before it heals, so its step before the vote
    # (3) is not a log step: deciding should_log before should_commit would skip.
    c, c_step, c_log, c_lr_schedulers = _replica_group_logs(
        monkeypatch, [True] * 3, recover_to=19
    )
    # The schedulers are at the committed step, so a checkpoint saved next
    # records step 20.
    assert c_lr_schedulers.state_dict() == {"last_epoch": 20}

    assert [a[-1], b[-1], c[-1]] == [True, True, True]
    assert a_step == b_step == c_step == 20
    # So do steps 1 and 10, the other log steps.
    assert [i for i, r in enumerate(a) if r] == [0, 9, 19]
    assert [i for i, r in enumerate(b) if r] == [0, 9, 20]
    # The logged loss is the sum over the replicas divided by their count.
    assert a_log.call_args.args[:2] == (20, 2.0)
    assert c_log.call_args.args[:2] == (20, 2.0)
    # C stepped with step 20's learning rate, loaded in the recovery, and its
    # time since its last log (step 1) covers the two attempts it ran since.
    assert c_log.call_args.kwargs["extra_metrics"]["lr"] == pytest.approx(
        a_log.call_args.kwargs["extra_metrics"]["lr"]
    )
    assert a_log.end_to_end_divisors[-1] == 10
    assert c_log.end_to_end_divisors[-1] == 2


@pytest.mark.parametrize(
    "votes", [[True], [False, True]], ids=["vote-yes", "vote-no-then-yes"]
)
def test_ft_logs_the_learning_rate_the_optimizer_stepped_with(
    monkeypatch, votes
) -> None:
    """The logged LR is the one the optimizer stepped with, also when the LR
    schedule's epoch is not the step, as after a resume with lr_scheduler in
    checkpointer.exclude_from_loading while the optimizer state, with its
    param groups' LR, is loaded. A voted-out attempt undoes exactly one step
    of the LR schedule and restores the LR it was about to step with, so the
    retry steps with the same LR."""
    _, step, log, lr_schedulers = _replica_group_logs(
        monkeypatch, votes, loaded_step=19, load_lr_schedule=False
    )
    assert step == 20
    assert lr_schedulers.state_dict() == {"last_epoch": 1}
    assert log.call_args.kwargs["extra_metrics"]["lr"] == _CHECKPOINT_LR


def _learning_rates(num_steps):
    """The learning rate of each step of a replica group that never healed."""
    optimizers, lr_schedulers = _optimizer_and_lr_schedulers()
    learning_rates = []
    for _ in range(num_steps):
        learning_rates.append(optimizers.optimizers[0].param_groups[0]["lr"])
        lr_schedulers.step()
    return learning_rates


@pytest.mark.parametrize(
    "votes, recover_attempt, recover_to, source_step_offset, loaded_step, "
    "logged_step, end_to_end_divisors, resets",
    [
        ([False, False, True], 0, None, 0, None, 1, [1], [0]),
        # Forward: steps 1 to 3 are committed (step 1 logged), the fourth
        # attempt heals to step 10, a log step, and the vote fails: it is not
        # logged. Steps 11 to 20 (a log step) are committed. The window since
        # step 1 covers the 12 committed attempts, not the 7 steps the
        # recovery moved it by.
        ([True] * 3 + [False] + [True] * 10, 3, 10, 0, None, 20, [1, 12], [0, 1]),
        # Backward: a group relaunched from the checkpoint of step 25 heals
        # to the live step 19 (TorchFT step 9 of a run resumed from step 10)
        # and the vote fails, then it commits step 20, a log step.
        ([False, True], 0, 9, 10, 25, 20, [1], [0]),
        # Backward by one, from the checkpoint of step 30, a log step, to the
        # live step 29. The next commit still counts even at the same global step.
        ([False, True], 0, 19, 10, 30, 30, [1], [0]),
        # No recovery: the first attempt after log step 10 is voted out and
        # retried. The retry continues the window that the failed attempt
        # started (no new window at attempt 11), so step 20's log covers both
        # attempts' time and tokens, divided by its 10 committed attempts.
        (
            [True] * 10 + [False] + [True] * 10,
            10,
            None,
            0,
            None,
            20,
            [1, 9, 10],
            [0, 1, 10],
        ),
    ],
    ids=[
        "initial-retries",
        "heal-forward",
        "heal-backward",
        "heal-backward-to-log-step",
        "retry",
    ],
)
def test_ft_voted_out_attempt_keeps_the_metrics_window(
    monkeypatch,
    votes,
    recover_attempt,
    recover_to,
    source_step_offset,
    loaded_step,
    logged_step,
    end_to_end_divisors,
    resets,
) -> None:
    """A voted-out attempt is not logged, and the next logged step's time since
    the last log is divided by the committed attempts the group ran since. A
    recovery moves the step whether the vote then passes or not, and a retry
    continues the window. The logged step has the LR epoch and the learning
    rate of a replica group that never healed."""
    reduced, step, log, lr_schedulers = _replica_group_logs(
        monkeypatch,
        votes,
        recover_to=recover_to,
        source_step_offset=source_step_offset,
        loaded_step=loaded_step,
        recover_attempt=recover_attempt,
    )
    assert reduced[recover_attempt] is False
    assert reduced[-1] is True
    assert step == logged_step
    assert lr_schedulers.state_dict() == {"last_epoch": logged_step}
    assert log.call_args.args[0] == logged_step
    assert log.call_args.kwargs["extra_metrics"]["lr"] == pytest.approx(
        _learning_rates(logged_step)[-1]
    )
    assert log.end_to_end_divisors == end_to_end_divisors
    assert log.resets == resets
    assert log.call_args.kwargs["num_flops"] == 400 * (len(votes) - resets[-1])


@pytest.mark.parametrize(
    "use_async_quorum, loaded_step, source_step_offset, attempts",
    [
        # A run resumed from step 3: committed, not committed, committed, then
        # a recovery to the TorchFT step 22 of a replica group whose TorchTitan
        # step is also 22: the recovered train state replaces the
        # checkpoint's.
        (
            True,
            3,
            0,
            [(None, True, 4), (None, False, 4), (None, True, 5), (22, True, 23)],
        ),
        # A recovery to TorchFT step 9 of a group whose TorchTitan step is 19,
        # and the vote fails: the step stays at the healed step, and the next
        # quorum commits step 20.
        (
            True,
            None,
            10,
            [(None, True, 1), (None, True, 2), (9, False, 19), (None, True, 20)],
        ),
        # With use_async_quorum=False, the recovery is applied in start_quorum,
        # before the forward pass, not in should_commit. The step follows the
        # healed step whether the vote then passes or not.
        (False, None, 10, [(None, True, 1), (9, True, 20)]),
        (False, None, 10, [(None, True, 1), (9, False, 19)]),
    ],
    ids=["resume", "heal-vote-no", "sync-heal-vote-yes", "sync-heal-vote-no"],
)
def test_ft_engine_advances_the_step_and_learning_rate_only_on_commit(
    use_async_quorum, loaded_step, source_step_offset, attempts
) -> None:
    """After each optim_step, the step, the train state's step, the LR epoch
    and the learning rate advance only if TorchFT committed the step, from
    the train state that a recovery loaded, if any."""
    learning_rates = _learning_rates(25)
    manager = _CommittedStepManager(
        votes=[vote for _, vote, _ in attempts], use_async_quorum=use_async_quorum
    )
    manager.source_step_offset = source_step_offset
    optimizers, lr_schedulers = _optimizer_and_lr_schedulers()
    # TorchFTManager.use_async_quorum is True for every per-step quorum.
    optimizers.configure_fault_tolerance(
        SimpleNamespace(manager=manager, use_async_quorum=True)
    )

    engine = object.__new__(ft.FaultTolerantTrainingEngine)
    engine.ft_manager = SimpleNamespace(
        enabled=True, use_async_quorum=True, manager=manager
    )

    def run_update(loss):
        optimizers.step_with_quorum()
        return torch.tensor(1.5)

    engine.optim = SimpleNamespace(
        optimizers=optimizers,
        lr_schedulers=lr_schedulers,
        ema=Mock(),
        _quorum_manager=manager,
        _is_first_step_call=False,
        _run_update=run_update,
    )
    engine.optim.step = partial(TorchFTOptim.step, engine.optim)
    engine.loss = torch.tensor(1.0)
    engine.sdc_replayer = None
    engine.num_completed_steps = 0
    engine.ntokens_seen = 0
    manager.load_train_state = _train_state_loader(engine, lr_schedulers)
    if loaded_step is not None:
        manager.load_train_state({"step": loaded_step, "ntokens_seen": 0})

    for recover_to, vote, committed_step in attempts:
        manager.recover_to = recover_to
        optimizers.zero_grad()
        engine.optim.ema.step.reset_mock()
        commit = engine.optim_step()
        if vote:
            assert commit == StepCommit(committed_step, torch.tensor(1.5))
            engine.optim.ema.step.assert_called_once_with(committed_step)
        else:
            assert commit is None
            engine.optim.ema.step.assert_not_called()
        assert engine.num_completed_steps == committed_step
        assert engine.state_dict()["step"] == committed_step
        assert lr_schedulers.state_dict() == {"last_epoch": committed_step}
        assert optimizers.optimizers[0].param_groups[0]["lr"] == pytest.approx(
            learning_rates[committed_step]
        )


@pytest.mark.parametrize(
    "start_step, attempts, num_steps",
    [
        # A first step that is not committed would otherwise save step 0, the
        # seed checkpoint's step.
        (0, [(False, 0), (True, 1), (True, 1)], 2),
        # The first attempt recovers to step 5 and its vote fails: the step
        # moved, nothing was committed. Steps 6 and 7 are committed.
        (0, [(False, 5), (True, 1), (True, 1)], 7),
        # A run resumed from step 3 commits steps 4 and 5.
        (3, [(True, 1), (True, 1)], 5),
    ],
    ids=["vote-no", "recovery-vote-no", "resume"],
)
def test_ft_trainer_checkpoints_only_committed_steps(
    monkeypatch, start_step, attempts, num_steps
) -> None:
    """Only committed attempts are checkpointed (by the vote, not by whether
    the step moved), and the process group timeouts drop to the training
    value once, after the first committed attempt of the process, which is
    not step 1 after a recovery or a resume."""
    trainer = object.__new__(ft.FaultTolerantTrainer)
    engine = trainer.engine = object.__new__(ft.FaultTolerantTrainingEngine)
    engine.num_completed_steps = start_step
    events = MagicMock()
    engine.load_checkpoint = events.load
    engine.save_checkpoint = Mock()
    engine.ft_manager = SimpleNamespace(enabled=True, replica_id=1)
    engine.fault_tolerance = None
    engine.model_parts = [torch.nn.Linear(1, 1)]
    engine.model_cls = torch.nn.Linear
    engine.model_config = SimpleNamespace()
    engine.optim = SimpleNamespace(optimizers=None)
    engine.parallelism_context = None
    engine.output_dir = ""
    engine.log_subfolder = "replica_1"
    attempts_iter = iter(attempts)

    def train_step(data_iterator):
        committed, moved = next(attempts_iter)
        engine.num_completed_steps += moved
        if committed:
            return StepCommit(engine.num_completed_steps, torch.tensor(1.0))
        return None

    trainer.config = engine.config = SimpleNamespace(
        profiler=Mock(build=Mock(return_value=events.profiler)),
        validator=Validator.Config(steps=1),
        training=SimpleNamespace(steps=num_steps),
        comm=SimpleNamespace(train_timeout_seconds=1),
    )
    trainer.validator = Mock()
    trainer.dataloader = []
    trainer.metrics_processor = Mock()
    trainer.train_step = Mock(side_effect=train_step)
    monkeypatch.setattr(
        ft, "maybe_semi_sync_training", Mock(return_value=events.semi_sync)
    )
    set_pg_timeouts = Mock()
    monkeypatch.setattr(ft.dist_utils, "set_pg_timeouts", set_pg_timeouts)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)

    trainer.train()

    assert trainer.train_step.call_count == len(attempts)
    engine.config.profiler.build.assert_called_once_with(
        global_step=start_step, base_folder="", leaf_folder="replica_1"
    )
    assert events.mock_calls == [
        call.load(),
        call.profiler.__enter__(),
        call.semi_sync.__enter__(),
        call.profiler.step(),
        call.profiler.step(),
        call.semi_sync.__exit__(None, None, None),
        call.profiler.__exit__(None, None, None),
    ]
    assert trainer.validator.validate.call_args_list == [
        call(engine.model_parts, num_steps - 1),
        call(engine.model_parts, num_steps),
    ]
    assert engine.save_checkpoint.call_args_list == [
        call(last_step=False),
        call(last_step=True),
    ]
    set_pg_timeouts.assert_called_once_with(
        timeout=timedelta(seconds=1), parallelism_context=None
    )


def test_ft_engine_installs_all_reduce_hook_after_model_initialization() -> None:
    engine = object.__new__(ft.FaultTolerantTrainingEngine)
    engine.model_parts = [object()]
    engine.ft_manager = SimpleNamespace(maybe_set_all_reduce_hook=MagicMock())

    with patch.object(TrainingEngine, "_initialize_model") as initialize_model:
        ft.FaultTolerantTrainingEngine._initialize_model(
            engine,
            hf_assets_path="",
        )

    initialize_model.assert_called_once()
    engine.ft_manager.maybe_set_all_reduce_hook.assert_called_once_with(
        engine.model_parts
    )


@pytest.mark.parametrize("committed", [True, False])
def test_ft_optim_steps_the_lr_schedule_only_on_commit(committed) -> None:
    """The optimizer owns the LR schedule. The engine applies EMA after recovery."""
    optim = SimpleNamespace(
        optimizers=Mock(spec=TorchFTOptimizersContainer, step_committed=committed),
        lr_schedulers=Mock(),
        ema=Mock(),
        _quorum_manager=Mock(),
        _is_first_step_call=False,
        _run_update=Mock(return_value=torch.tensor(1.5)),
    )
    grad_norm = TorchFTOptim.step(optim, torch.tensor(2.0), current_step=7)
    assert grad_norm == 1.5
    assert optim.lr_schedulers.step.call_count == int(committed)
    optim.ema.step.assert_not_called()
