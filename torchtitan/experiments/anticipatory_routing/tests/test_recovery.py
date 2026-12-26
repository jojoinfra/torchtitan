# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU training loop with a small router, real Grain cursor and synchronous DCP."""

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import grain.python as grain
import torch
from grain import experimental

from torchtitan.components.checkpointer import (
    CheckpointManager,
    DATALOADER,
    TRAIN_STATE,
)
from torchtitan.components.data.loader import GrainDataLoader
from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    OptimizersContainer,
)
from torchtitan.experiments.anticipatory_routing.detector import LossSpikeDetector
from torchtitan.experiments.anticipatory_routing.engine import (
    AnticipatoryTrainingEngine,
)
from torchtitan.experiments.anticipatory_routing.router import AnticipatoryRouter
from torchtitan.experiments.anticipatory_routing.schedule import (
    AnticipatoryRoutingConfig,
)
from torchtitan.experiments.anticipatory_routing.trainer import AnticipatoryTrainer
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.observability.metrics import DeviceMemStats, MetricsProcessor


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.router = AnticipatoryRouter.Config(
            num_experts=4,
            top_k=2,
            score_func=Sigmoid.Config(),
            gate=HiMidLoLinear.Config(in_features=4, out_features=4),
        ).build()
        self.seen = []

    def preprocess_inputs(self, batch, **kwargs):
        return batch["input"], batch["labels"], {}, {}

    def forward(self, x):
        weights, ids, _ = self.router(x)
        self.seen.append((self.training, x[0, 0].item(), ids.tolist()))
        return weights


def _batch(i):
    return TokenizedTrainingMicrobatch(
        input=torch.eye(4) + i,
        labels=torch.zeros(4),
        positions=torch.arange(4),
        padding_mask=torch.zeros(4, dtype=torch.bool),
        loss_token_counts=torch.tensor(4),
        routing_token_counts=torch.tensor([4]),
    )


def _cpu_stub(cls) -> Any:
    """Build a partial test double without running accelerator setup."""
    return cls.__new__(cls)


def _train(folder, *, interrupt=False, always_on=False, interval=2):
    # Use the real train_step and accumulation body without device initialization.
    trainer = _cpu_stub(AnticipatoryTrainer)
    trainer.engine = engine = _cpu_stub(AnticipatoryTrainingEngine)
    trainer.gradient_accumulation_steps = 2
    trainer.num_pp_microbatches = 1
    trainer.config = engine.config = SimpleNamespace(
        comm=SimpleNamespace(train_timeout_seconds=30),
        validator=None,
        training=SimpleNamespace(
            steps=9,
            num_tokens_per_microbatch_per_dp_rank=4,
            preprocess_microbatch_groups_lazily=False,
        ),
        checkpointer=CheckpointManager.Config(
            interval=interval, keep_latest_k=0, last_save_model_only=False
        ),
        debug=SimpleNamespace(spmd_typechecking=False),
        parallelism=None,
    )
    engine.device = torch.device("cpu")
    engine.parallelism_context = SimpleNamespace(
        non_data_parallel_size=1,
        cp=1,
        tp=1,
        dp_enabled=False,
        dp_cp_enabled=False,
        pp_enabled=False,
        dp_replicate_enabled=False,
        activate_spmd=lambda **kwargs: nullcontext(),
        get_optional_mesh=lambda _: None,
    )
    engine.num_completed_steps = engine.ntokens_seen = 0
    engine.max_num_documents = engine.sdc_replayer = None
    engine.garbage_collector = SimpleNamespace(run=lambda _: None)
    engine.preprocess_inputs_kwargs = {}
    engine.flops_estimator = lambda _: 3
    engine._accelerator_graph_per_microbatch_group_enabled = False
    engine._run_forward_backward = partial(
        engine._forward_backward_body, defer_fsdp_gradient_reduction=False
    )
    torch.manual_seed(42)
    model = _Model()
    engine.model_parts = [model]
    opt = OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=".*", lr=0.01, fused=False, foreach=True)]
    ).build(model_parts=[model])
    lr = LRSchedulersContainer.Config(warmup_steps=1).build(
        optimizers=opt, training_steps=9
    )

    def update(loss, *, current_step):
        opt.step()
        lr.step()
        return torch.zeros(())

    engine.optim = SimpleNamespace(
        zero_grad=opt.zero_grad, step=update, lr_schedulers=lr
    )

    def loss(pred, labels, **kwargs):
        # The sixth observation is elevated. Step seven crosses the higher
        # threshold on a non-logging step, invalidating checkpoint six.
        level = [1, 1.01, 1, 1, 1, 1.005, 2, 1, 1][engine.num_completed_steps]
        return (pred.sum() - pred.sum().detach() + level) / 2, {}

    engine.loss_fn = loss
    loader = _cpu_stub(GrainDataLoader)
    loader._dp_world_size, loader._rank_id, loader._balancer = 1, "dp_rank_0", None
    loader._iterator = iter(
        experimental.ThreadPrefetchIterDataset(
            grain.MapDataset.range(40).to_iter_dataset().map(_batch),
            prefetch_buffer_size=2,
        )
    )
    engine.checkpointer = trainer.config.checkpointer.build(
        model_parts=[model],
        optimizers=opt,
        lr_schedulers=lr,
        ema=None,
        extra_states={TRAIN_STATE: engine, DATALOADER: loader},
        sd_adapter=None,
        base_folder=str(folder),
    )
    try:
        engine.setup_routing(
            AnticipatoryRoutingConfig(
                delay_steps=2,
                active_steps=4,
                always_on=always_on,
                detector=LossSpikeDetector.Config(warmup_steps=3),
            )
        )
        engine.load_checkpoint()
        steps = [engine.num_completed_steps]
        engine.profiler = SimpleNamespace(
            step=lambda: steps.append(engine.num_completed_steps)
        )
        trainer.dataloader = loader
        monitor = Mock(device_name="cpu")
        monitor.get_peak_stats.return_value = DeviceMemStats(0, 0.0, 0, 0.0, 0, 0)
        metrics = trainer.metrics_processor = MetricsProcessor.Config(log_freq=2).build(
            parallelism_context=engine.parallelism_context,
            device_memory_monitor=monitor,
        )
        windows = []
        log = metrics.log_async

        def record(step, *args, **kwargs):
            windows.append(
                (
                    step,
                    metrics.num_commits_since_last_log,
                    metrics.ntokens_since_last_log,
                    kwargs["num_flops"],
                )
            )
            log(step, *args, **kwargs)

        metrics.log_async = record
        if interrupt:
            # Stop after six ordinary commits and one on the new trajectory.
            trainer.should_continue_training = lambda: len(steps) <= 7
        with patch("torchtitan.trainer.dist_utils.set_pg_timeouts"), patch.object(
            engine, "save_checkpoint", wraps=engine.save_checkpoint
        ) as save:
            trainer._train_loop()
        assert save.call_count == len(steps) - 1
        return (
            steps,
            model.seen,
            model.router.gate.weight.detach(),
            lr.get_metrics(),
            windows,
        )
    finally:
        engine.checkpointer.close()
        loader.close()


def test_restart_between_rollback_and_first_new_checkpoint(tmp_path):
    steps, _, expected, expected_lr, windows = _train(tmp_path / "reference")
    assert steps == [0, 1, 2, 3, 4, 5, 6, 5, 6, 7, 8, 9]
    # The second step 6 includes the rejected step 7, two commits, and
    # eight capture forwards. Each training microbatch costs three FLOPs.
    assert windows[-2:] == [(6, 2, 24, 3 * 6 + 8), (8, 2, 16, 12)]
    recovered = tmp_path / "reference/checkpoint/ar-1"
    assert not (recovered / "step-6").exists()
    assert (recovered / "step-8/.metadata").exists()
    steps, *_ = _train(tmp_path, interrupt=True)
    assert steps[-1] == 5
    assert (tmp_path / "checkpoint/step-6/.metadata").exists()
    steps, seen, weight, lr, _ = _train(tmp_path)
    assert steps == [4, 5, 6, 7, 8, 9]
    trained = [(sample, ids) for train, sample, ids in seen if train]
    captured = [(sample, ids) for train, sample, ids in seen if not train]
    assert [sample for sample, _ in trained] == list(range(9, 19))
    assert captured == trained[:8]
    assert torch.equal(weight, expected) and lr == expected_lr
    assert _train(tmp_path)[0] == [9]


def test_always_on_saves_final_step_without_overreading(tmp_path):
    steps, seen, _, _, windows = _train(tmp_path, always_on=True)
    assert windows[0] == (1, 1, 8, 6 + 6)  # Three steps captured, one consumed.
    assert steps[-1] == 9
    assert [sample for train, sample, _ in seen if not train] == list(range(1, 19))
    assert _train(tmp_path, always_on=True)[0] == [9]


def test_spike_without_a_checkpoint_before_onset_commits_normally(tmp_path):
    # Step 6 is already elevated, so its checkpoint cannot be a rollback target.
    steps, seen, *_ = _train(tmp_path, interval=6)
    assert steps == list(range(10))
    assert all(training for training, _, _ in seen)
    assert not (tmp_path / "checkpoint/ar-recovery.json").exists()
