# Anticipatory routing for DeepSeek-V3

This experiment implements [TorchTitan issue #4349](https://github.com/pytorch/torchtitan/issues/4349).
It replays earlier expert choices while training the gate and experts with current weights.

## Run

From the repository root with TorchTitan's training dependencies and a supported GPU:

```bash
torchrun --standalone --nproc-per-node=1 -m torchtitan.train \
  --module torchtitan_recipes.anticipatory_routing \
  --config anticipatory_deepseek_v3_debugmodel \
  --output-dir ./outputs/ar-debug
```

Choose a function in `torchtitan_recipes/anticipatory_routing.py` and give each run its own output directory.

| Recipe | Behavior |
| --- | --- |
| `anticipatory_deepseek_v3_debugmodel` | Run AR throughout training with a two-update delay. Set `delay_steps=0` for a same-weight control. |
| `anticipatory_deepseek_v3_debugmodel_spike` | Enable detection after two observations. A spike is not guaranteed on the test data. |
| `anticipatory_deepseek_v3_16b` | Use the 16B recipe's eight-way expert parallelism, tokenizer and C4 dataset. Checkpoint every 100 steps. |

## How it works

During ordinary training the detector samples global token-normalized loss every
`check_every` steps before the optimizer update. Each check requires a host sync.
After warmup it compares the residual against a Holt forecast and tracks the
first elevated observation in a run. On a spike the engine discards the update
and loads the latest complete training checkpoint strictly before that onset.
Without such a checkpoint training continues with a warning.

AR inherits `Trainer.train_step()`. After a rollback, `optim_step()` returns
`None` and the next attempt reads the restored Grain cursor. Only a
`StepCommit` advances the profiler and triggers save and validation checks.
For example, a spike at step 7 can invalidate step 6 and restore step 4.

```text
Committed step     4   5   6   | reject 7, restore 4 |   5   6   7   8
Local commits      4   5   6   |          6          |   7   8   9  10
```

The global step determines when to log. The time per update includes rejected
attempts and divides by local commits in the window. Capture FLOPs count when
the forward runs, estimated as one third of decoder training FLOPs excluding
a chunked LM head. Tokens count only when a microbatch enters training.

During AR each microbatch gets an extra full eval forward without gradients.
The queue holds up to `delay_steps + 1` groups of CPU batches and compressed
expert IDs. Set `offload_indices_to_cpu=True` to store the IDs on the host too.
Only expert IDs are replayed. The live forward computes the gate scores and
gradients, including during activation recomputation.

Delay counts optimizer updates. With checkpoint 4, delay 2 and four active
steps, updates 5–8 use routes from weights 4, 4, 4 and 5. All microbatches in
one update have the same delay. Lookahead stops at the window boundary.
Choose `active_steps` long enough to cover the distance from checkpoint to spike.

## Restart

Use the same output directory and default load step. Rank zero atomically
records the rollback in `checkpoint/ar-recovery.json` before loading. New
checkpoints go to `checkpoint/ar-1`, then `ar-2` on the next rollback, and so
on. Previous directories remain intact and retention applies per directory.
Keep them together until recovery is complete.

The Grain cursor runs ahead while the queue is populated. Interval saves resume
at the end of the window and the final step saves full state even in always-on
mode. If interrupted before the first new save, recovery restarts from the
recorded target and rebuilds the queue. The detector warms up again on restart.

The experiment requires Grain, writable DCP on a shared POSIX filesystem,
the standard DeepSeek-V3 router and disabled accelerator graphs. Pipeline
parallelism, SDC replay and histogram-based quantile routing are unsupported.

Run the CPU regressions with the PyTorch nightly used by TorchTitan:

```bash
python -m pytest -q torchtitan/experiments/anticipatory_routing/tests
```
