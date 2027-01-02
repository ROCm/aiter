# Custom Communication Group User Guide

## Overview

Custom communication groups allow users to define arbitrary GPU groupings for collective operations (e.g., allreduce, allgather, reduce_scatter), instead of relying on the default TP/DP/PP/EP layout. This is useful when different stages of a model require different parallelism configurations — for example, attention computed with TP4 (two independent groups) while MLP communication uses TP8.

The system supports **single group** and **multi-group** modes. Multiple groups can be initialized upfront and selected by name at runtime, avoiding expensive destroy/reinit during inference.

## API Reference

### Key Imports

```python
from aiter.dist.parallel_state import (
    CustomGroupConfig,
    ensure_model_parallel_initialized,
    get_custom_group,
    init_distributed_environment,
    set_custom_all_reduce,
)
from aiter.dist.communication_op import custom_all_reduce, custom_all_gather, custom_reduce_scatter
```

### `CustomGroupConfig` Class

A builder for constructing the config dict passed to `ensure_model_parallel_initialized`.

| Method | Description |
|--------|-------------|
| `__init__()` | Create an empty config |
| `add_group(name, ranks)` | Add a named group with a rank list (1D or 2D) |
| `data() -> dict` | Return the config dict for passing to init functions |

### `get_custom_group(name=None)`

Retrieve initialized `GroupCoordinator` instances.

| Scenario | Behavior |
|----------|----------|
| Single group, `name=None` | Returns the `GroupCoordinator` instance directly |
| Multiple groups, `name=None` | Returns a `dict` of all `GroupCoordinator` instances |
| Any, `name="xxx"` | Returns the `GroupCoordinator` for that specific group |

### `custom_all_reduce(input_, ..., group=None)`

Perform allreduce on a custom group. When only one group exists, `group` can be omitted. When multiple groups exist, pass the group name.

### `custom_all_gather(input_, ..., group=None)`

Perform allgather on a custom group. When only one group exists, `group` can be omitted. When multiple groups exist, pass the group name.

### `custom_reduce_scatter(input_, ..., group=None)`

Perform reduce-scatter on a custom group. When only one group exists, `group` can be omitted. When multiple groups exist, pass the group name.

## Config Dict Format

Whether built via `CustomGroupConfig` or written manually, the config dict has the following structure:

```python
{
    "group_name": <List[int] or List[List[int]]>,
    ...
}
```

Each value can be:
- **1D `List[int]`**: all ranks form a single communication group, e.g. `[0,1,2,3,4,5,6,7]` → one TP8 group
- **2D `List[List[int]]`**: multiple independent subgroups, e.g. `[[0,1,2,3],[4,5,6,7]]` → two independent TP4 groups that operate without interfering with each other

## Usage Examples

### Example 1: Single Custom Group (TP8)

```python
config = {"tp_group": [0, 1, 2, 3, 4, 5, 6, 7]}

ensure_model_parallel_initialized(
    tensor_model_parallel_size=1,
    pipeline_model_parallel_size=1,
    custom_group_config=config,
)

# use
out = custom_all_reduce(x)  # group name can be omitted for single group
```

### Example 2: Two Independent TP4 Groups

```python
config = {"tp_group": [[0, 1, 2, 3], [4, 5, 6, 7]]}

ensure_model_parallel_initialized(
    tensor_model_parallel_size=1,
    pipeline_model_parallel_size=1,
    custom_group_config=config,
)

# Devices 0-3 allreduce among themselves, devices 4-7 allreduce among themselves
out = custom_all_reduce(x)
```

### Example 3: Multi-Group (TP4x2 + DP2x4)

Using `CustomGroupConfig` builder:

```python
config = CustomGroupConfig()
config.add_group("tp_group", [[0, 1, 2, 3], [4, 5, 6, 7]])
config.add_group("dp_group", [[0, 4], [1, 5], [2, 6], [3, 7]])

ensure_model_parallel_initialized(
    tensor_model_parallel_size=1,
    pipeline_model_parallel_size=1,
    custom_group_config=config.data(),
)

# Phase 1: TP allreduce within subgroups of 4
out_tp = custom_all_reduce(x, group="tp_group")

# Phase 2: DP allreduce within subgroups of 2
out_dp = custom_all_reduce(out_tp, group="dp_group")
```

Or equivalently, using a raw dict:

```python
config = {
    "tp_group": [[0, 1, 2, 3], [4, 5, 6, 7]],
    "dp_group": [[0, 4], [1, 5], [2, 6], [3, 7]],
}

ensure_model_parallel_initialized(
    tensor_model_parallel_size=1,
    pipeline_model_parallel_size=1,
    custom_group_config=config,
)
```

### Example 4: Using `get_custom_group` Directly

```python
# Single group — returns GroupCoordinator directly
group = get_custom_group()
dist.all_reduce(tensor, group=group.device_group)

# Multiple groups — get by name
tp_group = get_custom_group("tp_group")
dp_group = get_custom_group("dp_group")

# Or get the full dict
all_groups = get_custom_group()  # returns {"tp_group": ..., "dp_group": ...}
```

### Example 5: CUDA Graph Capture with Custom Groups

```python
tp_group = get_custom_group("tp_group")

graph = torch.cuda.CUDAGraph()
with tp_group.graph_capture() as gc:
    with torch.cuda.graph(graph, stream=gc.stream):
        out = custom_all_reduce(x, group="tp_group")
```

## Important Notes

### Fused All-Reduce One-Stage Limit

Set `AITER_AR_1STAGE_MAX_BYTES` before importing
`aiter.dist.device_communicators.communicator_cuda` to set the one-stage
threshold for fused all-reduce + RMSNorm, including the per-token and per-group
FP8 quantized paths. The threshold is an integer byte count: `512` means
512 bytes, and `524288` means 512 KiB. The one-stage size check includes the
threshold (`input.numel() * input.element_size() <= limit`).

When neither name is set, or the selected value is negative, the limit is
`128 * 7168 * 2 // world_size` bytes for all-reduce + RMSNorm and `128 * 1024`
bytes for its FP8 quantized paths. Zero excludes nonempty inputs from one-stage
selection. `AITER_AR_1STAGE=1` or `0` still overrides this size check; other
dispatch eligibility checks still apply.

The dedicated kernels in `fused_allreduce_rmsnorm_mxfp4_quant` use their own
shape and size gates, not this limit. Its fallback through
`fused_allreduce_rmsnorm` does use this limit.

`AITER_AR_1STAGE_MAX_KB` is deprecated. Despite its name, it has always been
interpreted in bytes. It keeps that behavior and emits a `FutureWarning` when
used. To preserve an existing limit, replace the old name with
`AITER_AR_1STAGE_MAX_BYTES` and keep the same value. The new name takes precedence
when both are set, including when its value is negative. Older AITER versions
that do not support the new name still need the old name.

### FlyDSL Reduce-Scatter and All-Gather

Set `AITER_FLY_RS_AG` to `FP`, `INT8`, `INT6` or `INT4` to send
reduce-scatters and all-gathers through the FlyDSL Lamport kernels
(`FlyQuickRsAg`). It is off when unset, and it does not depend on
`AITER_QUICK_REDUCE_QUANTIZATION`.

- `FP` is exact: bf16 on the wire, an fp32 sum in rank order, rounded once.
  Its all-gather moves every bit unchanged, NaN payloads included (the RAW
  kernel). `INT8`, `INT6` and `INT4` quantize bf16 data in groups of 16.
- A gather of any dtype other than bf16 moves its bytes unchanged, whatever
  the level.
- Only gfx950 over xGMI, at 2, 4 or 8 ranks.
- `reduce_scatter_tensor` and `all_gather` take this path whatever their
  `use_custom` argument says, `use_custom=False` included, when:
  - every dim before the split dim is 1, so the split cuts the flat buffer
    into contiguous blocks (dim 0, or dim 1 of `[1, T, H]`);
  - each rank's block is a multiple of 16 bytes;
  - the payload is inside the window.

  The variable is the opt-in, as `AITER_QUICK_REDUCE_QUANTIZATION` is for
  `all_reduce`. `all_gather` defaults to `use_custom=False`, so gating on
  `use_custom` would leave the variable without effect on plain
  `group.all_gather(x)` calls. At `INT8`, `INT6` or `INT4` every bf16 call in
  a window is quantized. A tensor that must stay exact, such as logits, has
  to be gathered without the group's dispatch, e.g. with
  `torch.distributed.all_gather_into_tensor(out, x, group=group.device_group)`.
- Strides and addresses do not gate a call, since they can differ between
  ranks. A strided or misaligned tensor is copied first.
- A bf16 reduce-scatter is required: other dtypes fall back.
- The payload is the full tensor: the reduce-scatter's input, or the
  all-gather's output.
- The windows come from measurements, per world size, op and level
  (`RS_AG_POLICIES` in `aiter/ops/flydsl/rs_ag_policy.py`).
- `AITER_FLY_RS_{MIN,MAX}_BYTES` and `AITER_FLY_AG_{MIN,MAX}_BYTES` override
  the windows, in bytes. A maximum of `none` or `inf` means no limit, and a
  maximum of 0 turns the op off.
- Every rank must set the same values. If ranks disagree, no rank builds.
- The IPC inbox is sized for the widest wire format the communicator sends.
  Its row-block `all_gather` therefore takes only its own level (and RAW
  when RAW has a window).

A caller that owns its row layout (e.g. SGLang sequence-parallel prefill)
builds the same communicator without the environment:
`FlyDSLQuickRsAg(group, device, level="INT4", max_bytes=...)`
(`aiter.dist.device_communicators.flydsl_backends`).

- `level` is `FP`, `INT8`, `INT6` or `INT4`, and `max_bytes` (below 4 GiB) is
  the largest tensor of any call. No environment variable and no window apply.
  The inbox is sized for every level.
- `reduce_scatter(full, out=None, *, halo_rows=0)`, `all_gather(shard, out=None,
  *, level=None)` (plain, stacked `(n, S, H)`, or `level="RAW"` for any dtype)
  and `all_gather_parts(*parts)` raise on a call they cannot serve.
- The constructor compiles every kernel a call can take, so any call may be the
  first one in a graph capture. If any rank cannot build, or the ranks disagree
  on the level or `max_bytes`, every rank raises.

### Mutual Exclusion with Standard Interfaces

Custom groups and standard parallel group interfaces are **mutually exclusive**:

| `custom_group_config` | Standard ops (`tensor_model_parallel_all_reduce`, etc.) | Custom ops (`custom_all_reduce`) |
|---|---|---|
| `None` (not set) | Available | **AssertionError** |
| Set (has groups) | **AssertionError** | Available |

- When `custom_group_config` is **not set**, use `tensor_model_parallel_all_reduce()`, `data_parallel_all_reduce()`, and other standard interfaces. Calling `custom_all_reduce()` will raise an error.
- When `custom_group_config` **is set**, only `custom_all_reduce()` is available. Calling any standard interface (e.g., `tensor_model_parallel_all_reduce()`) will raise an error.

### Automatic Buffer Management

When `custom_group_config` is provided, the standard TP/PP/DP/EP groups **automatically skip** `CudaCommunicator` creation. This means:

- **No redundant memory allocation**: only the custom groups allocate communication buffers (~3 GB per group). Standard groups exist only as lightweight `GroupCoordinator` wrappers without GPU buffers.
- **`tp_size` / `dp_size` do not affect GPU memory**: you can pass any valid values (e.g., `tp_size=1` or `tp_size=8`) — the standard groups will never allocate expensive buffers when custom groups are present.
- **Recommended**: set `tensor_model_parallel_size=1` and `pipeline_model_parallel_size=1` when all communication is handled by custom groups. This is the simplest and most explicit configuration.

### Validation Rules

The following checks are enforced during initialization:

1. **Rank coverage**: Every rank `0..world_size-1` must appear exactly once across all subgroups. No duplicates, no missing ranks.
2. **Uniform subgroup size** (for 2D lists): All subgroups must have the same size.
3. **No duplicate group names**: Each group name must be unique within the config. `CustomGroupConfig.add_group()` enforces this automatically.

### Initialization and Lifecycle

```python
# 1. Initialize distributed environment
set_custom_all_reduce(True)
init_distributed_environment(world_size=8, rank=rank_id, ...)

# 2. Initialize model parallel with custom groups
# tp_size and pp_size can be set to 1 when all communication uses custom groups
ensure_model_parallel_initialized(
    tensor_model_parallel_size=1,
    pipeline_model_parallel_size=1,
    custom_group_config=config,
)

# 3. Use custom_all_reduce() during training/inference
out = custom_all_reduce(x, group="tp_group")

# 4. Cleanup
destroy_model_parallel()
destroy_distributed_environment()
```

- All groups are created during `ensure_model_parallel_initialized` and persist until `destroy_model_parallel`.
- No need to destroy/reinitialize between phases — switch groups by passing different `group=` names.
