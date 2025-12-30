import itertools
import triton
import triton.language as tl


# _ARGMAX_BLOCK = 1024
# _ARGMAX_CONFIGS = [
#     triton.Config({"BLOCK": _ARGMAX_BLOCK}, num_warps=4, num_stages=2),
#     triton.Config({"BLOCK": _ARGMAX_BLOCK}, num_warps=4, num_stages=3),
#     triton.Config({"BLOCK": _ARGMAX_BLOCK}, num_warps=4, num_stages=4),
#     triton.Config({"BLOCK": _ARGMAX_BLOCK}, num_warps=8, num_stages=2),
#     triton.Config({"BLOCK": _ARGMAX_BLOCK}, num_warps=8, num_stages=3),
#     triton.Config({"BLOCK": _ARGMAX_BLOCK}, num_warps=8, num_stages=4),
# ]
_ARGMAX_BLOCK = 1024
_ARGMAX_CONFIGS = [
    triton.Config({"BLOCK": block}, num_warps=warps, num_stages=stages)
    for block, warps, stages in itertools.product(
        (_ARGMAX_BLOCK,),
        (4, 8, 16),
        (2, 3, 4, 5),
    )
]


# Autotune disabled; using fixed configs in setup_kernels.py
# @triton.autotune(configs=_ARGMAX_CONFIGS, key=["n_elements"])
@triton.jit
def argmax_stage1_kernel(x_ptr, out_val_ptr, out_idx_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))
    max_val, max_pos = tl.max(x, axis=0, return_indices=True)
    max_idx = (max_pos + pid * BLOCK).to(tl.int64)
    tl.store(out_val_ptr + pid, max_val)
    tl.store(out_idx_ptr + pid, max_idx)


# Autotune disabled; using fixed configs in setup_kernels.py
# @triton.autotune(configs=_ARGMAX_CONFIGS, key=["n_elements"])
@triton.jit
def argmax_stageN_kernel(val_ptr, idx_ptr, out_val_ptr, out_idx_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(val_ptr + offs, mask=mask, other=-float("inf"))
    max_val, max_pos = tl.max(vals, axis=0, return_indices=True)
    max_idx = tl.load(idx_ptr + pid * BLOCK + max_pos)
    tl.store(out_val_ptr + pid, max_val)
    tl.store(out_idx_ptr + pid, max_idx)
