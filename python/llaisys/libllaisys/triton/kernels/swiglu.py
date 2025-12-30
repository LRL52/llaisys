import itertools
import triton
import triton.language as tl


# Autotune disabled; using fixed configs in setup_kernels.py
# @triton.autotune(
#     configs=[
#         triton.Config({"BLOCK": 256}, num_warps=4, num_stages=2),
#         triton.Config({"BLOCK": 256}, num_warps=8, num_stages=2),
#         triton.Config({"BLOCK": 512}, num_warps=4, num_stages=2),
#         triton.Config({"BLOCK": 512}, num_warps=8, num_stages=3),
#         triton.Config({"BLOCK": 1024}, num_warps=4, num_stages=3),
#         triton.Config({"BLOCK": 1024}, num_warps=8, num_stages=3),
#     ],
#     key=["n_elements"],
# )
_SWIGLU_CONFIGS = [
    triton.Config({"BLOCK": block}, num_warps=warps, num_stages=stages)
    for block, warps, stages in itertools.product(
        (16, 32, 64, 128, 256, 512, 1024, 2048, 4096),
        (4, 8, 16),
        (2, 3, 4, 5),
    )
]
# Autotune disabled; using fixed configs in setup_kernels.py
# @triton.autotune(configs=_SWIGLU_CONFIGS, key=["n_elements"])
@triton.jit
def swiglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements

    gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # swiglu: up * gate * sigmoid(gate)
    sigmoid = tl.sigmoid(gate)
    out = up * gate * sigmoid

    tl.store(out_ptr + offs, out, mask=mask)
