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
@triton.jit
def add_kernel(a_ptr, b_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, a + b, mask=mask)
