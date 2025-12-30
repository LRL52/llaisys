import itertools
import triton
import triton.language as tl


# Autotune disabled; using fixed configs in setup_kernels.py
# @triton.autotune(
#     configs=[
#         triton.Config({"BLOCK_SIZE": 128}, num_warps=4, num_stages=2),
#         triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=2),
#         triton.Config({"BLOCK_SIZE": 256}, num_warps=8, num_stages=2),
#         triton.Config({"BLOCK_SIZE": 512}, num_warps=8, num_stages=2),
#         triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=3),
#     ],
#     key=["N_COLS"],
# )
_RMS_CONFIGS = [
    triton.Config({"BLOCK_SIZE": block}, num_warps=warps, num_stages=stages)
    for block, warps, stages in itertools.product(
        (64, 128, 256, 512, 1024, 2048, 4096),
        (4, 8, 16),
        (2, 3, 4, 5),
    )
]
# Autotune disabled; using fixed configs in setup_kernels.py
# @triton.autotune(configs=_RMS_CONFIGS, key=["N_COLS"])
@triton.jit
def rms_norm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_xm,
    stride_xn,
    stride_w,
    stride_om,
    stride_on,
    eps,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)

    sum_sq = tl.zeros((), dtype=tl.float32)
    for offs in tl.static_range(0, N_COLS, BLOCK_SIZE):
        col = offs + cols
        mask = col < N_COLS
        x = tl.load(x_ptr + pid * stride_xm + col * stride_xn, mask=mask, other=0.0)
        x_f32 = x.to(tl.float32)
        sum_sq += tl.sum(x_f32 * x_f32, axis=0)

    inv_n = tl.full((), 1.0, tl.float32) / N_COLS
    mean = sum_sq * inv_n
    rstd = tl.rsqrt(mean + eps)

    for offs in tl.static_range(0, N_COLS, BLOCK_SIZE):
        col = offs + cols
        mask = col < N_COLS
        x = tl.load(x_ptr + pid * stride_xm + col * stride_xn, mask=mask, other=0.0)
        w = tl.load(w_ptr + col * stride_w, mask=mask, other=0.0)
        y = x.to(tl.float32) * rstd * w
        out_ptrs = out_ptr + pid * stride_om + col * stride_on
        tl.store(out_ptrs, y, mask=mask)
