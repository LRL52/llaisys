import itertools
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

# Cody-Waite 常量：2π 的双精度分解
# 2π = TWO_PI_HI + TWO_PI_LO
# TWO_PI_HI: tl.constexpr = 6.2831854820251465      # 高位（FP32 精确表示）
# TWO_PI_LO: tl.constexpr = -1.7484555314695835e-7  # 低位补偿

# Autotune disabled; using fixed configs in setup_kernels.py
# @triton.autotune(
#     configs=[
#         triton.Config({"BLOCK_SIZE": 64}, num_warps=4, num_stages=2),
#         triton.Config({"BLOCK_SIZE": 128}, num_warps=4, num_stages=2),
#         triton.Config({"BLOCK_SIZE": 128}, num_warps=8, num_stages=2),
#         triton.Config({"BLOCK_SIZE": 256}, num_warps=8, num_stages=2),
#         triton.Config({"BLOCK_SIZE": 512}, num_warps=8, num_stages=3),
#     ],
#     key=["N_COLS", "log2_theta"],
# )
_ROPE_CONFIGS = [
    triton.Config({"BLOCK_SIZE": block}, num_warps=warps, num_stages=stages)
    for block, warps, stages in itertools.product(
        (64, 128, 256, 512, 1024),
        (4, 8, 16),
        (2, 3, 4, 5),
    )
]
# Autotune disabled; using fixed configs in setup_kernels.py
# @triton.autotune(configs=_ROPE_CONFIGS, key=["N_COLS", "log2_theta"])
@triton.jit
def rope_kernel(
    x_ptr,
    out_ptr,
    pos_ptr,
    stride_xs,
    stride_xh,
    stride_xd,
    stride_os,
    stride_oh,
    stride_od,
    stride_pos,
    log2_theta,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    half = N_COLS // 2
    offs = pid_b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < half

    pos = tl.load(pos_ptr + pid_s * stride_pos).to(tl.float32)
    offs_f = offs.to(tl.float32)
    n_cols_f = tl.full((), N_COLS, tl.float32) # head_dim

    # inv_freq = theta^(-2*i/d) = 2^(-2*i/d * log2(theta))
    freq_exp = (-2.0 * offs_f) / n_cols_f
    log2_theta_f = tl.full((), log2_theta, tl.float32)
    inv_freq = tl.exp2(freq_exp * log2_theta_f)

    angle = pos * inv_freq

    # ============ Cody-Waite 范围归约 ============
    # 将 angle 归约到 [-π, π]
    # 比单步归约精度高很多
    # 计算需要减去多少个 2π
    INV_TWO_PI = 0.15915494309189535    # 1 / (2π)
    n = tl.floor(angle * INV_TWO_PI + 0.5)  # round to nearest
    
    # 两步归约：先减高位，再减低位
    TWO_PI_HI = 6.2831854820251465      # 高位（FP32 精确表示）
    TWO_PI_LO = -1.7484555314695835e-7  # 低位补偿  
    angle = angle - n * TWO_PI_HI  # 第一步：减去高位部分
    angle = angle - n * TWO_PI_LO  # 第二步：减去低位补偿
    
    # 现在 angle 在 [-π, π] 范围内，sin/cos 精度更高
    sin_val = tl.sin(angle)
    cos_val = tl.cos(angle)

    base_x = pid_s * stride_xs + pid_h * stride_xh
    a_ptrs = x_ptr + base_x + offs * stride_xd
    b_ptrs = x_ptr + base_x + (offs + half) * stride_xd

    a = tl.load(a_ptrs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptrs, mask=mask, other=0.0).to(tl.float32)

    # ============ RoPE 旋转 ============
    # [cos -sin] [a]   [a*cos - b*sin]
    # [sin  cos] [b] = [a*sin + b*cos]
    out_a = a * cos_val - b * sin_val
    out_b = a * sin_val + b * cos_val

    base_o = pid_s * stride_os + pid_h * stride_oh
    out_a_ptrs = out_ptr + base_o + offs * stride_od
    out_b_ptrs = out_ptr + base_o + (offs + half) * stride_od

    tl.store(out_a_ptrs, out_a, mask=mask)
    tl.store(out_b_ptrs, out_b, mask=mask)
