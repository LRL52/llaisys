import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

# Cody-Waite 常量：2π 的双精度分解
# 2π = TWO_PI_HI + TWO_PI_LO
# TWO_PI_HI: tl.constexpr = 6.2831854820251465      # 高位（FP32 精确表示）
# TWO_PI_LO: tl.constexpr = -1.7484555314695835e-7  # 低位补偿

# @triton.autotune(
#     configs=[
#         triton.Config({"BLOCK_SIZE": 64}, num_warps=4, num_stages=2),
#         triton.Config({"BLOCK_SIZE": 128}, num_warps=4, num_stages=2),
#         triton.Config({"BLOCK_SIZE": 128}, num_warps=8, num_stages=2),
#         triton.Config({"BLOCK_SIZE": 256}, num_warps=8, num_stages=2),
#         triton.Config({"BLOCK_SIZE": 512}, num_warps=8, num_stages=3),
#     ],
#     key=["N_COLS"],
# )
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
    theta,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    half = N_COLS // 2
    offs = pid_b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < half

    pos = tl.load(pos_ptr + pid_s * stride_pos).to(tl.float64)
    offs_f = offs.to(tl.float64)
    n_cols_f = tl.full((), N_COLS, tl.float64)  # head_dim

    # freqs = pos / theta^(2*i/d)
    freq_exp = (2.0 * offs_f) / n_cols_f
    theta_f = tl.full((), theta, tl.float64)
    denom = libdevice.pow(theta_f, freq_exp)

    angle = pos / denom

    # ============ Cody-Waite 范围归约 ============
    # 将 angle 归约到 [-π, π]
    # 比单步归约精度高很多
    # 计算需要减去多少个 2π
    angle64 = angle
    reduce_threshold = tl.full((), 8192.0, tl.float64)
    do_reduce = tl.abs(angle64) > reduce_threshold
    INV_TWO_PI = tl.full((), 0.15915494309189535, tl.float64)    # 1 / (2π)
    n = tl.floor(angle64 * INV_TWO_PI + 0.5)  # round to nearest
    
    # 两步归约：先减高位，再减低位
    TWO_PI_HI = tl.full((), 6.2831854820251465, tl.float64)      # 高位（FP32 精确表示）
    TWO_PI_LO = tl.full((), -1.7484555314695835e-7, tl.float64)  # 低位补偿  
    angle_red = tl.math.fma(-n, TWO_PI_HI, angle64)  # 第一步：减去高位部分
    angle_red = tl.math.fma(-n, TWO_PI_LO, angle_red)  # 第二步：减去低位补偿
    angle64 = tl.where(do_reduce, angle_red, angle64)
    angle = angle64.to(tl.float32)
    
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
    out_a = tl.math.fma(a, cos_val, -b * sin_val)
    out_b = tl.math.fma(a, sin_val, b * cos_val)

    base_o = pid_s * stride_os + pid_h * stride_oh
    out_a_ptrs = out_ptr + base_o + offs * stride_od
    out_b_ptrs = out_ptr + base_o + (offs + half) * stride_od

    tl.store(out_a_ptrs, out_a, mask=mask)
    tl.store(out_b_ptrs, out_b, mask=mask)
