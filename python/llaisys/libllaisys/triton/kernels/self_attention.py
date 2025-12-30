import itertools

import triton
import triton.language as tl


def _attn_configs():
    return [
        triton.Config({"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128}, num_warps=8, num_stages=4),
    ]

def _attn_configs():
    return [
        triton.Config(
            {"BLOCK_SIZE_M": block_size_m, "BLOCK_SIZE_N": block_size_n},
            num_stages=num_stages,
            num_warps=num_warps,
        )
        for block_size_m, block_size_n, num_stages, num_warps in itertools.product(
            # (16, 32, 64, 128, 256), (16, 32, 64, 128), (2, 3, 4, 5), (4, 8, 16)
            (16, 32, 64), (16, 32, 64), (2, 3, 4, 5), (4, 8, 16)
        )
    ]

# Autotune disabled; using fixed configs in setup_kernels.py
# @triton.autotune(
#     configs=_attn_configs(),
#     # key=["QK_DIM", "V_DIM", "seq_len_q", "seq_len_k_v"],
#     key=["QK_DIM", "V_DIM", "seq_len_q"],
# )
@triton.jit
def self_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    q_stride_m,
    q_stride_h,
    q_stride_k,
    k_stride_n,
    k_stride_h,
    k_stride_k,
    v_stride_n,
    v_stride_h,
    v_stride_k,
    o_stride_m,
    o_stride_h,
    o_stride_k,
    seq_len_q,
    seq_len_k_v,
    group_size,
    scale,
    QK_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_k = tl.arange(0, QK_DIM)
    mask_m = offs_m < seq_len_q

    mask_k = offs_k < QK_DIM
    q_ptrs = (
        q_ptr
        + offs_m[:, None] * q_stride_m
        + pid_h * q_stride_h
        + offs_k[None, :] * q_stride_k
    )
    q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)

    kv_head = pid_h // group_size
    scale_f = tl.full((), scale, tl.float32)
    # log2_e = tl.full((), 1.4426950408889634, tl.float32)
    LOG2_E = 1.4426950408889634
    causal_offset = seq_len_k_v - seq_len_q

    m_i = tl.where(mask_m, -float("inf"), 0.0).to(tl.float32)
    l_i = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_SIZE_M, V_DIM), dtype=tl.float32)

    start_n = 0
    while start_n < seq_len_k_v:
        offs_n = start_n + tl.arange(0, BLOCK_SIZE_N)
        mask_n = offs_n < seq_len_k_v

        k_ptrs = (
            k_ptr
            + offs_n[:, None] * k_stride_n
            + kv_head * k_stride_h
            + offs_k[None, :] * k_stride_k
        )
        v_ptrs = (
            v_ptr
            + offs_n[:, None] * v_stride_n
            + kv_head * v_stride_h
            + tl.arange(0, V_DIM)[None, :] * v_stride_k
        )

        k = tl.load(k_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        # 因 tl.dot 限制，dim 维必须 >= 16
        # 为了通过测例 QK_DIM < 16 的情况，改用 tl.sum 代替，正常情况下会出现
        if QK_DIM >= 16:
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) # 精度不够可以加上 input_precision="ieee"
        else:
            q_f32 = q.to(tl.float32)
            k_f32 = k.to(tl.float32)
            qk = tl.sum(q_f32[:, None, :] * k_f32[None, :, :], axis=2)
        qk = qk * scale_f

        causal_limit = offs_m + causal_offset
        mask_causal = offs_n[None, :] <= causal_limit[:, None]
        valid = mask_m[:, None] & mask_n[None, :] & mask_causal
        qk = tl.where(valid, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        factor = tl.exp2((m_i - m_new) * LOG2_E)
        p = tl.exp2((qk - m_new[:, None]) * LOG2_E)

        l_i = l_i * factor + tl.sum(p, axis=1)
        if V_DIM >= 16:
            p_cast = p.to(v.dtype)
            acc = acc * factor[:, None] + tl.dot(p_cast, v, out_dtype=tl.float32) # 精度不够可以加上 input_precision="ieee"
        else:
            v_f32 = v.to(tl.float32)
            acc = acc * factor[:, None] + tl.sum(p[:, :, None] * v_f32[None, :, :], axis=1)
        m_i = m_new

        start_n += BLOCK_SIZE_N

    l_i = tl.where(mask_m, l_i, 1.0)
    acc = acc / l_i[:, None]

    o_ptrs = (
        o_ptr
        + offs_m[:, None] * o_stride_m
        + pid_h * o_stride_h
        + tl.arange(0, V_DIM)[None, :] * o_stride_k
    )
    tl.store(o_ptrs, acc, mask=mask_m[:, None])
