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

# def _attn_configs():
#     return [
#         triton.Config(
#             {"BLOCK_SIZE_M": block_size_m, "BLOCK_SIZE_N": block_size_n},
#             num_stages=num_stages,
#             num_warps=num_warps,
#         )
#         for block_size_m, block_size_n, num_stages, num_warps in itertools.product(
#             # (16, 32, 64, 128, 256), (16, 32, 64, 128), (2, 3, 4, 5), (4, 8, 16)
#             (128,), (128,), (3, 4), (4, 8)
#         )
#     ]

@triton.autotune(
    configs=_attn_configs(),
    # key=["QK_DIM", "V_DIM", "seq_len_q", "seq_len_k_v"],
    key=["QK_DIM", "V_DIM"],
)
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
    q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)

    kv_head = pid_h // group_size
    scale_f = tl.full((), scale, tl.float32)
    causal_offset = seq_len_k_v - seq_len_q

    m_i = tl.where(mask_m, -float("inf"), 0.0).to(tl.float32)

    # First pass: compute row-wise max for numerical stability (closer to torch sdpa)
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

        k = tl.load(k_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)

        if QK_DIM >= 16:
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32, input_precision="ieee")
        else:
            qk = tl.sum(q[:, None, :] * k[None, :, :], axis=2)
        qk = qk * scale_f

        causal_limit = offs_m + causal_offset
        mask_causal = offs_n[None, :] <= causal_limit[:, None]
        valid = mask_m[:, None] & mask_n[None, :] & mask_causal
        qk = tl.where(valid, qk, -float("inf"))

        m_i = tl.maximum(m_i, tl.max(qk, axis=1))
        start_n += BLOCK_SIZE_N

    # Second pass: compute softmax and output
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

        k = tl.load(k_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)

        if QK_DIM >= 16:
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32, input_precision="ieee")
        else:
            qk = tl.sum(q[:, None, :] * k[None, :, :], axis=2)
        qk = qk * scale_f

        causal_limit = offs_m + causal_offset
        mask_causal = offs_n[None, :] <= causal_limit[:, None]
        valid = mask_m[:, None] & mask_n[None, :] & mask_causal
        qk = tl.where(valid, qk, -float("inf"))

        p = tl.exp(qk - m_i[:, None])
        l_i += tl.sum(p, axis=1)
        if V_DIM >= 16:
            acc += tl.dot(p, v, out_dtype=tl.float32, input_precision="ieee")
        else:
            acc += tl.sum(p[:, :, None] * v[None, :, :], axis=1)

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
