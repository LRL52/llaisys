import itertools
import triton
import triton.language as tl


def _matmul_configs():
    configs = []
    for block_m, block_n, block_k, num_stages, num_warps in itertools.product(
        (16, 32, 64, 128),
        (16, 32, 64, 128),
        (32,),
        (2, 3, 4),
        (4, 8),
    ):
        configs.append(
            triton.Config(
                {"BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K": block_k, "GROUP_M": 8},
                num_warps=num_warps,
                num_stages=num_stages,
            )
        )
    return configs


# Autotune disabled; using fixed configs in setup_kernels.py
# @triton.autotune(configs=_matmul_configs(), key=["M", "NQ", "NK", "K"])
@triton.jit
def qkv_kernel(
    a_ptr,
    wq_ptr,
    wk_ptr,
    wv_ptr,
    bq_ptr,
    bk_ptr,
    bv_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    M,
    NQ,
    NK,
    K,
    stride_am,
    stride_ak,
    stride_wqn,
    stride_wqk,
    stride_wkn,
    stride_wkk,
    stride_wvn,
    stride_wvk,
    stride_qm,
    stride_qn,
    stride_km,
    stride_kn,
    stride_vm,
    stride_vn,
    stride_bq,
    stride_bk,
    stride_bv,
    HAS_BIAS_Q: tl.constexpr,
    HAS_BIAS_K: tl.constexpr,
    HAS_BIAS_V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(tl.maximum(NQ, NK), BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)

    wq_ptrs = wq_ptr + (offs_n[None, :] * stride_wqn + offs_k[:, None] * stride_wqk)
    wk_ptrs = wk_ptr + (offs_n[None, :] * stride_wkn + offs_k[:, None] * stride_wkk)
    wv_ptrs = wv_ptr + (offs_n[None, :] * stride_wvn + offs_k[:, None] * stride_wvk)

    acc_q = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_k = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_v = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    k = 0
    while k < K:
        k_mask = (offs_k + k) < K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)

        nq_mask = offs_n < NQ
        nk_mask = offs_n < NK
        bq = tl.load(wq_ptrs, mask=k_mask[:, None] & nq_mask[None, :], other=0.0)
        bk = tl.load(wk_ptrs, mask=k_mask[:, None] & nk_mask[None, :], other=0.0)
        bv = tl.load(wv_ptrs, mask=k_mask[:, None] & nk_mask[None, :], other=0.0)

        acc_q += tl.dot(a, bq, out_dtype=tl.float32)
        acc_k += tl.dot(a, bk, out_dtype=tl.float32)
        acc_v += tl.dot(a, bv, out_dtype=tl.float32)

        a_ptrs += BLOCK_K * stride_ak
        wq_ptrs += BLOCK_K * stride_wqk
        wk_ptrs += BLOCK_K * stride_wkk
        wv_ptrs += BLOCK_K * stride_wvk
        k += BLOCK_K

    if HAS_BIAS_Q:
        bias_q = tl.load(bq_ptr + offs_n * stride_bq, mask=offs_n < NQ, other=0.0)
        acc_q += bias_q[None, :]
    if HAS_BIAS_K:
        bias_k = tl.load(bk_ptr + offs_n * stride_bk, mask=offs_n < NK, other=0.0)
        acc_k += bias_k[None, :]
    if HAS_BIAS_V:
        bias_v = tl.load(bv_ptr + offs_n * stride_bv, mask=offs_n < NK, other=0.0)
        acc_v += bias_v[None, :]

    q_ptrs = q_ptr + offs_m[:, None] * stride_qm + offs_n[None, :] * stride_qn
    k_ptrs = k_ptr + offs_m[:, None] * stride_km + offs_n[None, :] * stride_kn
    v_ptrs = v_ptr + offs_m[:, None] * stride_vm + offs_n[None, :] * stride_vn

    mask_q = (offs_m[:, None] < M) & (offs_n[None, :] < NQ)
    mask_kv = (offs_m[:, None] < M) & (offs_n[None, :] < NK)

    tl.store(q_ptrs, acc_q, mask=mask_q)
    tl.store(k_ptrs, acc_k, mask=mask_kv)
    tl.store(v_ptrs, acc_v, mask=mask_kv)
