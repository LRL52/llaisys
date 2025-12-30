import math
import os
import time
import atexit
import triton
import triton.language as tl

from .kernels.add import add_kernel
from .kernels.argmax import argmax_stage1_kernel, argmax_stageN_kernel
from .kernels.embedding import embedding_kernel
from .kernels.linear import linear_kernel
from .kernels.qkv import qkv_kernel
from .kernels.rms_norm import rms_norm_kernel
from .kernels.rope import rope_kernel
from .kernels.self_attention import self_attention_kernel
from .kernels.swiglu import swiglu_kernel
from ..llaisys_types import DataType, DeviceType
from ...runtime import RuntimeAPI
from ...tensor import Tensor


_SUPPORTED_DTYPES = {
    DataType.F32: tl.float32,
    DataType.F16: tl.float16,
    DataType.BF16: tl.bfloat16,
    DataType.I64: tl.int64,
}

_FLOAT_DTYPES = {
    DataType.F32,
    DataType.F16,
    DataType.BF16,
}

_PROFILE_OPS = os.getenv("LLAISYS_PROFILE_OPS", "0") == "1"
_SYNC_EACH_OP = os.getenv("LLAISYS_SYNC_OPS", "0") == "1" or _PROFILE_OPS
_PROFILE_STATS = {}


def _maybe_sync(runtime):
    if _SYNC_EACH_OP:
        runtime.device_synchronize()


def _profile_begin():
    if not _PROFILE_OPS:
        return None
    return time.perf_counter()


def _profile_end(op_name, start):
    if not _PROFILE_OPS or start is None:
        return
    dt = time.perf_counter() - start
    count, total = _PROFILE_STATS.get(op_name, (0, 0.0))
    _PROFILE_STATS[op_name] = (count + 1, total + dt)


def _dump_profile():
    if not _PROFILE_OPS:
        return
    items = sorted(_PROFILE_STATS.items(), key=lambda kv: kv[1][1], reverse=True)
    print("\n[LLAISYS] Triton op profile:")
    for name, (count, total) in items:
        avg_ms = (total / max(count, 1)) * 1000.0
        total_ms = total * 1000.0
        print(f"  {name}: {total_ms:.3f} ms total ({count} calls, {avg_ms:.3f} ms avg)")


if _PROFILE_OPS:
    atexit.register(_dump_profile)

# Fixed Triton configs from autotuning on RTX4090 with test/test_infer.py
_EMBED_CFG = {"BLOCK_D": 128, "num_warps": 8, "num_stages": 2}
_RMS_CFG = {"BLOCK_SIZE": 2048, "num_warps": 4, "num_stages": 3}
_ROPE_CFG = {"BLOCK_SIZE": 128, "num_warps": 4, "num_stages": 5}
_SELF_ATTN_CFG_LONG = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "num_warps": 4, "num_stages": 2}
_SELF_ATTN_CFG_SINGLE = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "num_warps": 4, "num_stages": 4}
_ARGMAX_CFG_STAGE1 = {"BLOCK": 1024, "num_warps": 4, "num_stages": 4}
_ARGMAX_CFG_STAGEN = {"BLOCK": 1024, "num_warps": 4, "num_stages": 2}

_ADD_CFG_SMALL = {"BLOCK": 256, "num_warps": 4, "num_stages": 2}   # n_elements ~= 1536
_ADD_CFG_LARGE = {"BLOCK": 64, "num_warps": 4, "num_stages": 4}    # n_elements ~= 15360

_SWIGLU_CFG_SMALL = {"BLOCK": 512, "num_warps": 8, "num_stages": 5}   # n_elements ~= 8960
_SWIGLU_CFG_LARGE = {"BLOCK": 1024, "num_warps": 16, "num_stages": 5}  # n_elements ~= 89600

_LINEAR_DEFAULT = {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8, "num_warps": 4, "num_stages": 3}
_LINEAR_CONFIGS = {
    (10, 1536, 1536): {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8, "num_warps": 4, "num_stages": 4},
    (10, 256, 1536): {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8, "num_warps": 4, "num_stages": 2},
    (10, 8960, 1536): {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8, "num_warps": 4, "num_stages": 2},
    (10, 1536, 8960): {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8, "num_warps": 4, "num_stages": 4},
    (1, 151936, 1536): {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8, "num_warps": 8, "num_stages": 3},
    (1, 1536, 1536): {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8, "num_warps": 4, "num_stages": 3},
    (1, 256, 1536): {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8, "num_warps": 4, "num_stages": 2},
    (1, 8960, 1536): {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8, "num_warps": 4, "num_stages": 2},
    (1, 1536, 8960): {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8, "num_warps": 4, "num_stages": 3},
}

def _select_add_config(n_elements):
    if n_elements <= 2048:
        return _ADD_CFG_SMALL
    return _ADD_CFG_LARGE


def _select_swiglu_config(n_elements):
    if n_elements <= 20000:
        return _SWIGLU_CFG_SMALL
    return _SWIGLU_CFG_LARGE


def _select_linear_config(m, n, k):
    cfg = _LINEAR_CONFIGS.get((m, n, k))
    if cfg is not None:
        return cfg
    if m == 1:
        return _LINEAR_CONFIGS.get((1, n, k), _LINEAR_DEFAULT)
    if m <= 32:
        return _LINEAR_CONFIGS.get((10, n, k), _LINEAR_DEFAULT)
    return _LINEAR_DEFAULT


def _select_qkv_config(m, n_q, n_k, k):
    n_max = max(n_q, n_k)
    return _select_linear_config(m, n_max, k)


def _select_self_attn_config(seq_len_q):
    if seq_len_q <= 1:
        return _SELF_ATTN_CFG_SINGLE
    return _SELF_ATTN_CFG_LONG


def _numel(shape):
    return math.prod(shape)


def _to_triton_dtype(dtype, op_name):
    if dtype in _SUPPORTED_DTYPES:
        return _SUPPORTED_DTYPES[dtype]
    raise TypeError(f"{op_name} unsupported dtype: {dtype}")


def _as_list(*tensors):
    return [t for t in tensors if t is not None]


def _require(cond, msg):
    if not cond:
        raise ValueError(msg)


def _require_nvidia(op_name, *tensors):
    for t in _as_list(*tensors):
        _require(t.device_type() == DeviceType.NVIDIA, f"{op_name} requires NVIDIA tensors")


def _require_same_device(op_name, *tensors):
    tensors = _as_list(*tensors)
    if not tensors:
        return
    dev = tensors[0].device_id()
    for t in tensors[1:]:
        _require(t.device_id() == dev, f"{op_name} requires tensors on the same device",)


def _require_supported_dtype(op_name, *tensors):
    for t in _as_list(*tensors):
        _to_triton_dtype(t.dtype(), op_name)


def _require_float_dtype(op_name, *tensors):
    for t in _as_list(*tensors):
        _require(t.dtype() in _FLOAT_DTYPES, f"{op_name} requires floating dtype, got {t.dtype()}")


def _require_same_dtype(op_name, *tensors):
    tensors = _as_list(*tensors)
    if not tensors:
        return
    dt = tensors[0].dtype()
    for t in tensors[1:]:
        _require(t.dtype() == dt, f"{op_name} requires matching dtypes")


def _require_dtype(op_name, tensor, expected):
    _require(tensor.dtype() == expected, f"{op_name} requires dtype {expected}, got {tensor.dtype()}")


def _require_same_shape(op_name, *tensors):
    tensors = _as_list(*tensors)
    if not tensors:
        return
    shape = tensors[0].shape()
    for t in tensors[1:]:
        _require(t.shape() == shape, f"{op_name} requires matching shapes")


def _require_ndim(op_name, tensor, ndim):
    _require(tensor.ndim() == ndim, f"{op_name} requires {ndim}D tensor, got {tensor.ndim()}D")


def _require_contiguous(op_name, *tensors):
    for t in _as_list(*tensors):
        _require(t.is_contiguous(), f"{op_name} only supports contiguous tensors")


def _validate_elementwise(op_name, output, *inputs):
    _require_nvidia(op_name, output, *inputs)
    _require_same_device(op_name, output, *inputs)
    _require_float_dtype(op_name, output, *inputs)
    _require_same_dtype(op_name, output, *inputs)
    _require_same_shape(op_name, output, *inputs)
    _require_contiguous(op_name, output, *inputs)


def _validate_argmax_inputs(op_name, max_idx, max_val, vals):
    _require_nvidia(op_name, max_idx, max_val, vals)
    _require_same_device(op_name, max_idx, max_val, vals)
    _require_contiguous(op_name, max_idx, max_val, vals)
    _require_ndim(op_name, vals, 1)
    _require_ndim(op_name, max_idx, 1)
    _require_ndim(op_name, max_val, 1)
    _require(vals.shape()[0] >= 1, f"{op_name} requires non-empty vals")
    _require(max_idx.shape() == (1,), f"{op_name} requires max_idx shape (1,)")
    _require(max_val.shape() == (1,), f"{op_name} requires max_val shape (1,)")
    _require_float_dtype(op_name, vals, max_val)
    _require_same_dtype(op_name, vals, max_val)
    _require_dtype(op_name, max_idx, DataType.I64)


def _validate_embedding_inputs(op_name, out, index, weight):
    _require_nvidia(op_name, out, index, weight)
    _require_same_device(op_name, out, index, weight)
    _require_contiguous(op_name, out, index, weight)
    _require_ndim(op_name, index, 1)
    _require_ndim(op_name, weight, 2)
    _require_ndim(op_name, out, 2)
    _require_dtype(op_name, index, DataType.I64)
    _require_float_dtype(op_name, out, weight)
    _require_same_dtype(op_name, out, weight)
    _require(out.shape()[0] == index.shape()[0], f"{op_name} requires out.shape[0] == index.shape[0]")
    _require(out.shape()[1] == weight.shape()[1], f"{op_name} requires out.shape[1] == weight.shape[1]")


def _validate_linear_inputs(op_name, out, inp, weight, bias):
    _require_nvidia(op_name, out, inp, weight, bias)
    _require_same_device(op_name, out, inp, weight, bias)
    _require_contiguous(op_name, out, inp, weight, bias)
    _require_ndim(op_name, out, 2)
    _require_ndim(op_name, inp, 2)
    _require_ndim(op_name, weight, 2)
    _require_float_dtype(op_name, out, inp, weight, bias)
    _require_same_dtype(op_name, out, inp, weight, bias)
    _require(out.shape()[0] == inp.shape()[0], f"{op_name} requires out.shape[0] == inp.shape[0]")
    _require(out.shape()[1] == weight.shape()[0], f"{op_name} requires out.shape[1] == weight.shape[0]")
    _require(inp.shape()[1] == weight.shape()[1], f"{op_name} requires inp.shape[1] == weight.shape[1]")
    if bias is not None:
        _require_ndim(op_name, bias, 1)
        _require(bias.shape()[0] == weight.shape()[0], f"{op_name} requires bias.shape[0] == weight.shape[0]")


def _validate_qkv_inputs(op_name, q, k, v, inp, wq, bq, wk, bk, wv, bv):
    _require_nvidia(op_name, q, k, v, inp, wq, wk, wv, bq, bk, bv)
    _require_same_device(op_name, q, k, v, inp, wq, wk, wv, bq, bk, bv)
    _require_contiguous(op_name, q, k, v, inp, wq, wk, wv, bq, bk, bv)
    _require_ndim(op_name, q, 2)
    _require_ndim(op_name, k, 2)
    _require_ndim(op_name, v, 2)
    _require_ndim(op_name, inp, 2)
    _require_ndim(op_name, wq, 2)
    _require_ndim(op_name, wk, 2)
    _require_ndim(op_name, wv, 2)
    _require_float_dtype(op_name, q, k, v, inp, wq, wk, wv)
    _require_same_dtype(op_name, q, k, v, inp, wq, wk, wv)

    _require(q.shape()[0] == inp.shape()[0], f"{op_name} requires q.shape[0] == inp.shape[0]")
    _require(k.shape()[0] == inp.shape()[0], f"{op_name} requires k.shape[0] == inp.shape[0]")
    _require(v.shape()[0] == inp.shape()[0], f"{op_name} requires v.shape[0] == inp.shape[0]")
    _require(wq.shape()[1] == inp.shape()[1], f"{op_name} requires wq.shape[1] == inp.shape[1]")
    _require(wk.shape()[1] == inp.shape()[1], f"{op_name} requires wk.shape[1] == inp.shape[1]")
    _require(wv.shape()[1] == inp.shape()[1], f"{op_name} requires wv.shape[1] == inp.shape[1]")
    _require(q.shape()[1] == wq.shape()[0], f"{op_name} requires q.shape[1] == wq.shape[0]")
    _require(k.shape()[1] == wk.shape()[0], f"{op_name} requires k.shape[1] == wk.shape[0]")
    _require(v.shape()[1] == wv.shape()[0], f"{op_name} requires v.shape[1] == wv.shape[0]")
    if bq is not None:
        _require_ndim(op_name, bq, 1)
        _require(bq.shape()[0] == wq.shape()[0], f"{op_name} requires bq.shape[0] == wq.shape[0]")
    if bk is not None:
        _require_ndim(op_name, bk, 1)
        _require(bk.shape()[0] == wk.shape()[0], f"{op_name} requires bk.shape[0] == wk.shape[0]")
    if bv is not None:
        _require_ndim(op_name, bv, 1)
        _require(bv.shape()[0] == wv.shape()[0], f"{op_name} requires bv.shape[0] == wv.shape[0]")


def _validate_rms_norm_inputs(op_name, out, inp, weight):
    _require_nvidia(op_name, out, inp, weight)
    _require_same_device(op_name, out, inp, weight)
    _require_contiguous(op_name, out, inp, weight)
    _require_ndim(op_name, out, 2)
    _require_ndim(op_name, inp, 2)
    _require_ndim(op_name, weight, 1)
    _require_float_dtype(op_name, out, inp, weight)
    _require_same_dtype(op_name, out, inp, weight)
    _require(out.shape() == inp.shape(), f"{op_name} requires out.shape == inp.shape")
    _require(weight.shape()[0] == inp.shape()[1], f"{op_name} requires weight.shape[0] == inp.shape[1]")


def _validate_rope_inputs(op_name, out, inp, pos_ids):
    _require_nvidia(op_name, out, inp, pos_ids)
    _require_same_device(op_name, out, inp, pos_ids)
    _require_contiguous(op_name, out, inp, pos_ids)
    _require_ndim(op_name, out, 3)
    _require_ndim(op_name, inp, 3)
    _require_ndim(op_name, pos_ids, 1)
    _require_float_dtype(op_name, out, inp)
    _require_same_dtype(op_name, out, inp)
    _require(out.shape() == inp.shape(), f"{op_name} requires out.shape == inp.shape")
    _require(pos_ids.shape()[0] == inp.shape()[0], f"{op_name} requires pos_ids.shape[0] == inp.shape[0]")
    _require(inp.shape()[2] % 2 == 0, f"{op_name} requires even head_dim")
    _require_dtype(op_name, pos_ids, DataType.I64)


def _validate_self_attention_inputs(op_name, attn_val, q, k, v):
    _require_nvidia(op_name, attn_val, q, k, v)
    _require_same_device(op_name, attn_val, q, k, v)
    _require_contiguous(op_name, attn_val, q, k, v)
    _require_ndim(op_name, attn_val, 3)
    _require_ndim(op_name, q, 3)
    _require_ndim(op_name, k, 3)
    _require_ndim(op_name, v, 3)
    _require_float_dtype(op_name, attn_val, q, k, v)
    _require_same_dtype(op_name, attn_val, q, k, v)

    _require(q.shape()[0] == attn_val.shape()[0], f"{op_name} requires attn_val.shape[0] == q.shape[0]")
    _require(q.shape()[1] == attn_val.shape()[1], f"{op_name} requires attn_val.shape[1] == q.shape[1]")
    _require(k.shape()[0] == v.shape()[0], f"{op_name} requires k.shape[0] == v.shape[0]")
    _require(k.shape()[1] == v.shape()[1], f"{op_name} requires k.shape[1] == v.shape[1]")
    _require(q.shape()[2] == k.shape()[2], f"{op_name} requires q.shape[2] == k.shape[2]")
    _require(attn_val.shape()[2] == v.shape()[2], f"{op_name} requires attn_val.shape[2] == v.shape[2]")
    _require(q.shape()[1] % k.shape()[1] == 0, f"{op_name} requires nh % nkvh == 0")


class TritonTensor:
    def __init__(self, tensor, op_name):
        self._tensor = tensor
        self.dtype = _to_triton_dtype(tensor.dtype(), op_name)

    def data_ptr(self):
        return int(self._tensor.data_ptr())


# add implementation
def llaisysAdd(output, input, other):
    op_name = "Triton add"
    _validate_elementwise(op_name, output, input, other)

    shape = input.shape()
    n_elements = _numel(shape)
    if n_elements == 0:
        return output

    runtime = RuntimeAPI(DeviceType.NVIDIA)
    runtime.set_device(input.device_id())

    a = TritonTensor(input, op_name)
    b = TritonTensor(other, op_name)
    c = TritonTensor(output, op_name)

    t0 = _profile_begin()
    cfg = _select_add_config(n_elements)
    grid = (triton.cdiv(n_elements, cfg["BLOCK"]),)
    add_kernel[grid](
        a,
        b,
        c,
        n_elements,
        BLOCK=cfg["BLOCK"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )

    _maybe_sync(runtime)
    _profile_end(op_name, t0)
    return output


def llaisysArgmax(max_idx, max_val, vals):
    op_name = "Triton argmax"
    _validate_argmax_inputs(op_name, max_idx, max_val, vals)

    n_elements = _numel(vals.shape())
    if n_elements == 0:
        return max_idx, max_val

    runtime = RuntimeAPI(DeviceType.NVIDIA)
    runtime.set_device(vals.device_id())

    t0 = _profile_begin()
    cfg_stage1 = _ARGMAX_CFG_STAGE1
    cfg_stagen = _ARGMAX_CFG_STAGEN
    block = cfg_stage1["BLOCK"]
    num_blocks = triton.cdiv(n_elements, block)

    vals_t = TritonTensor(vals, op_name)
    max_val_t = TritonTensor(max_val, op_name)
    max_idx_t = TritonTensor(max_idx, op_name)

    if num_blocks == 1:
        argmax_stage1_kernel[(1,)](
            vals_t,
            max_val_t,
            max_idx_t,
            n_elements,
            BLOCK=cfg_stage1["BLOCK"],
            num_warps=cfg_stage1["num_warps"],
            num_stages=cfg_stage1["num_stages"],
        )
        _maybe_sync(runtime)
        _profile_end(op_name, t0)
        return max_idx, max_val

    tmp_val = Tensor((num_blocks,), dtype=vals.dtype(), device=DeviceType.NVIDIA, device_id=vals.device_id())
    tmp_idx = Tensor((num_blocks,), dtype=DataType.I64, device=DeviceType.NVIDIA, device_id=vals.device_id())

    argmax_stage1_kernel[(num_blocks,)](
        vals_t,
        TritonTensor(tmp_val, op_name),
        TritonTensor(tmp_idx, op_name),
        n_elements,
        BLOCK=cfg_stage1["BLOCK"],
        num_warps=cfg_stage1["num_warps"],
        num_stages=cfg_stage1["num_stages"],
    )

    cur_vals = tmp_val
    cur_idx = tmp_idx
    cur_n = num_blocks
    while cur_n > 1:
        next_n = triton.cdiv(cur_n, block)
        if next_n == 1:
            out_val = max_val
            out_idx = max_idx
        else:
            out_val = Tensor((next_n,), dtype=vals.dtype(), device=DeviceType.NVIDIA, device_id=vals.device_id())
            out_idx = Tensor((next_n,), dtype=DataType.I64, device=DeviceType.NVIDIA, device_id=vals.device_id())

        argmax_stageN_kernel[(next_n,)](
            TritonTensor(cur_vals, op_name),
            TritonTensor(cur_idx, op_name),
            TritonTensor(out_val, op_name),
            TritonTensor(out_idx, op_name),
            cur_n,
            BLOCK=cfg_stagen["BLOCK"],
            num_warps=cfg_stagen["num_warps"],
            num_stages=cfg_stagen["num_stages"],
        )
        cur_vals, cur_idx, cur_n = out_val, out_idx, next_n

    _maybe_sync(runtime)
    _profile_end(op_name, t0)
    return max_idx, max_val


def llaisysEmbedding(out, index, weight):
    op_name = "Triton embedding"
    _validate_embedding_inputs(op_name, out, index, weight)

    n_rows = index.shape()[0]
    emb_dim = weight.shape()[1]
    if n_rows == 0 or emb_dim == 0:
        return out

    runtime = RuntimeAPI(DeviceType.NVIDIA)
    runtime.set_device(weight.device_id())

    out_t = TritonTensor(out, op_name)
    idx_t = TritonTensor(index, op_name)
    weight_t = TritonTensor(weight, op_name)

    t0 = _profile_begin()
    cfg = _EMBED_CFG
    grid = (n_rows, triton.cdiv(emb_dim, cfg["BLOCK_D"]))
    embedding_kernel[grid](
        out_t,
        idx_t,
        weight_t,
        emb_dim,
        BLOCK_D=cfg["BLOCK_D"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )

    _maybe_sync(runtime)
    _profile_end(op_name, t0)
    return out


def llaisysLinear(out, inp, weight, bias):
    op_name = "Triton linear"
    _validate_linear_inputs(op_name, out, inp, weight, bias)

    # [M, K] @ [N, K]^T = [M, N]
    m = out.shape()[0]
    n = out.shape()[1]
    k = inp.shape()[1]
    if m == 0 or n == 0 or k == 0:
        return out

    runtime = RuntimeAPI(DeviceType.NVIDIA)
    runtime.set_device(out.device_id())

    a = TritonTensor(inp, op_name)
    b = TritonTensor(weight, op_name)
    c = TritonTensor(out, op_name)
    if bias is None:
        bias_t = c
        has_bias = False
        stride_bias = 0
    else:
        bias_t = TritonTensor(bias, op_name)
        has_bias = True
        stride_bias = bias.strides()[0]

    stride_am, stride_ak = inp.strides()
    stride_bn, stride_bk = weight.strides()
    stride_cm, stride_cn = out.strides()

    t0 = _profile_begin()
    cfg = _select_linear_config(m, n, k)
    grid = (triton.cdiv(m, cfg["BLOCK_M"]) * triton.cdiv(n, cfg["BLOCK_N"]),)
    linear_kernel[grid](
        a,
        b,
        c,
        bias_t,
        m,
        n,
        k,
        stride_am,
        stride_ak,
        stride_bn,
        stride_bk,
        stride_cm,
        stride_cn,
        stride_bias,
        HAS_BIAS=has_bias,
        BLOCK_M=cfg["BLOCK_M"],
        BLOCK_N=cfg["BLOCK_N"],
        BLOCK_K=cfg["BLOCK_K"],
        GROUP_M=cfg["GROUP_M"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )

    _maybe_sync(runtime)
    _profile_end(op_name, t0)
    return out


def llaisysQKV(q, k, v, inp, wq, bq, wk, bk, wv, bv):
    op_name = "Triton qkv"
    _validate_qkv_inputs(op_name, q, k, v, inp, wq, bq, wk, bk, wv, bv)

    m = inp.shape()[0]
    kdim = inp.shape()[1]
    n_q = q.shape()[1]
    n_k = k.shape()[1]
    if m == 0 or kdim == 0 or n_q == 0 or n_k == 0:
        return q, k, v

    runtime = RuntimeAPI(DeviceType.NVIDIA)
    runtime.set_device(inp.device_id())

    a = TritonTensor(inp, op_name)
    wq_t = TritonTensor(wq, op_name)
    wk_t = TritonTensor(wk, op_name)
    wv_t = TritonTensor(wv, op_name)
    q_t = TritonTensor(q, op_name)
    k_t = TritonTensor(k, op_name)
    v_t = TritonTensor(v, op_name)

    bq_t = TritonTensor(bq, op_name) if bq is not None else q_t
    bk_t = TritonTensor(bk, op_name) if bk is not None else k_t
    bv_t = TritonTensor(bv, op_name) if bv is not None else v_t

    stride_am, stride_ak = inp.strides()
    stride_wqn, stride_wqk = wq.strides()
    stride_wkn, stride_wkk = wk.strides()
    stride_wvn, stride_wvk = wv.strides()
    stride_qm, stride_qn = q.strides()
    stride_km, stride_kn = k.strides()
    stride_vm, stride_vn = v.strides()

    stride_bq = bq.strides()[0] if bq is not None else 0
    stride_bk = bk.strides()[0] if bk is not None else 0
    stride_bv = bv.strides()[0] if bv is not None else 0

    cfg = _select_qkv_config(m, n_q, n_k, kdim)

    grid = (triton.cdiv(m, cfg["BLOCK_M"]) * triton.cdiv(max(n_q, n_k), cfg["BLOCK_N"]),)
    t0 = _profile_begin()
    qkv_kernel[grid](
        a,
        wq_t,
        wk_t,
        wv_t,
        bq_t,
        bk_t,
        bv_t,
        q_t,
        k_t,
        v_t,
        m,
        n_q,
        n_k,
        kdim,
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
        HAS_BIAS_Q=bq is not None,
        HAS_BIAS_K=bk is not None,
        HAS_BIAS_V=bv is not None,
        BLOCK_M=cfg["BLOCK_M"],
        BLOCK_N=cfg["BLOCK_N"],
        BLOCK_K=cfg["BLOCK_K"],
        GROUP_M=cfg["GROUP_M"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )

    _maybe_sync(runtime)
    _profile_end(op_name, t0)
    return q, k, v


def llaisysRmsNorm(out, inp, weight, eps):
    op_name = "Triton rms_norm"
    _validate_rms_norm_inputs(op_name, out, inp, weight)

    n_rows = inp.shape()[0]
    n_cols = inp.shape()[1]
    if n_rows == 0 or n_cols == 0:
        return out

    runtime = RuntimeAPI(DeviceType.NVIDIA)
    runtime.set_device(out.device_id())

    x = TritonTensor(inp, op_name)
    w = TritonTensor(weight, op_name)
    y = TritonTensor(out, op_name)

    stride_xm, stride_xn = inp.strides()
    stride_om, stride_on = out.strides()
    stride_w = weight.strides()[0]

    t0 = _profile_begin()
    cfg = _RMS_CFG
    grid = (n_rows,)
    rms_norm_kernel[grid](
        x,
        w,
        y,
        stride_xm,
        stride_xn,
        stride_w,
        stride_om,
        stride_on,
        eps,
        N_COLS=n_cols,
        BLOCK_SIZE=cfg["BLOCK_SIZE"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )

    _maybe_sync(runtime)
    _profile_end(op_name, t0)
    return out


def llaisysROPE(out, inp, pos_ids, theta):
    op_name = "Triton rope"
    _validate_rope_inputs(op_name, out, inp, pos_ids)

    seq_len, n_heads, head_dim = inp.shape()
    if seq_len == 0 or n_heads == 0 or head_dim == 0:
        return out

    runtime = RuntimeAPI(DeviceType.NVIDIA)
    runtime.set_device(out.device_id())

    x = TritonTensor(inp, op_name)
    y = TritonTensor(out, op_name)
    pos = TritonTensor(pos_ids, op_name)

    stride_xs, stride_xh, stride_xd = inp.strides()
    stride_os, stride_oh, stride_od = out.strides()
    stride_pos = pos_ids.strides()[0]
    
    # Precompute log2(theta) on host for accuracy and avoid device log.
    log2_theta = math.log2(theta)

    t0 = _profile_begin()
    cfg = _ROPE_CFG
    grid = (seq_len, n_heads, triton.cdiv(head_dim // 2, cfg["BLOCK_SIZE"]))
    rope_kernel[grid](
        x,
        y,
        pos,
        stride_xs,
        stride_xh,
        stride_xd,
        stride_os,
        stride_oh,
        stride_od,
        stride_pos,
        log2_theta,
        N_COLS=head_dim,
        BLOCK_SIZE=cfg["BLOCK_SIZE"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )

    _maybe_sync(runtime)
    _profile_end(op_name, t0)
    return out


def llaisysSelfAttention(attn_val, q, k, v, scale):
    op_name = "Triton self_attention"
    _validate_self_attention_inputs(op_name, attn_val, q, k, v)

    qlen, nh, qkd = q.shape()
    kvlen, nkvh, _ = k.shape()
    _, _, vd = v.shape()
    if qlen == 0 or kvlen == 0 or nh == 0 or qkd == 0 or vd == 0:
        return attn_val

    runtime = RuntimeAPI(DeviceType.NVIDIA)
    runtime.set_device(attn_val.device_id())

    q_t = TritonTensor(q, op_name)
    k_t = TritonTensor(k, op_name)
    v_t = TritonTensor(v, op_name)
    o_t = TritonTensor(attn_val, op_name)

    q_stride_m, q_stride_h, q_stride_k = q.strides()
    k_stride_n, k_stride_h, k_stride_k = k.strides()
    v_stride_n, v_stride_h, v_stride_k = v.strides()
    o_stride_m, o_stride_h, o_stride_k = attn_val.strides()

    group_size = nh // nkvh

    t0 = _profile_begin()
    cfg = _select_self_attn_config(qlen)
    grid = (triton.cdiv(qlen, cfg["BLOCK_SIZE_M"]), nh)

    self_attention_kernel[grid](
        q_t,
        k_t,
        v_t,
        o_t,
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
        qlen,
        kvlen,
        group_size,
        scale,
        QK_DIM=qkd,
        V_DIM=vd,
        BLOCK_SIZE_M=cfg["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )

    _maybe_sync(runtime)
    _profile_end(op_name, t0)
    return attn_val


def llaisysSwiGLU(out, gate, up):
    op_name = "Triton swiglu"
    _validate_elementwise(op_name, out, gate, up)

    n_elements = _numel(out.shape())
    if n_elements == 0:
        return out

    runtime = RuntimeAPI(DeviceType.NVIDIA)
    runtime.set_device(out.device_id())

    gate_t = TritonTensor(gate, op_name)
    up_t = TritonTensor(up, op_name)
    out_t = TritonTensor(out, op_name)

    t0 = _profile_begin()
    cfg = _select_swiglu_config(n_elements)
    grid = (triton.cdiv(n_elements, cfg["BLOCK"]),)
    swiglu_kernel[grid](
        gate_t,
        up_t,
        out_t,
        n_elements,
        BLOCK=cfg["BLOCK"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )

    _maybe_sync(runtime)
    _profile_end(op_name, t0)
    return out
