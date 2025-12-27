import math
import triton
import triton.language as tl

from .kernels.add import add_kernel
from .kernels.argmax import argmax_stage1_kernel, argmax_stageN_kernel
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

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK"]),)
    add_kernel[grid](a, b, c, n_elements)

    runtime.device_synchronize()
    return output


def llaisysArgmax(max_idx, max_val, vals):
    op_name = "Triton argmax"
    _validate_argmax_inputs(op_name, max_idx, max_val, vals)

    n_elements = _numel(vals.shape())
    if n_elements == 0:
        return max_idx, max_val

    runtime = RuntimeAPI(DeviceType.NVIDIA)
    runtime.set_device(vals.device_id())

    block = 1024
    num_blocks = triton.cdiv(n_elements, block)

    vals_t = TritonTensor(vals, op_name)
    max_val_t = TritonTensor(max_val, op_name)
    max_idx_t = TritonTensor(max_idx, op_name)

    if num_blocks == 1:
        argmax_stage1_kernel[(1,)](vals_t, max_val_t, max_idx_t, n_elements)
        runtime.device_synchronize()
        return max_idx, max_val

    tmp_val = Tensor((num_blocks,), dtype=vals.dtype(), device=DeviceType.NVIDIA, device_id=vals.device_id())
    tmp_idx = Tensor((num_blocks,), dtype=DataType.I64, device=DeviceType.NVIDIA, device_id=vals.device_id())

    argmax_stage1_kernel[(num_blocks,)](
        vals_t,
        TritonTensor(tmp_val, op_name),
        TritonTensor(tmp_idx, op_name),
        n_elements,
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
        )
        cur_vals, cur_idx, cur_n = out_val, out_idx, next_n

    runtime.device_synchronize()
    return max_idx, max_val
