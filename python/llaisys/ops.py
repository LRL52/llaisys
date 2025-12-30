import os
from ctypes import c_float, c_int

from .tensor import Tensor


_USE_TRITON = os.environ.get("ENABLE_TRITON") == "True"
_USE_NT = os.environ.get("ENABLE_NT") == "True"
assert not (_USE_TRITON and _USE_NT), "Cannot enable both TRITON and NINETOOTHED at the same time."

if _USE_TRITON:
    from .libllaisys import triton as TRITON

    _CURRENT_LIB = TRITON
    print("LLAISYS Ops: Using TRITON for accelerated kernels.")
elif _USE_NT:
    from .libllaisys import NINETOOTHED
    
    _CURRENT_LIB = NINETOOTHED
    print("LLAISYS Ops: Using NINETOOTHED for accelerated kernels.")
else:
    from .libllaisys import LIB_LLAISYS
    
    _CURRENT_LIB = LIB_LLAISYS
    print("LLAISYS Ops: Using default LIB_LLAISYS kernels.")


class Ops:
    @staticmethod
    def add(c: Tensor, a: Tensor, b: Tensor):
        if _USE_TRITON:
            _CURRENT_LIB.llaisysAdd(c, a, b)
        else:
            _CURRENT_LIB.llaisysAdd(c.lib_tensor(), a.lib_tensor(), b.lib_tensor())

    @staticmethod
    def argmax(max_idx: Tensor, max_val: Tensor, vals: Tensor):
        if _USE_TRITON:
            _CURRENT_LIB.llaisysArgmax(max_idx, max_val, vals)
        else:
            _CURRENT_LIB.llaisysArgmax(max_idx.lib_tensor(), max_val.lib_tensor(), vals.lib_tensor())

    @staticmethod
    def embedding(out: Tensor, index: Tensor, weight: Tensor):
        if _USE_TRITON:
            _CURRENT_LIB.llaisysEmbedding(out, index, weight)
        else:
            _CURRENT_LIB.llaisysEmbedding(out.lib_tensor(), index.lib_tensor(), weight.lib_tensor())

    @staticmethod
    def linear(out: Tensor, inp: Tensor, weight: Tensor, bias: Tensor):
        if _USE_TRITON:
            _CURRENT_LIB.llaisysLinear(out, inp, weight, bias)
        else:
            _CURRENT_LIB.llaisysLinear(out.lib_tensor(), inp.lib_tensor(), weight.lib_tensor(), bias.lib_tensor())

    @staticmethod
    def qkv(q: Tensor, k: Tensor, v: Tensor, inp: Tensor, wq: Tensor, bq: Tensor, wk: Tensor, bk: Tensor, wv: Tensor, bv: Tensor):
        if _USE_TRITON:
            _CURRENT_LIB.llaisysQKV(q, k, v, inp, wq, bq, wk, bk, wv, bv)
        else:
            Ops.linear(q, inp, wq, bq)
            Ops.linear(k, inp, wk, bk)
            Ops.linear(v, inp, wv, bv)

    @staticmethod
    def rearrange(out: Tensor, inp: Tensor):
        _CURRENT_LIB.llaisysRearrange(out.lib_tensor(), inp.lib_tensor())

    @staticmethod
    def rms_norm(out: Tensor, inp: Tensor, weight: Tensor, eps: float):
        if _USE_TRITON:
            _CURRENT_LIB.llaisysRmsNorm(out, inp, weight, eps)
        else:
            _CURRENT_LIB.llaisysRmsNorm(out.lib_tensor(), inp.lib_tensor(), weight.lib_tensor(), c_float(eps))

    @staticmethod
    def rope(out: Tensor, inp: Tensor, pos_ids: Tensor, theta: float):
        if _USE_TRITON:
            _CURRENT_LIB.llaisysROPE(out, inp, pos_ids, theta)
        else:
            _CURRENT_LIB.llaisysROPE(out.lib_tensor(), inp.lib_tensor(), pos_ids.lib_tensor(), c_float(theta))

    @staticmethod
    def self_attention(attn_val: Tensor, q: Tensor, k: Tensor, v: Tensor, scale: float):
        if _USE_TRITON:
            _CURRENT_LIB.llaisysSelfAttention(attn_val, q, k, v, scale)
        else:
            _CURRENT_LIB.llaisysSelfAttention(attn_val.lib_tensor(), q.lib_tensor(), k.lib_tensor(), v.lib_tensor(), c_float(scale))

    @staticmethod
    def swiglu(out: Tensor, gate: Tensor, up: Tensor):
        if _USE_TRITON:
            _CURRENT_LIB.llaisysSwiGLU(out, gate, up)
        else:
            _CURRENT_LIB.llaisysSwiGLU(out.lib_tensor(), gate.lib_tensor(), up.lib_tensor())
