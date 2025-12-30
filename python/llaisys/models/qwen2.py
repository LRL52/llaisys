from typing import Sequence, List
import atexit
import ctypes
from ctypes import c_int, c_int64
from pathlib import Path
import json
import math
import mmap
import struct

from ..libllaisys import LIB_LLAISYS, DeviceType, DataType, MemcpyKind, llaisysDeviceType_t
from ..libllaisys.qwen2 import LlaisysQwen2Meta, LlaisysQwen2Weights
from ..runtime import RuntimeAPI
from ..tensor import Tensor
from ..ops import Ops


class Qwen2:

    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        self._device = device
        self._device_id = 0
        self._runtime = RuntimeAPI(device)
        self._closed = False

        model_path = Path(model_path)
        config = json.loads((model_path / "config.json").read_text())

        dtype = self._dtype_from_config(config.get("torch_dtype", "bfloat16"))

        self._meta = LlaisysQwen2Meta(
            dtype=dtype,
            nlayer=config["num_hidden_layers"],
            hs=config["hidden_size"],
            nh=config["num_attention_heads"],
            nkvh=config["num_key_value_heads"],
            dh=config["hidden_size"] // config["num_attention_heads"],
            di=config["intermediate_size"],
            maxseq=config["max_position_embeddings"],
            voc=config["vocab_size"],
            epsilon=config["rms_norm_eps"],
            theta=config["rope_theta"],
            end_token=config["eos_token_id"],
        )

        device_ids = (c_int * 1)(self._device_id)
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(
            self._meta, llaisysDeviceType_t(self._device), device_ids, c_int(1)
        )
        atexit.register(self.close)
        weights_ptr = LIB_LLAISYS.llaisysQwen2ModelWeights(self._model)
        self._weights: LlaisysQwen2Weights = weights_ptr.contents

        # Wrap weights and caches as non-owning tensors
        self._wrap_weights()
        self._wrap_caches()
        self._layer_buffers = {}

        # Load weights from safetensors
        self._load_weights(model_path)

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        if max_new_tokens is None:
            max_new_tokens = 1
        if top_k != 1 or top_p != 1.0 or temperature != 1.0:
            raise NotImplementedError("Only argmax sampling is supported for now.")

        tokens: List[int] = list(inputs)
        self._cache_len = 0

        # Prefill
        logits = self._forward(tokens, self._cache_len)
        next_token = self._argmax(logits)
        tokens.append(next_token)
        self._cache_len = len(inputs)

        # Decode
        for _ in range(max_new_tokens - 1):
            if next_token == self._meta.end_token:
                break
            logits = self._forward([next_token], self._cache_len)
            next_token = self._argmax(logits)
            tokens.append(next_token)
            self._cache_len += 1

        return tokens

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def close(self):
        if self._closed:
            return
        if hasattr(self, "_model") and self._model is not None:
            # ensure device work is done before destroying tensors
            try:
                self._runtime.device_synchronize()
            except Exception:
                pass
            if hasattr(self, "_layer_buffers"):
                self._layer_buffers.clear()
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model)
            self._model = None
        self._closed = True

    def _wrap_weights(self):
        self.in_embed = Tensor(tensor=self._weights.in_embed, owning=False)
        self.out_embed = Tensor(tensor=self._weights.out_embed, owning=False)
        self.out_norm_w = Tensor(tensor=self._weights.out_norm_w, owning=False)

        nlayer = int(self._meta.nlayer)
        self.attn_norm_w = [
            Tensor(tensor=self._weights.attn_norm_w[i], owning=False) for i in range(nlayer)
        ]
        self.attn_q_w = [
            Tensor(tensor=self._weights.attn_q_w[i], owning=False) for i in range(nlayer)
        ]
        self.attn_q_b = [
            Tensor(tensor=self._weights.attn_q_b[i], owning=False) for i in range(nlayer)
        ]
        self.attn_k_w = [
            Tensor(tensor=self._weights.attn_k_w[i], owning=False) for i in range(nlayer)
        ]
        self.attn_k_b = [
            Tensor(tensor=self._weights.attn_k_b[i], owning=False) for i in range(nlayer)
        ]
        self.attn_v_w = [
            Tensor(tensor=self._weights.attn_v_w[i], owning=False) for i in range(nlayer)
        ]
        self.attn_v_b = [
            Tensor(tensor=self._weights.attn_v_b[i], owning=False) for i in range(nlayer)
        ]
        self.attn_o_w = [
            Tensor(tensor=self._weights.attn_o_w[i], owning=False) for i in range(nlayer)
        ]
        self.mlp_norm_w = [
            Tensor(tensor=self._weights.mlp_norm_w[i], owning=False) for i in range(nlayer)
        ]
        self.mlp_gate_w = [
            Tensor(tensor=self._weights.mlp_gate_w[i], owning=False) for i in range(nlayer)
        ]
        self.mlp_up_w = [
            Tensor(tensor=self._weights.mlp_up_w[i], owning=False) for i in range(nlayer)
        ]
        self.mlp_down_w = [
            Tensor(tensor=self._weights.mlp_down_w[i], owning=False) for i in range(nlayer)
        ]

    def _wrap_caches(self):
        nlayer = int(self._meta.nlayer)
        self.k_cache = [
            Tensor(tensor=LIB_LLAISYS.llaisysQwen2ModelKCache(self._model, i), owning=False)
            for i in range(nlayer)
        ]
        self.v_cache = [
            Tensor(tensor=LIB_LLAISYS.llaisysQwen2ModelVCache(self._model, i), owning=False)
            for i in range(nlayer)
        ]

    def _dtype_from_config(self, dtype_name: str) -> DataType:
        if dtype_name == "float16":
            return DataType.F16
        if dtype_name == "float32":
            return DataType.F32
        if dtype_name == "bfloat16":
            return DataType.BF16
        raise TypeError(f"Unsupported dtype: {dtype_name}")

    def _load_weights(self, model_path: Path):
        # dtype_sizes = {
        #     "BF16": 2,
        #     "F16": 2,
        #     "F32": 4,
        #     "F64": 8,
        #     "I64": 8,
        #     "I32": 4,
        #     "I16": 2,
        #     "I8": 1,
        #     "U8": 1,
        #     "BOOL": 1,
        # }

        for file in sorted(model_path.glob("*.safetensors")):
            with open(file, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
                try:
                    if mm.size() < 8:
                        raise ValueError(f"Invalid safetensors file: {file}")
                    header_len = struct.unpack_from("<Q", mm, 0)[0]
                    header_start = 8
                    header_end = header_start + header_len
                    header = json.loads(mm[header_start:header_end].decode("utf-8"))
                    data_start = header_end

                    for name_, info in header.items():
                        if name_ == "__metadata__":
                            continue
                        # dtype = info["dtype"]
                        # shape = info["shape"]
                        start, end = info["data_offsets"]
                        # elem_size = dtype_sizes.get(dtype)
                        # if elem_size is None:
                        #     raise TypeError(f"Unsupported safetensors dtype: {dtype}")

                        # numel = 1
                        # for dim in shape:
                        #     numel *= dim
                        # expected_bytes = numel * elem_size
                        # actual_bytes = end - start
                        # if actual_bytes != expected_bytes:
                        #     raise ValueError(
                        #         f"Size mismatch for {name_}: expected {expected_bytes}, got {actual_bytes}"
                        #     )

                        offset = data_start + start
                        ptr_obj = ctypes.c_char.from_buffer(mm, offset)
                        src_ptr = ctypes.addressof(ptr_obj)

                        if name_ == "model.embed_tokens.weight":
                            self.in_embed.load(src_ptr)
                        elif name_ == "lm_head.weight":
                            self.out_embed.load(src_ptr)
                        elif name_ == "model.norm.weight":
                            self.out_norm_w.load(src_ptr)
                        elif ".input_layernorm.weight" in name_:
                            layer = int(name_.split(".")[2])
                            self.attn_norm_w[layer].load(src_ptr)
                        elif ".self_attn.q_proj.weight" in name_:
                            layer = int(name_.split(".")[2])
                            self.attn_q_w[layer].load(src_ptr)
                        elif ".self_attn.q_proj.bias" in name_:
                            layer = int(name_.split(".")[2])
                            self.attn_q_b[layer].load(src_ptr)
                        elif ".self_attn.k_proj.weight" in name_:
                            layer = int(name_.split(".")[2])
                            self.attn_k_w[layer].load(src_ptr)
                        elif ".self_attn.k_proj.bias" in name_:
                            layer = int(name_.split(".")[2])
                            self.attn_k_b[layer].load(src_ptr)
                        elif ".self_attn.v_proj.weight" in name_:
                            layer = int(name_.split(".")[2])
                            self.attn_v_w[layer].load(src_ptr)
                        elif ".self_attn.v_proj.bias" in name_:
                            layer = int(name_.split(".")[2])
                            self.attn_v_b[layer].load(src_ptr)
                        elif ".self_attn.o_proj.weight" in name_:
                            layer = int(name_.split(".")[2])
                            self.attn_o_w[layer].load(src_ptr)
                        elif ".post_attention_layernorm.weight" in name_:
                            layer = int(name_.split(".")[2])
                            self.mlp_norm_w[layer].load(src_ptr)
                        elif ".mlp.gate_proj.weight" in name_:
                            layer = int(name_.split(".")[2])
                            self.mlp_gate_w[layer].load(src_ptr)
                        elif ".mlp.up_proj.weight" in name_:
                            layer = int(name_.split(".")[2])
                            self.mlp_up_w[layer].load(src_ptr)
                        elif ".mlp.down_proj.weight" in name_:
                            layer = int(name_.split(".")[2])
                            self.mlp_down_w[layer].load(src_ptr)
                        ptr_obj = None
                finally:
                    mm.close()

    def _get_layer_buffers(self, seq_len: int):
        buf = self._layer_buffers.get(seq_len)
        if buf is not None:
            return buf

        hs = int(self._meta.hs)
        nh = int(self._meta.nh)
        nkvh = int(self._meta.nkvh)
        dh = int(self._meta.dh)
        di = int(self._meta.di)
        dtype = self._meta.dtype

        buf = {
            "x1": Tensor((seq_len, hs), dtype=dtype, device=self._device, device_id=self._device_id),
            "q": Tensor((seq_len, hs), dtype=dtype, device=self._device, device_id=self._device_id),
            "k": Tensor((seq_len, nkvh * dh), dtype=dtype, device=self._device, device_id=self._device_id),
            "v": Tensor((seq_len, nkvh * dh), dtype=dtype, device=self._device, device_id=self._device_id),
            "attn": Tensor((seq_len, nh, dh), dtype=dtype, device=self._device, device_id=self._device_id),
            "attn_out": Tensor((seq_len, hs), dtype=dtype, device=self._device, device_id=self._device_id),
            "x2": Tensor((seq_len, hs), dtype=dtype, device=self._device, device_id=self._device_id),
            "gate": Tensor((seq_len, di), dtype=dtype, device=self._device, device_id=self._device_id),
            "up": Tensor((seq_len, di), dtype=dtype, device=self._device, device_id=self._device_id),
            "mlp": Tensor((seq_len, di), dtype=dtype, device=self._device, device_id=self._device_id),
            "down": Tensor((seq_len, hs), dtype=dtype, device=self._device, device_id=self._device_id),
        }

        self._layer_buffers[seq_len] = buf
        return buf

    def _forward(self, token_ids: Sequence[int], start_pos: int) -> Tensor:
        seq_len = len(token_ids)
        hs = int(self._meta.hs)
        nh = int(self._meta.nh)
        nkvh = int(self._meta.nkvh)
        dh = int(self._meta.dh)
        di = int(self._meta.di)
        voc = int(self._meta.voc)
        scale = 1.0 / math.sqrt(dh)

        idx = Tensor.from_ints(list(token_ids), device=self._device, device_id=self._device_id)
        x = Tensor((seq_len, hs), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
        Ops.embedding(x, idx, self.in_embed)

        pos_ids = Tensor.from_ints(list(range(start_pos, start_pos + seq_len)), device=self._device, device_id=self._device_id)
        layer_bufs = self._get_layer_buffers(seq_len)

        for layer in range(int(self._meta.nlayer)):
            if layer_bufs is None:
                x1 = Tensor((seq_len, hs), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
                q = Tensor((seq_len, hs), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
                k = Tensor((seq_len, nkvh * dh), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
                v = Tensor((seq_len, nkvh * dh), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
                attn = Tensor((seq_len, nh, dh), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
                attn_out = Tensor((seq_len, hs), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
                x2 = Tensor((seq_len, hs), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
                gate = Tensor((seq_len, di), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
                up = Tensor((seq_len, di), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
                mlp = Tensor((seq_len, di), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
                down = Tensor((seq_len, hs), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
            else:
                buf = layer_bufs
                x1 = buf["x1"]
                q = buf["q"]
                k = buf["k"]
                v = buf["v"]
                attn = buf["attn"]
                attn_out = buf["attn_out"]
                x2 = buf["x2"]
                gate = buf["gate"]
                up = buf["up"]
                mlp = buf["mlp"]
                down = buf["down"]
            Ops.rms_norm(x1, x, self.attn_norm_w[layer], self._meta.epsilon)

            Ops.qkv(q, k, v, x1, self.attn_q_w[layer], self.attn_q_b[layer], self.attn_k_w[layer], self.attn_k_b[layer], self.attn_v_w[layer], self.attn_v_b[layer])

            q = q.view(seq_len, nh, dh)
            k = k.view(seq_len, nkvh, dh)
            v = v.view(seq_len, nkvh, dh)

            Ops.rope(q, q, pos_ids, self._meta.theta)
            Ops.rope(k, k, pos_ids, self._meta.theta)

            k_cache_slice = self.k_cache[layer].slice(0, start_pos, start_pos + seq_len)
            v_cache_slice = self.v_cache[layer].slice(0, start_pos, start_pos + seq_len)
            k_cache_slice.load_from_device(k.data_ptr())
            v_cache_slice.load_from_device(v.data_ptr())

            total_len = start_pos + seq_len
            k_view = self.k_cache[layer].slice(0, 0, total_len)
            v_view = self.v_cache[layer].slice(0, 0, total_len)

            Ops.self_attention(attn, q, k_view, v_view, scale)

            attn2 = attn.view(seq_len, hs)
            Ops.linear(attn_out, attn2, self.attn_o_w[layer], None)
            Ops.add(x, x, attn_out)

            Ops.rms_norm(x2, x, self.mlp_norm_w[layer], self._meta.epsilon)

            Ops.linear(gate, x2, self.mlp_gate_w[layer], None)
            Ops.linear(up, x2, self.mlp_up_w[layer], None)

            Ops.swiglu(mlp, gate, up)

            Ops.linear(down, mlp, self.mlp_down_w[layer], None)
            Ops.add(x, x, down)

        x_norm = Tensor((seq_len, hs), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
        Ops.rms_norm(x_norm, x, self.out_norm_w, self._meta.epsilon)

        x_last = x_norm.slice(0, seq_len - 1, seq_len)
        logits = Tensor((1, voc), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
        Ops.linear(logits, x_last, self.out_embed, None)
        return logits

    def _argmax(self, logits: Tensor) -> int:
        logits_1d = logits.view(logits.shape()[1])
        max_idx = Tensor((1,), dtype=DataType.I64, device=self._device, device_id=self._device_id)
        max_val = Tensor((1,), dtype=self._meta.dtype, device=self._device, device_id=self._device_id)
        Ops.argmax(max_idx, max_val, logits_1d)

        host = (c_int64 * 1)()
        kind = MemcpyKind.D2H if self._device == DeviceType.NVIDIA else MemcpyKind.H2H
        self._runtime.memcpy_sync(host, max_idx.data_ptr(), 8, kind)
        return int(host[0])
