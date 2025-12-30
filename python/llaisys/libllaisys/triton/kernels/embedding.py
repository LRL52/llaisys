import itertools
import triton
import triton.language as tl


# Autotune disabled; using fixed configs in setup_kernels.py
# @triton.autotune(
#     configs=[
#         triton.Config({"BLOCK_D": 64}, num_warps=4, num_stages=2),
#         triton.Config({"BLOCK_D": 128}, num_warps=4, num_stages=2),
#         triton.Config({"BLOCK_D": 128}, num_warps=8, num_stages=2),
#         triton.Config({"BLOCK_D": 256}, num_warps=4, num_stages=2),
#         triton.Config({"BLOCK_D": 256}, num_warps=8, num_stages=3),
#         triton.Config({"BLOCK_D": 512}, num_warps=8, num_stages=3),
#     ],
#     key=["emb_dim"],
# )
_EMBED_CONFIGS = [
    triton.Config({"BLOCK_D": block}, num_warps=warps, num_stages=stages)
    for block, warps, stages in itertools.product(
        (64, 128, 256, 512, 1024, 2048),
        (4, 8, 16),
        (2, 3, 4, 5),
    )
]
# Autotune disabled; using fixed configs in setup_kernels.py
# @triton.autotune(configs=_EMBED_CONFIGS, key=["emb_dim"])
@triton.jit
def embedding_kernel(out_ptr, idx_ptr, weight_ptr, emb_dim, BLOCK_D: tl.constexpr):
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)

    row = pid_row
    idx = tl.load(idx_ptr + row).to(tl.int64)

    col_offsets = pid_col * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = col_offsets < emb_dim

    emb_dim_i64 = tl.full((), emb_dim, tl.int64)
    weight_offsets = idx * emb_dim_i64 + col_offsets.to(tl.int64)
    vals = tl.load(weight_ptr + weight_offsets, mask=mask, other=0)
    
    output_offsets = row * emb_dim_i64 + col_offsets.to(tl.int64)
    tl.store(out_ptr + output_offsets, vals, mask=mask)
