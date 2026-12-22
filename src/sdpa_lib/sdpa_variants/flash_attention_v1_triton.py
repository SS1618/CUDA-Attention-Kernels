import torch
from sdpa_lib.base import BaseSDPA
from sdpa_lib.registry import register_variants
import triton
import triton.language as tl

configs = [
    triton.Config({'BLOCK_R': 32, 'BLOCK_C': 32}, num_warps=4, num_stages=1),
    triton.Config({'BLOCK_R': 32, 'BLOCK_C': 64}, num_warps=4, num_stages=1),
    triton.Config({'BLOCK_R': 64, 'BLOCK_C': 64}, num_warps=4, num_stages=1),
    triton.Config({'BLOCK_R': 64, 'BLOCK_C': 128}, num_warps=8, num_stages=1),
    triton.Config({'BLOCK_R': 128, 'BLOCK_C': 128}, num_warps=8, num_stages=1),
]

@register_variants("flash_attention_v1_triton")
class FlashAttentionV1Triton(BaseSDPA):
    def __init__(self):
            super().__init__()
    
    def forward(self, Q, K, V):
        return flash_attention_v1_triton(Q, K, V)

@triton.autotune(
    configs=configs,
    key=['SEQ_LEN', 'HEAD_DIM'], # Retune when sequence length or head dim changes
    restore_value=['O_ptr', 'Sum_ptr', 'Maxes_ptr'],
    )
@triton.jit
def flash_attention_v1_triton_kernel(Q_ptr, K_ptr, V_ptr, O_ptr, 
    Sum_ptr, Maxes_ptr, SEQ_LEN: tl.constexpr, HEAD_DIM: tl.constexpr, HEAD_SIZE: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):

    batch_id = tl.program_id(axis=0)
    head_id = tl.program_id(axis=1)
    Tr = (SEQ_LEN + BLOCK_R - 1) // BLOCK_R
    Tc = (SEQ_LEN + BLOCK_C - 1) // BLOCK_C

    k_desc = tl.make_tensor_descriptor(
         base=K_ptr + (batch_id * HEAD_SIZE * SEQ_LEN * HEAD_DIM) + (head_id * SEQ_LEN * HEAD_DIM),
         shape=(SEQ_LEN, HEAD_DIM),
         strides=(HEAD_DIM, 1),
         block_shape=(BLOCK_C, HEAD_DIM)
    )
    v_desc = tl.make_tensor_descriptor(
         base=V_ptr + (batch_id * HEAD_SIZE * SEQ_LEN * HEAD_DIM) + (head_id * SEQ_LEN * HEAD_DIM),
         shape=(SEQ_LEN, HEAD_DIM),
         strides=(HEAD_DIM, 1),
         block_shape=(BLOCK_C, HEAD_DIM)
    )
    q_desc = tl.make_tensor_descriptor(
         base=Q_ptr + (batch_id * HEAD_SIZE * SEQ_LEN * HEAD_DIM) + (head_id * SEQ_LEN * HEAD_DIM),
         shape=(SEQ_LEN, HEAD_DIM),
         strides=(HEAD_DIM, 1),
         block_shape=(BLOCK_R, HEAD_DIM)
    )


    o_base_ptr = O_ptr + (batch_id * HEAD_SIZE * SEQ_LEN * HEAD_DIM) + (head_id * SEQ_LEN * HEAD_DIM)

    summaxes_offsets = (batch_id * HEAD_SIZE * SEQ_LEN) + (head_id * SEQ_LEN) + tl.arange(0, BLOCK_R);

    for j in tl.range(0, SEQ_LEN, BLOCK_C):
        K_j = tl.load_tensor_descriptor(k_desc, [j, 0])
        V_j = tl.load_tensor_descriptor(v_desc, [j, 0])

        for i in tl.range(0, SEQ_LEN, BLOCK_R):
            Q_i = tl.load_tensor_descriptor(q_desc, [i, 0])

            O_i_sub = (i * HEAD_DIM) + tl.arange(0, BLOCK_R)[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
            o_mask = O_i_sub < SEQ_LEN * HEAD_DIM
            O_i = tl.load(o_base_ptr + O_i_sub, mask=o_mask)

            flat_mask = i + summaxes_offsets < (batch_id * HEAD_SIZE * SEQ_LEN) + (head_id * SEQ_LEN) + SEQ_LEN
            Sum_i = tl.load(Sum_ptr + i + summaxes_offsets, mask=flat_mask, other=0.0)
            Maxes_i = tl.load(Maxes_ptr + i + summaxes_offsets, mask = flat_mask, other=-float('inf'))

            S_ij = tl.dot(
                Q_i,
                K_j.T,
                out_dtype=tl.float32,
                input_precision="ieee",
            ) * (1 / (HEAD_DIM ** 0.5))

            local_col_idx = j + tl.arange(0, BLOCK_C)
            col_mask = local_col_idx < SEQ_LEN

            S_ij = tl.where(col_mask[None, :], S_ij, -float('inf'))

            m_ij = tl.max(S_ij, axis=1)
            P_ij = tl.exp(S_ij - m_ij[:, None])
            l_ij = tl.sum(P_ij, axis=1)

            m_i_new = tl.maximum(Maxes_i, m_ij)
            l_i_new = tl.exp(Maxes_i - m_i_new) * Sum_i + tl.exp(m_ij - m_i_new) * l_ij
            P_V = tl.dot(
                P_ij.to(V_j.dtype),
                V_j,
                out_dtype=tl.float32,
                input_precision="ieee"
            )
            O_i_new = (
                tl.where(l_i_new > 0.0, 1.0 / l_i_new, 0.0)[:, None]
                * (
                    Sum_i[:, None]
                    * tl.exp(Maxes_i - m_i_new)[:, None]
                    * O_i
                    + tl.exp(m_ij - m_i_new)[:, None] * P_V
                )
            )

            tl.store(o_base_ptr + O_i_sub, O_i_new.to(Q_i.dtype), mask=o_mask)
            tl.store(Sum_ptr + i + summaxes_offsets, l_i_new, mask = flat_mask)
            tl.store(Maxes_ptr + i + summaxes_offsets, m_i_new, mask = flat_mask)
        
        tl.debug_barrier()

def flash_attention_v1_triton(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:

    assert Q.is_cuda and K.is_cuda and V.is_cuda

    batch_size, num_heads, seq_len, head_dim = Q.shape
    output = torch.zeros_like(Q)
    sums = torch.zeros(batch_size, num_heads, seq_len, dtype=torch.float32).cuda()
    maxes = torch.full((batch_size, num_heads,seq_len), -torch.inf, dtype=torch.float32).cuda()
    grid = (batch_size, num_heads)

    triton.set_allocator(
        lambda size, alignment, stream: torch.empty(
            (size,), dtype=torch.uint8, device=Q.device
        )
    )
    flash_attention_v1_triton_kernel[grid](Q, K, V, output, sums, maxes, SEQ_LEN = seq_len, HEAD_DIM = head_dim, HEAD_SIZE = num_heads)

    return output