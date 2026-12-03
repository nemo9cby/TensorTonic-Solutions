import torch

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 attention tensor of shape (batch, seq_q, d_v).
    """
    dk = Q.shape[-1]
    import math
    O = torch.softmax((Q @ K.mT / math.sqrt(dk)), dim=-1) @ V
    return O
