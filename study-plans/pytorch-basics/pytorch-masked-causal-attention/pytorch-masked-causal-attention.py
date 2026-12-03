import torch

def causal_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 tensor of shape (batch, seq_q, d_v).
    """
    dk = Q.shape[-1]
    mask = torch.tril(torch.ones(Q.shape[-2], K.shape[-2])) # i need to make this to be a batched one
    
    wei = Q @ K.transpose(-2,-1) / (dk ** 0.5)
    wei = wei.masked_fill(mask==0, float('-inf'))
    out = torch.softmax(wei, dim=-1) @ V
    return out
    
