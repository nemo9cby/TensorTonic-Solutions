import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.W_q = nn.Parameter(torch.randn(d_model, d_model))
        self.W_k = nn.Parameter(torch.randn(d_model, d_model))
        self.W_v = nn.Parameter(torch.randn(d_model, d_model))
        self.W_o = nn.Parameter(torch.randn(d_model, d_model))

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor of shape (batch, seq_len, d_model).
        """
        # if Q is (B, T, dk) now it changes to (B, H, T, dk//H)
        # same for
        B, T, dk = Q.shape
        assert dk == self.d_model
        Q = Q @ self.W_q
        K = K @ self.W_k
        V = V @ self.W_v
        
        Q = Q.reshape(B, T, self.num_heads, dk // self.num_heads)
        K = K.reshape(B, T, self.num_heads, dk // self.num_heads)
        V = V.reshape(B, T, self.num_heads, dk // self.num_heads)

        Q = Q.transpose(1,2)
        K = K.transpose(1,2)
        V = V.transpose(1,2)
        
        mh = torch.softmax((Q @ K.transpose(-2,-1) / (dk//self.num_heads)**0.5), dim=-1) @ V # B, H, T, dk//H
        mh = mh.transpose(1,2) # B, T, H, dk//H
        mh = mh.reshape(B, T, dk)
        
        
        mh = mh @ self.W_o 

        return mh
