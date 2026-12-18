"""Optional residual blocks for the electrode ring and the causal patch clock."""
import torch
from torch import nn
from torch.nn import functional as F


class RingAttention(nn.Module):
    """Attend to all 16 electrodes independently at each patch time."""

    def __init__(self, channel_dim):
        super().__init__()
        if type(channel_dim) is not int or channel_dim < 1:
            raise ValueError("channel_dim must be a positive integer")
        self.heads = next(h for h in (4, 2, 1) if channel_dim % h == 0)
        self.norm = nn.LayerNorm(channel_dim) if channel_dim > 1 else nn.Identity()
        self.qkv = nn.Linear(channel_dim, 3 * channel_dim, bias=False)
        self.out = nn.Linear(channel_dim, channel_dim, bias=False)

        # Each head starts with a different locality scale. Directed offsets
        # share parameters across rotations but can learn distinct +1/-1 taps.
        idx = torch.arange(16)
        self.register_buffer("offset", (idx[None, :] - idx[:, None]) % 16, persistent=False)
        distance = torch.minimum(idx, 16 - idx).float()
        self.relative_bias = nn.Parameter(-distance / torch.arange(1, self.heads + 1)[:, None])

    def forward(self, x):
        if x.ndim != 4 or x.shape[-2:] != (16, self.qkv.in_features):
            raise ValueError("expected electrode features [B,N,16,channel_dim]")
        b, n, c, d = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b * n, c, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.relative_bias[:, self.offset].to(q.dtype)
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return x + self.out(mixed.transpose(1, 2).reshape_as(x))


class CausalMultiScale(nn.Module):
    """Fuse trailing 3/10/25-token windows (60/200/500 ms at 50 Hz)."""

    def __init__(self, d_model):
        super().__init__()
        if type(d_model) is not int or d_model < 1:
            raise ValueError("d_model must be a positive integer")
        self.norm = nn.LayerNorm(d_model) if d_model > 1 else nn.Identity()
        self.branches = nn.ModuleList(
            nn.Conv1d(d_model, d_model, width, groups=d_model, bias=False)
            for width in (3, 10, 25)
        )
        self.gate = nn.Linear(d_model, len(self.branches))
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.gate.in_features or x.shape[1] < 1:
            raise ValueError("expected nonempty causal tokens [B,N,d_model]")
        z = self.norm(x)
        weights = self.gate(z).softmax(-1).transpose(1, 2)
        features = z.transpose(1, 2)
        mixed = sum(
            weight * branch(F.pad(features, (branch.kernel_size[0] - 1, 0)))
            for weight, branch in zip(weights.split(1, dim=1), self.branches)
        )
        return x + self.out(F.gelu(mixed.transpose(1, 2)))
