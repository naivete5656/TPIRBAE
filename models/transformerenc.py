import itertools

import torch
import torch.nn as nn

from einops import rearrange


class PreNorm(nn.Module):
    def __init__(self, emb_dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(emb_dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        x = self.norm(x)
        if "x_kv" in kwargs.keys():
            kwargs["x_kv"] = self.norm(kwargs["x_kv"])

        return self.fn(x, **kwargs)


class FeedForward(nn.Module):
    def __init__(self, emb_dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class MultiHeadAttention(nn.Module):
    def __init__(
        self, emb_dim, heads=4, dropout=0.0, attn_bias=False, resolution=(5, 5)
    ):
        super().__init__()

        assert (
            emb_dim % heads == 0
        ), "The dimension size must be a multiple of the number of heads."

        dim_head = emb_dim // heads
        project_out = not (heads == 1)

        self.heads = heads
        self.drop_p = dropout
        self.scale = dim_head**-0.5
        self.attend = nn.Softmax(dim=-1)

        self.to_qkv = nn.Linear(emb_dim, emb_dim * 3, bias=False)

        self.to_out = (
            nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

        self.attn_bias = attn_bias
        if attn_bias:
            points = list(itertools.product(range(resolution[0]), range(resolution[1])))
            N = len(points)
            attention_offsets = {}
            idxs = []
            for p1 in points:
                for p2 in points:
                    offset = (abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))
                    if offset not in attention_offsets:
                        attention_offsets[offset] = len(attention_offsets)
                    idxs.append(attention_offsets[offset])
            self.attention_biases = torch.nn.Parameter(
                torch.zeros(heads, len(attention_offsets))
            )
            self.register_buffer(
                "attention_bias_idxs",
                torch.LongTensor(idxs).view(N, N),
                persistent=False,
            )

    @torch.no_grad()
    def train(self, mode=True):
        if self.attn_bias:
            super().train(mode)
            if mode and hasattr(self, "ab"):
                del self.ab
            else:
                self.ab = self.attention_biases[:, self.attention_bias_idxs]

    def forward(self, x, mask=None, return_attn=False):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv)

        qk = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if self.attn_bias:
            qk += (
                self.attention_biases[:, self.attention_bias_idxs]
                if self.training
                else self.ab
            )

        if mask is not None:
            fill_value = torch.finfo(torch.float16).min
            ind_mask = mask.shape[-1]
            qk[:, :, -ind_mask:, -ind_mask:] = qk[
                :, :, -ind_mask:, -ind_mask:
            ].masked_fill(mask == 0, fill_value)

        attn_weights = self.attend(qk)  # b h n n
        if return_attn:
            attn_weights_averaged = attn_weights.mean(dim=1)

        out = torch.matmul(attn_weights, v)
        out = rearrange(out, "b h n d -> b n (h d)")

        if return_attn:
            return self.to_out(out), attn_weights_averaged[:, 0]
        else:
            return self.to_out(out)
      
        
class TransformerEncoder(nn.Module):
    def __init__(
        self,
        emb_dim,
        depth,
        heads,
        mlp_dim,
        dropout=0.0,
        attn_bias=False,
        resolution=(5, 5),
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        PreNorm(
                            emb_dim,
                            MultiHeadAttention(
                                emb_dim,
                                heads=heads,
                                dropout=dropout,
                                attn_bias=attn_bias,
                                resolution=resolution,
                            ),
                        ),
                        PreNorm(
                            emb_dim, FeedForward(emb_dim, mlp_dim, dropout=dropout)
                        ),
                    ]
                )
            )

    def forward(self, x, mask=None, return_attn=False):
        for attn, ff in self.layers:
            if return_attn:
                attn_out, attn_weights = attn(x, mask=mask, return_attn=return_attn)
                x += attn_out  # residual connection after attention
                x = ff(x) + x  # residual connection after feed forward net

            else:
                x = attn(x, mask=mask) + x  # residual connection after attention
                x = ff(x) + x  # residual connection after feed forward net

        if return_attn:
            return x, attn_weights
        else:
            return x