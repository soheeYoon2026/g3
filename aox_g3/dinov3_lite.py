"""DINOv3 ViT (inference only) in plain torch, so the upload check needs no `transformers` package.

Ported from Hugging Face transformers' models/dinov3_vit/modeling_dinov3_vit.py (Apache License 2.0, Copyright the
HuggingFace Inc. team and Meta Platforms): same module and parameter names, so the published model.safetensors loads
unchanged.  Only what inference needs is kept (no masking, no drop path, no training-time RoPE augmentation).
The weights themselves are under the DINOv3 License (https://ai.meta.com/resources/models-and-libraries/dinov3-license).

    m = load("/path/with/config.json+model.safetensors", device="cuda")
    tokens = m(pixel_values)        # (batch, 1 + registers + patches, hidden) after the final LayerNorm
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn


class Embeddings(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, c["hidden_size"]))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, c["hidden_size"]))
        self.register_tokens = nn.Parameter(torch.zeros(1, c["num_register_tokens"], c["hidden_size"]))
        self.patch_embeddings = nn.Conv2d(c["num_channels"], c["hidden_size"], c["patch_size"], c["patch_size"])

    def forward(self, x):
        p = self.patch_embeddings(x.to(self.patch_embeddings.weight.dtype)).flatten(2).transpose(1, 2)
        b = x.shape[0]
        return torch.cat([self.cls_token.expand(b, -1, -1), self.register_tokens.expand(b, -1, -1), p], 1)


class Rope(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.patch = c["patch_size"]
        head = c["hidden_size"] // c["num_attention_heads"]
        self.register_buffer("inv_freq", 1 / c["rope_theta"] ** torch.arange(0, 1, 4 / head, dtype=torch.float32),
                             persistent=False)

    def forward(self, x):
        h, w = x.shape[2] // self.patch, x.shape[3] // self.patch
        dev = x.device
        ch = torch.arange(0.5, h, dtype=torch.float32, device=dev) / h
        cw = torch.arange(0.5, w, dtype=torch.float32, device=dev) / w
        coords = 2.0 * torch.stack(torch.meshgrid(ch, cw, indexing="ij"), -1).flatten(0, 1) - 1.0
        ang = (2 * math.pi * coords[:, :, None] * self.inv_freq[None, None, :]).flatten(1, 2).tile(2)
        return torch.cos(ang).to(x.dtype), torch.sin(ang).to(x.dtype)


def _rot_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-b, a), -1)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["hidden_size"]
        self.heads = c["num_attention_heads"]
        self.q_proj = nn.Linear(d, d, bias=c["query_bias"])
        self.k_proj = nn.Linear(d, d, bias=c["key_bias"])
        self.v_proj = nn.Linear(d, d, bias=c["value_bias"])
        self.o_proj = nn.Linear(d, d, bias=c["proj_bias"])

    def forward(self, x, cos, sin):
        b, n, d = x.shape
        hd = d // self.heads
        q, k, v = (p(x).view(b, n, self.heads, hd).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        pre = n - sin.shape[-2]                                     # CLS + register tokens get no rotation
        q = torch.cat((q[..., :pre, :], q[..., pre:, :] * cos + _rot_half(q[..., pre:, :]) * sin), -2)
        k = torch.cat((k[..., :pre, :], k[..., pre:, :] * cos + _rot_half(k[..., pre:, :]) * sin), -2)
        o = Fn.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5)
        return self.o_proj(o.transpose(1, 2).reshape(b, n, d))


class LayerScale(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.ones(c["hidden_size"]))

    def forward(self, x):
        return x * self.lambda1


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up_proj = nn.Linear(c["hidden_size"], c["intermediate_size"], bias=c["mlp_bias"])
        self.down_proj = nn.Linear(c["intermediate_size"], c["hidden_size"], bias=c["mlp_bias"])

    def forward(self, x):
        return self.down_proj(Fn.gelu(self.up_proj(x)))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c["hidden_size"], eps=c["layer_norm_eps"])
        self.attention = Attention(c)
        self.layer_scale1 = LayerScale(c)
        self.norm2 = nn.LayerNorm(c["hidden_size"], eps=c["layer_norm_eps"])
        self.mlp = MLP(c)
        self.layer_scale2 = LayerScale(c)

    def forward(self, x, cos, sin):
        x = self.layer_scale1(self.attention(self.norm1(x), cos, sin)) + x
        return self.layer_scale2(self.mlp(self.norm2(x))) + x


class DINOv3ViT(nn.Module):
    def __init__(self, c):
        super().__init__()
        if c.get("use_gated_mlp") or c.get("hidden_act", "gelu") != "gelu":
            raise ValueError("only the plain-GELU-MLP DINOv3 ViT is supported")
        self.num_register_tokens = c["num_register_tokens"]
        self.embeddings = Embeddings(c)
        self.rope_embeddings = Rope(c)
        self.layer = nn.ModuleList([Layer(c) for _ in range(c["num_hidden_layers"])])
        self.norm = nn.LayerNorm(c["hidden_size"], eps=c["layer_norm_eps"])

    def forward(self, pixel_values):
        x = pixel_values.to(self.embeddings.patch_embeddings.weight.dtype)
        h = self.embeddings(x)
        cos, sin = self.rope_embeddings(x)
        for blk in self.layer:
            h = blk(h, cos, sin)
        return self.norm(h)


_DT = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "I64": np.int64, "I32": np.int32}


def read_safetensors(path):
    """Minimal reader (8-byte header length, JSON header, raw little-endian data) -> {name: torch.Tensor}."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
        base = 8 + n
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for name, info in head.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        arr = np.frombuffer(raw[base + a: base + b], dtype=_DT[info["dtype"]]).reshape(info["shape"])
        out[name] = torch.from_numpy(arr.copy())
    return out


def load(directory, device="cpu"):
    c = json.load(open(os.path.join(directory, "config.json")))
    m = DINOv3ViT(c)
    sd = read_safetensors(os.path.join(directory, "model.safetensors"))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise ValueError(f"weights do not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return m.to(device).eval()
