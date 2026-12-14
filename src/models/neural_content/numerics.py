"""Sensitive reductions stay FP32 even inside a surrounding FP16 autocast."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def fp32_matmul(left, right):
    with torch.autocast(device_type=left.device.type, enabled=False):
        return left.float() @ right.float()


def safe_normalize(value, dim=-1, eps=1e-4):
    with torch.autocast(device_type=value.device.type, enabled=False):
        return F.normalize(value.float(), dim=dim, eps=eps)


def safe_cosine(left, right):
    return (safe_normalize(left) * safe_normalize(right)).sum(-1)


def masked_similarity_summary(similarities, valid):
    values = similarities.float()
    valid = valid.bool()
    mean = values.masked_fill(~valid[:, None, :], 0).sum(-1) / valid.sum(
        -1, keepdim=True
    ).clamp_min(1)
    maximum = values.masked_fill(~valid[:, None, :], torch.finfo(torch.float32).min).max(-1).values
    return mean, torch.where(valid.any(-1, keepdim=True), maximum, 0.0)
