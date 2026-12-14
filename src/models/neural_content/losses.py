from __future__ import annotations

import torch
import torch.nn.functional as F


def listwise_loss(scores, labels, mask):
    scores = scores.float()
    labels = labels.float() * mask
    positives = labels.sum(-1)
    valid_rows = (positives > 0) & mask.any(-1)
    safe_scores = scores.masked_fill(~mask, -1e9)
    logprob = F.log_softmax(safe_scores, dim=-1)
    losses = -(labels / positives.clamp_min(1).unsqueeze(-1) * logprob).sum(-1)
    return (losses * valid_rows).sum() / valid_rows.sum().clamp_min(1)


def _lambdarank_loss_reference(scores, labels, mask, k=10):
    scores = scores.float()
    total = scores.sum() * 0
    count = 0
    for score, label, valid in zip(scores, labels, mask, strict=False):
        score, label = score[valid], label[valid]
        pos, neg = torch.where(label > 0)[0], torch.where(label == 0)[0]
        if not len(pos) or not len(neg):
            continue
        with torch.no_grad():
            order = torch.argsort(score, descending=True, stable=True)
            ranks = torch.empty_like(order)
            ranks[order] = torch.arange(len(order), device=order.device)
            discounts = 1 / torch.log2(ranks.float() + 2)
            discounts = discounts * (ranks < k)
            idcg = (
                1 / torch.log2(torch.arange(min(k, len(pos)), device=score.device).float() + 2)
            ).sum()
            delta = torch.abs(discounts[pos, None] - discounts[neg][None, :]) / idcg.clamp_min(
                1e-12
            )
        total = total + (delta * F.softplus(-(score[pos, None] - score[neg][None, :]))).sum() / max(
            len(pos) * len(neg), 1
        )
        count += 1
    return total / max(count, 1)


def lambdarank_loss(scores, labels, mask, k=10):
    """Same impression-normalized objective, batched without Python/GPU row syncs."""
    scores = scores.float()
    mask = mask.bool()
    positive, negative = (labels > 0) & mask, (labels == 0) & mask
    counts = positive.sum(-1), negative.sum(-1)
    eligible = (counts[0] > 0) & (counts[1] > 0)
    with torch.no_grad():
        order = torch.argsort(scores.masked_fill(~mask, -torch.inf), descending=True, stable=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(
            1, order, torch.arange(scores.shape[1], device=scores.device).expand_as(order)
        )
        discount = 1 / torch.log2(ranks.float() + 2)
        discount = discount * (ranks < k)
        ideal_positions = torch.arange(min(k, scores.shape[1]), device=scores.device)
        idcg = (
            (ideal_positions[None] < counts[0][:, None]) / torch.log2(ideal_positions.float() + 2)
        ).sum(-1)
        delta = (discount[:, :, None] - discount[:, None, :]).abs() / idcg[:, None, None].clamp_min(
            1e-12
        )
    pairs = positive[:, :, None] & negative[:, None, :]
    penalty = F.softplus(-(scores[:, :, None] - scores[:, None, :]))
    loss = (delta * penalty * pairs).sum((-1, -2)) / (counts[0] * counts[1]).clamp_min(1)
    return (loss * eligible).sum() / eligible.sum().clamp_min(1)


def combined_loss(output, batch, lambda_rank=0.0, lambda_div=0.0, listwise_weight=1.0):
    lw = listwise_loss(output["scores"], batch["labels"], batch["candidate_mask"])
    lr = (
        lambdarank_loss(output["scores"], batch["labels"], batch["candidate_mask"])
        if lambda_rank
        else lw * 0
    )
    diversity = output["diversity_loss"]
    return listwise_weight * lw + lambda_rank * lr + lambda_div * diversity, {
        "listwise_loss": lw,
        "lambdarank_loss": lr,
        "diversity_loss": diversity,
    }
