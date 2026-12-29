"""Differentiable MSeK loss for multiclass segmentation."""

import torch
import torch.nn.functional as F

__all__ = ["SoftMSeKLoss", "soft_msek"]


def soft_msek(tp, pred, counts):
    # Sufficient statistics of Q[i,j] = sum_p P_i(p) * Y_j(p).
    # The original SeK convention excludes Q[0,0] from agreement.
    # Remove it from both marginals too, so chance agreement is well defined.
    rows = torch.cat([(pred[:1] - tp[:1]).clamp_min(0), pred[1:]]).double()
    cols = torch.cat([(counts[:1] - tp[:1]).clamp_min(0), counts[1:]]).double()
    n = cols.sum()
    hit = tp[1:].double().sum()
    missed = (n - hit).clamp_min(0.0)
    expected_misses = (n - (rows * cols).sum() / n.clamp_min(1.0e-12)).clamp_min(0.0)
    # One pixel of smoothing handles empty or single-class perfect batches.
    kappa = 1.0 - missed / (expected_misses + 1.0)
    # -log(SeK) = (1 - IoU2) - log(kappa). Continue -log with its
    # tangent below 0.2 to avoid both infinite and dead gradients.
    cut = 0.2
    log_term = -kappa.clamp_min(cut).log() + (cut - kappa).clamp_min(0.0) / cut
    return (missed / (n + 1.0) + log_term).to(tp.dtype)


def _global_sum(x):
    if torch.distributed.is_initialized():
        from torch.distributed.nn.functional import all_reduce

        return all_reduce(x)
    return x


def _statistics(logits, target):
    probs = logits.float().softmax(1)
    one_hot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    axes = (0, 2, 3)
    return (probs * one_hot).sum(axes), probs.sum(axes), one_hot.sum(axes)


class SoftMSeKLoss(torch.nn.Module):
    """Background index 0; pool sufficient statistics over the global batch."""

    def forward(self, logits, target):
        tp, pred, counts = _statistics(logits, target)
        return soft_msek(*_global_sum(torch.cat([tp, pred, counts])).chunk(3))
