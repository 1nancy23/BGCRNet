"""Standalone losses for the BGCR-Net archives.

SeKLoss: original discrete implementation for comparison.
SoftMSeKLoss: differentiable global statistic used by the private joint run.
joint_loss: training objective for the private msek_1.50 checkpoint, with
optional additional Smooth L1 for the later edge-supervised variant.
DLRSD V4 uses a different training criterion (weighted CE and consistency).
"""

import torch
import torch.nn.functional as F


class SeKLoss(torch.nn.Module):
    """Historical argmax SeK. Non-differentiable; not the joint training objective."""

    def __init__(self, num_classes=9, eps=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.eps = eps

    def forward(self, logits, targets):
        """
        logits: (N, C, H, W) raw output scores
        targets: (N, H, W) ground-truth labels, int64 in [0, num_classes-1]
        """

        _N, C, _H, _W = logits.shape
        assert C == self.num_classes, f"Expected {self.num_classes} classes, got {C}"

        # 计算softmax概率
        probs = F.softmax(logits, dim=1)  # (N,C,H,W)

        # 预测类别
        preds = torch.argmax(probs, dim=1)  # (N,H,W)

        # 计算混淆矩阵 Q: shape (C, C)
        # Q[i, j]: predicted class i, true class j 的像素数
        Q = torch.zeros((C, C), device=logits.device, dtype=torch.float32)

        # 将预测和标签展平
        preds_flat = preds.view(-1)
        targets_flat = targets.view(-1)

        for i in range(C):
            for j in range(C):
                mask = (preds_flat == i) & (targets_flat == j)
                Q[i, j] = mask.sum()

        # 提取 q11（类别0的对角），以及其他元素
        q11 = Q[0, 0]
        total = Q.sum()

        # 避免类别不平衡影响，排除无变化类0
        denom = total - q11 + self.eps

        # 计算 rho_hat = sum_{i=1}^{C-1} q_{ii} / denom
        rho_hat = Q[1:, 1:].diagonal().sum() / denom

        # 计算 eta_hat = sum_{j=0}^{C-1} (sum_{i=0}^{C-1} q_{ij})(sum_{i=0}^{C-1} q_{ji}) / denom^2
        col_sum = Q.sum(dim=0)  # 真值每类像素数
        row_sum = Q.sum(dim=1)  # 预测每类像素数
        eta_hat = ((col_sum * row_sum).sum()) / (denom * denom)

        # 计算 IoU_2, 为“变化类”即类别1~C-1的交并比平均，这里近似用整体变化类IoU
        # 对于二分类IoU2计算，形如 Eq (12):
        # IoU2 = q22/(sum of predicted and GT for class 2 - q22),
        # 但多类时，论文中定义类似，简化为：（这里基于无变化类排除）
        intersection = Q[1:, 1:].diagonal().sum()
        union = denom  # 按论文公式，即总变化像素 - 无变化像素
        IoU2 = intersection / (union + self.eps)

        # SeK 公式
        # SeK = exp(IoU2 - 1) * (rho_hat - eta_hat) / (1 - eta_hat)
        numerator = rho_hat - eta_hat
        denominator = 1 - eta_hat + self.eps
        SeK = torch.exp(IoU2 - 1) * (numerator / denominator)

        # 处理负值（极端情况）
        SeK = torch.clamp(SeK, min=0.0)

        # 损失: -log(SeK + eps)
        loss = -torch.log(SeK + self.eps)

        return loss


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
    return (probs * one_hot).sum(axes), probs.sum(axes), one_hot.sum(axes), one_hot


class SoftMSeKLoss(torch.nn.Module):
    """Background index 0; pool sufficient statistics over the global batch."""

    def forward(self, logits, target):
        tp, pred, counts, _ = _statistics(logits, target)
        return soft_msek(*_global_sum(torch.cat([tp, pred, counts])).chunk(3))


def joint_loss(logits, details, target, class_weights, *, supervise_edges=False):
    """Return (loss, terms) using BGCRNet's output dictionary.

    Pass the per-class weights used by the corresponding run. Enable the
    optional edge term only for the subsequent edge-supervised experiment.
    """
    tp, pred, counts, one_hot = _statistics(logits, target)
    ce = F.cross_entropy(
        logits.float(),
        target,
        weight=class_weights.to(logits.device, torch.float32),
        reduction="none",
    )
    focal = (((1.0 - torch.exp(-ce)) ** 2) * ce).sum()
    presence = F.binary_cross_entropy_with_logits(
        details["residual_projection"].float(), one_hot.amax((2, 3)), reduction="sum"
    )
    sums = _global_sum(torch.cat([tp, pred, counts, torch.stack([focal, presence])]))
    tp, pred, counts = sums[:-2].chunk(3)
    pixels = counts.sum()
    dice = 1.0 - ((2 * tp + 1) / (pred + counts + 1)).mean()
    iou = 1.0 - ((tp + 1) / (pred + counts - tp + 1)).mean()
    focal = sums[-2] / pixels
    presence = sums[-1] / (pixels / (target.size(-1) * target.size(-2)) * logits.size(1))
    msek = soft_msek(tp, pred, counts)
    loss = 1.5 * msek + 0.5 * (dice + iou + focal) + 0.1 * presence
    terms = {"msek": msek, "dice": dice, "iou": iou, "focal": focal, "presence": presence}
    if supervise_edges:
        if __package__:
            from .Edge_detection import EdgeDetectionModule
        else:
            from Edge_detection import EdgeDetectionModule
        with torch.autocast(logits.device.type, enabled=False):
            detector = EdgeDetectionModule("sobel").to(target.device)
            sobel = detector(target[:, None].float().expand(-1, 3, -1, -1))
            label = (F.avg_pool2d(sobel, 4, 4) > 0).float()
            value = F.smooth_l1_loss(details["edge_cue"].float(), label, reduction="sum")
            value, count = _global_sum(torch.stack([value, value.new_tensor(label.numel())]))
            terms["edge"] = value / count
            loss = loss + terms["edge"]
    return loss, terms
