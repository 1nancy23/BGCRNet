"""Full-resolution DSCE for the encoder; fixed operators for the loss targets."""

import torch
from torch import nn
from torch.nn import functional as F


class EdgeDetectionModule(nn.Module):
    """Sobel magnitude or absolute Laplacian on a grayscale image."""

    def __init__(self, method="sobel"):
        super().__init__()
        if method not in ("sobel", "laplacian"):
            raise ValueError("Expected 'sobel' or 'laplacian'")
        self.method = method
        self.register_sobel_kernels()
        self.register_laplacian_kernel()
        # Retain these non-trainable buffers for strict checkpoint loading.
        self.register_prewitt_kernels()
        self.register_roberts_kernels()

    def register_sobel_kernels(self):

        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)

        self.register_buffer("sobel_x", sobel_x.unsqueeze(0).unsqueeze(0))
        self.register_buffer("sobel_y", sobel_y.unsqueeze(0).unsqueeze(0))

    def register_laplacian_kernel(self):

        laplacian = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32)
        self.register_buffer("laplacian", laplacian.unsqueeze(0).unsqueeze(0))

    def register_prewitt_kernels(self):

        prewitt_x = torch.tensor([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=torch.float32)
        prewitt_y = torch.tensor([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=torch.float32)

        self.register_buffer("prewitt_x", prewitt_x.unsqueeze(0).unsqueeze(0))
        self.register_buffer("prewitt_y", prewitt_y.unsqueeze(0).unsqueeze(0))

    def register_roberts_kernels(self):

        roberts_x = torch.tensor([[1, 0], [0, -1]], dtype=torch.float32)
        roberts_y = torch.tensor([[0, 1], [-1, 0]], dtype=torch.float32)

        self.register_buffer("roberts_x", roberts_x.unsqueeze(0).unsqueeze(0))
        self.register_buffer("roberts_y", roberts_y.unsqueeze(0).unsqueeze(0))

    def rgb_to_grayscale(self, x):

        weights = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype)
        weights = weights.view(1, 3, 1, 1)
        gray = torch.sum(x * weights, dim=1, keepdim=True)
        return gray

    def sobel_edge_detection(self, x):

        gray = self.rgb_to_grayscale(x)

        edge_x = F.conv2d(gray, self.sobel_x, padding=1)
        edge_y = F.conv2d(gray, self.sobel_y, padding=1)

        edge_magnitude = torch.sqrt(edge_x**2 + edge_y**2)

        return edge_magnitude

    def laplacian_edge_detection(self, x):

        gray = self.rgb_to_grayscale(x)

        edges = F.conv2d(gray, self.laplacian, padding=1)
        edges = torch.abs(edges)

        return edges

    def forward(self, x):
        if self.method == "sobel":
            return self.sobel_edge_detection(x).clamp(0, 1)
        return self.laplacian_edge_detection(x).clamp(0, 1)


def _kernel_mlp(size, inputs):
    """Initialize the MLP to select its first kernel, without tying its learned weights."""
    n = size * size
    first = nn.Linear(inputs * n, 2 * n)
    last = nn.Linear(2 * n, n)
    # GELU(x) - GELU(-x) = x. The second Sobel input is trainable from step one.
    with torch.no_grad():
        eye = torch.eye(n)
        first.weight.zero_()
        first.weight[:, :n].copy_(torch.cat((eye, -eye)))
        first.bias.zero_()
        last.weight.copy_(torch.cat((eye, -eye), dim=1))
        last.bias.zero_()
    return nn.Sequential(first, nn.GELU(), last)


def _lift(width):
    return nn.Sequential(nn.Conv2d(1, width, 1), nn.GELU(), nn.Conv2d(width, width, 1))


class DSCE(nn.Module):
    """Learn shared derivative kernels and return the full-resolution structural cue."""

    def __init__(self, size=3, sigma=1.0, width=8):
        super().__init__()
        if size < 3 or size % 2 == 0 or sigma <= 0:
            raise ValueError("Expected an odd kernel size >= 3 and sigma > 0.")
        axis = torch.arange(size, dtype=torch.float64) - size // 2
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        radius = (x.square() + y.square()) / (2 * sigma**2)
        gaussian = torch.exp(-radius)
        lap = -(1 - radius) * gaussian / (torch.pi * sigma**4)
        kernels = torch.stack((lap, -x * gaussian / sigma**2, -y * gaussian / sigma**2))
        kernels -= kernels.mean(dim=(-1, -2), keepdim=True)
        self.register_buffer("initial_kernels", kernels.float())
        self.register_buffer("luma", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))
        self.lap_mlp = _kernel_mlp(size, 1)
        self.sobel_mlp = _kernel_mlp(size, 2)
        self.lap_projection = _lift(width)
        self.sobel_projection = _lift(width)
        self.reduce = nn.Conv3d(width, 1, (2, 1, 1))
        self.select = nn.Conv2d(1, 1, 3, padding=1)
        self.residual_logits = nn.Parameter(torch.zeros(2))

    def predicted_kernels(self):
        lap, sx, sy = self.initial_kernels.flatten(1)
        ordered = torch.stack((torch.cat((sx, sy)), torch.cat((sy, sx))))
        kernels = torch.cat((self.lap_mlp(lap[None]), self.sobel_mlp(ordered)))
        return kernels.view_as(self.initial_kernels).unsqueeze(1)

    def forward(self, image):
        # The residual divides by the response variance, not its square root.
        with torch.autocast(device_type=image.device.type, enabled=False):
            gray = (image.float() * self.luma).sum(1, keepdim=True)
            kernels = self.predicted_kernels()
            responses = F.conv2d(gray, kernels, padding=kernels.size(-1) // 2)
            lap = responses[:, :1]
            sobel = torch.linalg.vector_norm(responses[:, 1:], dim=1, keepdim=True)
            pair = torch.cat((lap, sobel), dim=1)
            var, mean = torch.var_mean(pair, dim=(-1, -2), correction=0, keepdim=True)
            weights = 0.2 * self.residual_logits.sigmoid().view(1, 2, 1, 1)
            residual = (weights * (pair - mean) / (var + 1e-6)).sum(1, keepdim=True)

        volume = torch.stack((self.lap_projection(lap), self.sobel_projection(sobel)), dim=2)
        reduced = F.relu(self.reduce(volume).squeeze(2))
        selected = reduced * self.select(reduced).sigmoid()
        return selected + residual


def build_edge_extractor(dlrsd_v4=False):
    return DSCE(width=4 if dlrsd_v4 else 8)
