"""Differentiable Gaussian-splat 2D rasterizer. Verbatim from legacy v1."""
import torch
import torch.nn as nn


class Voxelizer2DScatter(nn.Module):
    """
    Differentiable 2D Gaussian "splat" rasterizer for a small number of points.
    Creates a (B,1,D,D) density map by scattering a small Gaussian kernel around each point.
    """
    def __init__(self, grid_size=128, sigma_px=1.5, kernel_size=7, jitter=0.0):
        super().__init__()
        assert kernel_size % 2 == 1
        self.D = int(grid_size)
        self.sigma_px = float(sigma_px)
        self.kernel_size = int(kernel_size)
        self.jitter = float(jitter)

        r = self.kernel_size // 2
        yy, xx = torch.meshgrid(
            torch.arange(-r, r + 1),
            torch.arange(-r, r + 1),
            indexing="ij",
        )
        d2 = (xx.float() ** 2 + yy.float() ** 2)
        k = torch.exp(-0.5 * d2 / max(self.sigma_px ** 2, 1e-9))
        k = k / (k.sum() + 1e-12)
        self.register_buffer("kernel", k)

        offsets = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)  # (K,2) = (dy,dx)
        self.register_buffer("offsets", offsets.long())

    def world_to_pixel(self, pts_xy, box_min, box_max):
        mn = box_min.view(1, 1, 2)
        mx = box_max.view(1, 1, 2)
        scale = (self.D - 1) / (mx - mn + 1e-12)
        return (pts_xy - mn) * scale

    def forward(self, pts_xy, box_min, box_max):
        if self.jitter > 0 and self.training:
            pts_xy = pts_xy + torch.randn_like(pts_xy) * self.jitter

        B, N, _ = pts_xy.shape
        D = self.D
        device = pts_xy.device

        uv = self.world_to_pixel(pts_xy, box_min, box_max)
        ui = torch.round(uv[..., 0]).long()
        vi = torch.round(uv[..., 1]).long()

        offs = self.offsets.to(device)
        w = self.kernel.reshape(-1).to(device)

        dens = torch.zeros((B, 1, D, D), device=device, dtype=torch.float32)

        for p in range(N):
            cx = ui[:, p]
            cy = vi[:, p]

            px = cx[:, None] + offs[None, :, 1]
            py = cy[:, None] + offs[None, :, 0]

            mask = (px >= 0) & (px < D) & (py >= 0) & (py < D)
            idx = (py * D + px).clamp(0, D * D - 1)
            val = (w[None, :].expand(B, -1) * mask.float())

            dens_view = dens[:, 0].view(B, -1)
            dens_view.scatter_add_(dim=1, index=idx, src=val)

        return torch.tanh(dens)
