"""Unified Multitask 3D BEV Sensor-Fusion Network (Camera + 3D LiDAR + 4D Radar).

Designed for strict apples-to-apples ablations across 5 swappable modes using the exact
same BEV FPN backbone, FlashOcc 3D Occupancy head, CenterPoint 3D Detection head, and loss:

1. ``camera_only``: Multi-view CNN + Simple-BEV geometric ``grid_sample`` lifting.
2. ``lidar_only``: PointPillars-style 2D pillar encoder.
3. ``radar_only``: Doppler-aware dilated pillar encoder (bridges radar sparsity).
4. ``naive_fusion``: Classic BEVFusion-style channel concatenation (fixed equal trust).
5. ``gated_fusion``: **Radar-Guided LiDAR Dust Denoising** (inspired by *L4DR*) +
   **Spatial Per-Cell Cross-Modal Reliability Gating** (inspired by *RAF*), returning
   interpretable ``(B, 3, 64, 64)`` modality weights ``[w_cam, w_lidar, w_radar]``.

All layers use static-shape PyTorch ops (``Conv2d``, ``BatchNorm2d``, ``SiLU``,
``grid_sample``, ``interpolate``) for clean, zero-custom-op **ONNX / TensorRT FP16** export.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.env.sensors import (
    BEVGridSpec,
    CLASS_GREY_ROCK,
    CLASS_GROUND,
    CLASS_LEFT_HOPPER,
    CLASS_LOADER,
    CLASS_RED_ORE,
    CLASS_RIGHT_HOPPER,
    DETECTION_SEMANTIC_IDS,
    NUM_SEMANTIC_CLASSES,
)
from src.perception.pillarizer import LIDAR_PILLAR_CHANNELS, RADAR_PILLAR_CHANNELS

FUSION_MODES: Tuple[str, ...] = (
    "camera_only",
    "lidar_only",
    "radar_only",
    "naive_fusion",
    "gated_fusion",
)

NUM_DETECTION_CLASSES = 5  # grey_rock_pile, red_ore_pile, left_hopper, right_hopper, bucket


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU block (TensorRT-fusable)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResBlock2D(nn.Module):
    """Lightweight residual 2D conv block."""

    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class CameraBEVEncoder(nn.Module):
    """Shared lightweight image stem + exact pinhole 3D-to-2D Simple-BEV lifting.

    Projects 3D voxel centers (8 vertical planes x 64 x 64) into ``cabin_cam`` (and
    optionally ``overhead_cam`` when ``ego_camera_only=False``) feature maps via
    ``F.grid_sample``, and compresses vertical planes into a ``(B, bev_ch, 64, 64)`` BEV tensor.
    """

    def __init__(
        self,
        feat_ch: int = 32,
        bev_ch: int = 64,
        n_z_planes: int = 8,
        ego_camera_only: bool = True,
    ) -> None:
        super().__init__()
        self.feat_ch = feat_ch
        self.n_z_planes = n_z_planes
        self.ego_camera_only = bool(ego_camera_only)
        # Downsample 256x256 -> 64x64 (stride 4) while preserving fine rock color/edges
        self.stem = nn.Sequential(
            ConvBNAct(3, 24, kernel_size=5, stride=2, padding=2),   # 128x128
            ConvBNAct(24, feat_ch, kernel_size=3, stride=2, padding=1),  # 64x64
            ResBlock2D(feat_ch),
            ResBlock2D(feat_ch),
        )
        # Compress lifted (feat_ch * n_z_planes) + mean visibility mask -> bev_ch
        self.z_compress = nn.Sequential(
            ConvBNAct(feat_ch * n_z_planes + 1, bev_ch, kernel_size=1, padding=0),
            ResBlock2D(bev_ch),
        )

    def _lift_single_view(
        self,
        img_feat: torch.Tensor,
        proj_grid: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Lift ``(B, C, Hf, Wf)`` into ``(B, C * Zs, H, W)`` via ``grid_sample``."""
        b, c, _, _ = img_feat.shape
        zs, h, w, _ = proj_grid.shape[1:]
        # Reshape (B, Zs, H, W, 2) -> (B, Zs*H, W, 2) for a single batched 2D grid_sample call
        grid_2d = proj_grid.reshape(b, zs * h, w, 2)
        sampled = F.grid_sample(
            img_feat,
            grid_2d,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )  # (B, C, Zs*H, W)
        sampled = sampled.reshape(b, c, zs, h, w)
        mask = valid_mask.unsqueeze(1)  # (B, 1, Zs, H, W)
        return sampled * mask, mask

    def forward(
        self,
        overhead_rgb: torch.Tensor,
        cabin_rgb: torch.Tensor,
        overhead_grid: torch.Tensor,
        overhead_valid: torch.Tensor,
        cabin_grid: torch.Tensor,
        cabin_valid: torch.Tensor,
    ) -> torch.Tensor:
        if self.ego_camera_only:
            # Skip overhead_rgb completely so zeroed tensors never poison stem BatchNorm stats!
            f_cab = self.stem(cabin_rgb)
            v_fused, m_cab = self._lift_single_view(f_cab, cabin_grid, cabin_valid)
            vis_ratio = m_cab.mean(dim=2)  # (B, 1, H, W)
        else:
            f_over = self.stem(overhead_rgb)
            f_cab = self.stem(cabin_rgb)

            v_over, m_over = self._lift_single_view(f_over, overhead_grid, overhead_valid)
            v_cab, m_cab = self._lift_single_view(f_cab, cabin_grid, cabin_valid)

            denom = torch.clamp(m_over + m_cab, min=1.0)
            v_fused = (v_over + v_cab) / denom  # (B, C, Zs, H, W)
            vis_ratio = torch.clamp((m_over + m_cab) * 0.5, 0.0, 1.0).mean(dim=2)  # (B, 1, H, W)

        b, c, zs, h, w = v_fused.shape
        bev_in = torch.cat([v_fused.reshape(b, c * zs, h, w), vis_ratio], dim=1)
        return self.z_compress(bev_in)


class PillarBEVEncoder(nn.Module):
    """PointPillars-style 2D encoder for LiDAR or dilated 4D Radar pillar tensors."""

    def __init__(self, in_ch: int, bev_ch: int = 64, dilated: bool = False) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvBNAct(in_ch, 48, kernel_size=3, padding=1),
            ResBlock2D(48, dilation=2 if dilated else 1),
            ConvBNAct(48, bev_ch, kernel_size=3, padding=1),
            ResBlock2D(bev_ch, dilation=2 if dilated else 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReliabilityGatedFusion(nn.Module):
    """Radar-guided LiDAR dust denoising (L4DR) + Spatial Reliability Gating (RAF).

    1. **Radar-Guided LiDAR Denoising:** Uses 4D Radar BEV context to modulate/suppress
       mid-air LiDAR dust backscatter clutter while preserving real solid geometry.
    2. **Independent Sigmoid Cross-Modal Reliability Gating:** Predicts per-cell independent
       sensor gates ``g = sigmoid(spatial_logits + global_logits)`` in ``(0, 1)^3`` using both
       BEV features AND pre-BatchNorm raw camera exposure/contrast statistics ``(mean, std)``
       so darkness and flat dust haze are directly observable before encoder BN normalizes them.
       Returns normalized simplex weights ``weights = g / sum(g)`` in ``(B, 3, 64, 64)``.
    """

    def __init__(self, bev_ch: int = 64) -> None:
        super().__init__()
        # Radar-guided denoising gate on LiDAR features
        self.lidar_denoise = nn.Sequential(
            ConvBNAct(bev_ch * 2, bev_ch, kernel_size=3, padding=1),
            nn.Conv2d(bev_ch, bev_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        # Global context branch: pooled BEV features (3 * bev_ch) + pre-BN camera stats (6-D)
        self.global_ctx = nn.Sequential(
            nn.Conv2d(bev_ch * 3 + 6, bev_ch, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(bev_ch, 3, kernel_size=1),
        )
        # Spatial per-cell reliability head
        self.spatial_gate = nn.Sequential(
            ConvBNAct(bev_ch * 3, bev_ch, kernel_size=3, padding=1),
            nn.Conv2d(bev_ch, 3, kernel_size=1),
        )
        # Reliability-modulated concatenation (strict superset of naive_fusion)
        self.refine = nn.Sequential(
            ConvBNAct(bev_ch * 3, bev_ch, kernel_size=1, padding=0),
            ResBlock2D(bev_ch),
        )

    def forward(
        self,
        f_cam: torch.Tensor,
        f_lidar: torch.Tensor,
        f_radar: torch.Tensor,
        cam_stats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Step 1: Radar-guided LiDAR dust denoising (0.15 floor lets radar suppress dust clutter)
        denoise_mask = self.lidar_denoise(torch.cat([f_lidar, f_radar], dim=1))
        f_lidar_clean = f_lidar * (0.15 + 0.85 * denoise_mask)

        # Step 2: Independent sigmoid gating (dropping LiDAR in dust no longer forces Cam UP!)
        cat_all = torch.cat([f_cam, f_lidar_clean, f_radar], dim=1)
        pooled = F.adaptive_avg_pool2d(cat_all, 1)  # (B, 3*bev_ch, 1, 1)
        g_logits = self.spatial_gate(cat_all) + self.global_ctx(torch.cat([pooled, cam_stats], dim=1))
        gates = torch.sigmoid(g_logits)  # (B, 3, H, W) independent in (0, 1)

        g_cam = gates[:, 0:1]
        g_lidar = gates[:, 1:2]
        g_radar = gates[:, 2:3]

        gated_cat = torch.cat(
            [f_cam * g_cam, f_lidar_clean * g_lidar, f_radar * g_radar],
            dim=1,
        )
        fused = self.refine(gated_cat)
        # Normalized simplex weights for interpretable modality-share reporting
        weights = gates / (gates.sum(dim=1, keepdim=True) + 1e-6)
        return fused, weights, gates


class BEVFPNBackbone(nn.Module):
    """Shared multi-scale UNet/FPN BEV backbone (64 -> 32 -> 16 -> 32 -> 64)."""

    def __init__(self, in_ch: int = 64, out_ch: int = 96) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(ConvBNAct(in_ch, 64), ResBlock2D(64))
        self.enc2 = nn.Sequential(ConvBNAct(64, 96, stride=2), ResBlock2D(96))
        self.enc3 = nn.Sequential(ConvBNAct(96, 128, stride=2), ResBlock2D(128))

        self.up2 = ConvBNAct(128 + 96, 96)
        self.up1 = ConvBNAct(96 + 64, out_ch)
        self.out_block = ResBlock2D(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1 = self.enc1(x)   # 64x64
        c2 = self.enc2(c1)  # 32x32
        c3 = self.enc3(c2)  # 16x16

        u2 = F.interpolate(c3, size=c2.shape[2:], mode="bilinear", align_corners=False)
        u2 = self.up2(torch.cat([u2, c2], dim=1))

        u1 = F.interpolate(u2, size=c1.shape[2:], mode="bilinear", align_corners=False)
        u1 = self.up1(torch.cat([u1, c1], dim=1))
        return self.out_block(u1)


class QuarryBEVFusionNet(nn.Module):
    """Unified multitask BEV 3D perception network with swappable fusion modes.

    Outputs (tuple for clean ONNX/TensorRT export):
        - ``occ_logits``: ``(B, 7, 16, 64, 64)`` 3D semantic occupancy logits (FlashOcc)
        - ``heatmap_logits``: ``(B, 5, 64, 64)`` CenterPoint-style object center logits
        - ``box_reg``: ``(B, 5, 6, 64, 64)`` per-class 3D box regression
          ``[dx_cell, dy_cell, cz_norm, log_dx, log_dy, log_dz]``
        - ``reliability``: ``(B, 3, 64, 64)`` modality trust map ``[cam, lidar, radar]``
    """

    def __init__(
        self,
        mode: str = "gated_fusion",
        bev_ch: int = 64,
        backbone_ch: int = 96,
        nz: int = 16,
        num_occ_classes: int = NUM_SEMANTIC_CLASSES,
        num_det_classes: int = NUM_DETECTION_CLASSES,
        n_cam_z_planes: int = 8,
        ego_camera_only: bool = True,
        modality_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if mode not in FUSION_MODES:
            raise ValueError(f"Unsupported mode={mode!r}. Expected one of {FUSION_MODES}.")
        self.mode = mode
        self.bev_ch = bev_ch
        self.nz = nz
        self.num_occ_classes = num_occ_classes
        self.num_det_classes = num_det_classes
        self.ego_camera_only = bool(ego_camera_only)
        self.modality_dropout = float(modality_dropout)

        self.use_camera = mode in ("camera_only", "naive_fusion", "gated_fusion")
        self.use_lidar = mode in ("lidar_only", "naive_fusion", "gated_fusion")
        self.use_radar = mode in ("radar_only", "naive_fusion", "gated_fusion")

        if self.use_camera:
            self.cam_encoder = CameraBEVEncoder(
                feat_ch=32,
                bev_ch=bev_ch,
                n_z_planes=n_cam_z_planes,
                ego_camera_only=self.ego_camera_only,
            )
        if self.use_lidar:
            self.lidar_encoder = PillarBEVEncoder(LIDAR_PILLAR_CHANNELS, bev_ch=bev_ch, dilated=False)
        if self.use_radar:
            self.radar_encoder = PillarBEVEncoder(RADAR_PILLAR_CHANNELS, bev_ch=bev_ch, dilated=True)

        if mode == "naive_fusion":
            self.naive_fuse = nn.Sequential(
                ConvBNAct(bev_ch * 3, bev_ch, kernel_size=1, padding=0),
                ResBlock2D(bev_ch),
            )
        elif mode == "gated_fusion":
            self.gated_fuse = ReliabilityGatedFusion(bev_ch=bev_ch)

        # Shared BEV FPN backbone (identical across all 5 ablation modes!)
        self.backbone = BEVFPNBackbone(in_ch=bev_ch, out_ch=backbone_ch)

        # Head 1: FlashOcc-style 3D Semantic Occupancy (2D BEV -> (C * Z, H, W) -> (C, Z, H, W))
        self.occ_head = nn.Sequential(
            ConvBNAct(backbone_ch, backbone_ch, kernel_size=3, padding=1),
            nn.Conv2d(backbone_ch, num_occ_classes * nz, kernel_size=1),
        )

        # Head 2: CenterPoint-style BEV 3D Object Detection
        self.det_shared = ConvBNAct(backbone_ch, 64, kernel_size=3, padding=1)
        self.heatmap_head = nn.Conv2d(64, num_det_classes, kernel_size=1)
        # Initialize heatmap bias to -2.19 (sigmoid ~ 0.1) per CenterNet/CenterPoint standard
        nn.init.constant_(self.heatmap_head.bias, -2.19)
        self.box_head = nn.Conv2d(64, num_det_classes * 6, kernel_size=1)

    def extract_bev_features(
        self,
        overhead_rgb: torch.Tensor,
        cabin_rgb: torch.Tensor,
        overhead_grid: torch.Tensor,
        overhead_valid: torch.Tensor,
        cabin_grid: torch.Tensor,
        cabin_valid: torch.Tensor,
        lidar_bev: torch.Tensor,
        radar_bev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run full multi-sensor BEV fusion and return ``(bev_feat, occ_logits, hm_logits, box_reg, rel)``.

        ``bev_feat`` has shape ``(B, 96, 64, 64)`` and ``rel`` has shape ``(B, 3, 64, 64)``
        (Gate-1 per-cell sensor reliability weights for camera, LiDAR, and 4D radar).
        """
        b, _, h, w = lidar_bev.shape
        device = lidar_bev.device
        dtype = lidar_bev.dtype

        if self.mode == "camera_only":
            f_bev_in = self.cam_encoder(
                overhead_rgb, cabin_rgb, overhead_grid, overhead_valid, cabin_grid, cabin_valid
            )
            rel = torch.zeros((b, 3, h, w), device=device, dtype=dtype)
            rel[:, 0] = 1.0
        elif self.mode == "lidar_only":
            f_bev_in = self.lidar_encoder(lidar_bev)
            rel = torch.zeros((b, 3, h, w), device=device, dtype=dtype)
            rel[:, 1] = 1.0
        elif self.mode == "radar_only":
            f_bev_in = self.radar_encoder(radar_bev)
            rel = torch.zeros((b, 3, h, w), device=device, dtype=dtype)
            rel[:, 2] = 1.0
        else:
            f_cam = self.cam_encoder(
                overhead_rgb, cabin_rgb, overhead_grid, overhead_valid, cabin_grid, cabin_valid
            )
            f_lidar = self.lidar_encoder(lidar_bev)
            f_radar = self.radar_encoder(radar_bev)

            # Pre-BatchNorm raw camera exposure & contrast summary (B, 6, 1, 1) — static ONNX ops
            cam_mean = cabin_rgb.mean(dim=(2, 3), keepdim=True)
            cam_std = torch.sqrt(
                ((cabin_rgb - cam_mean) ** 2).mean(dim=(2, 3), keepdim=True) + 1e-5
            )
            cam_stats = torch.cat([cam_mean, cam_std], dim=1).to(dtype)

            # Feature-level per-sample modality dropout (runs AFTER encoder BatchNorms,
            # only during training -> zero BN stat contamination & 100% static ONNX graph!)
            drop_mask_3: Optional[torch.Tensor] = None
            if self.training and self.modality_dropout > 0.0:
                drop_event = torch.rand(b, device=device) < self.modality_dropout
                drop_mod = torch.randint(0, 3, (b,), device=device)
                is_cam_drop = drop_event & (drop_mod == 0)
                is_lid_drop = drop_event & (drop_mod == 1)
                is_rad_drop = drop_event & (drop_mod == 2)
                m_cam = (~is_cam_drop).to(dtype).view(b, 1, 1, 1)
                m_lid = (~is_lid_drop).to(dtype).view(b, 1, 1, 1)
                m_rad = (~is_rad_drop).to(dtype).view(b, 1, 1, 1)
                f_cam = f_cam * m_cam
                f_lidar = f_lidar * m_lid
                f_radar = f_radar * m_rad
                cam_stats = cam_stats * m_cam
                drop_mask_3 = torch.stack([is_cam_drop, is_lid_drop, is_rad_drop], dim=1)  # (B, 3)

            self._last_drop_gate_loss: Optional[torch.Tensor] = None
            if self.mode == "naive_fusion":
                f_bev_in = self.naive_fuse(torch.cat([f_cam, f_lidar, f_radar], dim=1))
                rel = torch.full((b, 3, h, w), 1.0 / 3.0, device=device, dtype=dtype)
            else:
                f_bev_in, rel, raw_gates = self.gated_fuse(f_cam, f_lidar, f_radar, cam_stats)
                # Self-supervised dropout gate loss (zero weather labels!):
                # when sensor m is dropped, teach the gate to shut g_m -> 0
                if drop_mask_3 is not None and bool(drop_mask_3.any()):
                    mean_g = raw_gates.float().mean(dim=(2, 3))  # (B, 3)
                    self._last_drop_gate_loss = mean_g[drop_mask_3].mean()

        bev_feat = self.backbone(f_bev_in)

        # FlashOcc reshape: (B, C * Z, H, W) -> (B, C, Z, H, W)
        occ_raw = self.occ_head(bev_feat)
        occ_logits = occ_raw.reshape(b, self.num_occ_classes, self.nz, h, w)

        # CenterPoint detection heads
        det_feat = self.det_shared(bev_feat)
        heatmap_logits = self.heatmap_head(det_feat)  # (B, 5, H, W)
        box_reg = self.box_head(det_feat).reshape(b, self.num_det_classes, 6, h, w)

        return bev_feat, occ_logits, heatmap_logits, box_reg, rel

    def forward(
        self,
        overhead_rgb: torch.Tensor,
        cabin_rgb: torch.Tensor,
        overhead_grid: torch.Tensor,
        overhead_valid: torch.Tensor,
        cabin_grid: torch.Tensor,
        cabin_valid: torch.Tensor,
        lidar_bev: torch.Tensor,
        radar_bev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, occ_logits, heatmap_logits, box_reg, rel = self.extract_bev_features(
            overhead_rgb,
            cabin_rgb,
            overhead_grid,
            overhead_valid,
            cabin_grid,
            cabin_valid,
            lidar_bev,
            radar_bev,
        )
        return occ_logits, heatmap_logits, box_reg, rel


# ----------------------------------------------------------------------
# CenterPoint Target Builder, Multitask Loss, Decoding & Metrics
# ----------------------------------------------------------------------
def build_detection_targets(
    boxes_3d: np.ndarray,
    grid: BEVGridSpec,
    sigma_cells: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build CenterPoint Gaussian heatmaps ``(5, H, W)``, regression ``(5, 6, H, W)`` & mask."""
    hm = np.zeros((NUM_DETECTION_CLASSES, grid.ny, grid.nx), dtype=np.float32)
    reg = np.zeros((NUM_DETECTION_CLASSES, 6, grid.ny, grid.nx), dtype=np.float32)
    mask = np.zeros((NUM_DETECTION_CLASSES, grid.ny, grid.nx), dtype=np.float32)

    yy, xx = np.meshgrid(
        np.arange(grid.ny, dtype=np.float32),
        np.arange(grid.nx, dtype=np.float32),
        indexing="ij",
    )

    for c in range(min(NUM_DETECTION_CLASSES, boxes_3d.shape[0])):
        cx, cy, cz, dx, dy, dz = boxes_3d[c, :6]
        fx = (cx - grid.x_min) / grid.dx
        fy = (cy - grid.y_min) / grid.dy
        ix = int(np.clip(np.floor(fx), 0, grid.nx - 1))
        iy = int(np.clip(np.floor(fy), 0, grid.ny - 1))

        dist2 = (xx - fx) ** 2 + (yy - fy) ** 2
        hm[c] = np.exp(-dist2 / (2.0 * sigma_cells * sigma_cells))
        hm[c, iy, ix] = 1.0

        # Sub-cell offset + normalized cz + log sizes
        cz_norm = float(np.clip((cz - grid.z_min) / (grid.z_max - grid.z_min), 0.0, 1.5))
        reg[c, :, iy, ix] = np.array(
            [
                fx - (ix + 0.5),
                fy - (iy + 0.5),
                cz_norm,
                np.log(max(float(dx), 0.05)),
                np.log(max(float(dy), 0.05)),
                np.log(max(float(dz), 0.05)),
            ],
            dtype=np.float32,
        )
        mask[c, iy, ix] = 1.0

    return hm, reg, mask


class MultitaskBEVLoss(nn.Module):
    """Joint 3D Occupancy (Weighted CE + Foreground Dice) + CenterPoint Detection Loss."""

    def __init__(
        self,
        occ_weight: float = 1.0,
        dice_weight: float = 1.0,
        hm_weight: float = 1.5,
        reg_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.occ_weight = occ_weight
        self.dice_weight = dice_weight
        self.hm_weight = hm_weight
        self.reg_weight = reg_weight
        # Strongly up-weight tiny rock piles (only ~25 voxels out of 65,536!)
        class_weights = torch.tensor(
            [0.25, 0.60, 12.0, 12.0, 4.0, 4.0, 3.0], dtype=torch.float32
        )
        self.register_buffer("class_weights", class_weights)

    def _multiclass_dice_loss(
        self, occ_logits: torch.Tensor, occ_target: torch.Tensor
    ) -> torch.Tensor:
        probs = F.softmax(occ_logits, dim=1)  # (B, C, Z, H, W)
        # Compute Dice over foreground classes 2..6 (rocks, hoppers, loader)
        losses = []
        for cls_id in range(2, NUM_SEMANTIC_CLASSES):
            p = probs[:, cls_id]
            t = (occ_target == cls_id).float()
            inter = (p * t).sum(dim=(1, 2, 3))
            denom = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) + 1.0
            losses.append(1.0 - (2.0 * inter + 1.0) / denom)
        return torch.stack(losses, dim=0).mean()

    @staticmethod
    def _centernet_focal_loss(
        hm_logits: torch.Tensor, hm_target: torch.Tensor
    ) -> torch.Tensor:
        # Compute in FP32 log-space: clamp(max=1-1e-4) rounds to 1.0 in FP16/BF16,
        # causing log(1-pred) * 0 = (-inf) * 0 = NaN on confident positive peaks.
        logits = hm_logits.float()
        target = hm_target.float()
        pred = torch.sigmoid(logits)
        pos_mask = (target >= 0.99).float()
        neg_mask = 1.0 - pos_mask
        neg_weights = torch.pow(1.0 - target, 4.0)

        pos_loss = -F.logsigmoid(logits) * torch.pow(1.0 - pred, 2.0) * pos_mask
        neg_loss = -F.logsigmoid(-logits) * torch.pow(pred, 2.0) * neg_weights * neg_mask

        num_pos = torch.clamp(pos_mask.sum(), min=1.0)
        return (pos_loss.sum() + neg_loss.sum()) / num_pos

    def forward(
        self,
        occ_logits: torch.Tensor,
        heatmap_logits: torch.Tensor,
        box_reg: torch.Tensor,
        occ_target: torch.Tensor,
        hm_target: torch.Tensor,
        reg_target: torch.Tensor,
        reg_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        occ_logits = occ_logits.float()
        heatmap_logits = heatmap_logits.float()
        box_reg = box_reg.float()
        ce_loss = F.cross_entropy(occ_logits, occ_target.long(), weight=self.class_weights)
        dice_loss = self._multiclass_dice_loss(occ_logits, occ_target)
        hm_loss = self._centernet_focal_loss(heatmap_logits, hm_target)

        # Masked Smooth-L1 regression at GT center peaks
        m = reg_mask.unsqueeze(2)  # (B, 5, 1, H, W)
        reg_diff = F.smooth_l1_loss(box_reg, reg_target, reduction="none") * m
        reg_loss = reg_diff.sum() / torch.clamp(m.sum() * 6.0, min=1.0)

        total = (
            self.occ_weight * ce_loss
            + self.dice_weight * dice_loss
            + self.hm_weight * hm_loss
            + self.reg_weight * reg_loss
        )
        return {
            "loss": total,
            "ce_loss": ce_loss.detach(),
            "dice_loss": dice_loss.detach(),
            "hm_loss": hm_loss.detach(),
            "reg_loss": reg_loss.detach(),
        }


def decode_bev_predictions(
    occ_logits: np.ndarray,
    heatmap_logits: np.ndarray,
    box_reg: np.ndarray,
    grid: BEVGridSpec,
    reliability: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Decode single-frame numpy outputs from PyTorch or ONNX/TRT into metric 3D predictions."""
    occ_pred = np.argmax(occ_logits, axis=0).astype(np.uint8)  # (16, 64, 64)

    # Soft per-class probabilities for the two target rock classes (enables continuous sub-voxel centroids)
    logits_shift = occ_logits.astype(np.float32) - np.max(occ_logits, axis=0, keepdims=True)
    exp_l = np.exp(np.clip(logits_shift, -30.0, 0.0))
    denom = np.sum(exp_l, axis=0, keepdims=True) + 1e-8
    occ_probs_rock = np.stack(
        [
            (exp_l[CLASS_GREY_ROCK] / denom[0]).astype(np.float32),
            (exp_l[CLASS_RED_ORE] / denom[0]).astype(np.float32),
        ],
        axis=0,
    )  # (2, 16, 64, 64)

    # Top-down BEV semantic projection (same priority convention as GT)
    bev_pred = np.zeros(grid.shape_yx, dtype=np.uint8)
    for cls_id in (
        CLASS_GROUND,
        CLASS_LOADER,
        CLASS_LEFT_HOPPER,
        CLASS_RIGHT_HOPPER,
        CLASS_GREY_ROCK,
        CLASS_RED_ORE,
    ):
        bev_pred[np.any(occ_pred == cls_id, axis=0)] = cls_id

    # Decode top-1 peak per detection class
    probs = 1.0 / (1.0 + np.exp(-np.clip(heatmap_logits, -30.0, 30.0)))  # (5, H, W)
    boxes = np.zeros((NUM_DETECTION_CLASSES, 8), dtype=np.float32)
    scores = np.zeros((NUM_DETECTION_CLASSES,), dtype=np.float32)

    for c in range(NUM_DETECTION_CLASSES):
        flat_idx = int(np.argmax(probs[c]))
        iy, ix = divmod(flat_idx, grid.nx)
        scores[c] = float(probs[c, iy, ix])
        r = box_reg[c, :, iy, ix]
        cx = grid.x_min + (ix + 0.5 + float(np.clip(r[0], -1.0, 1.0))) * grid.dx
        cy = grid.y_min + (iy + 0.5 + float(np.clip(r[1], -1.0, 1.0))) * grid.dy
        cz = grid.z_min + float(np.clip(r[2], 0.0, 1.5)) * (grid.z_max - grid.z_min)
        dx = float(np.exp(np.clip(r[3], -3.0, 0.5)))
        dy = float(np.exp(np.clip(r[4], -3.0, 0.5)))
        dz = float(np.exp(np.clip(r[5], -3.0, 0.5)))
        boxes[c] = np.array(
            [cx, cy, cz, dx, dy, dz, 0.0, float(DETECTION_SEMANTIC_IDS[c])], dtype=np.float32
        )

    out: Dict[str, Any] = {
        "occupancy_3d": occ_pred,
        "occ_probs_rock": occ_probs_rock,
        "bev_semantic": bev_pred,
        "boxes_3d": boxes,
        "scores": scores,
        "centers": boxes[:, :3].copy(),
    }
    if reliability is not None:
        out["reliability_map"] = reliability  # (3, 64, 64)
        out["mean_reliability"] = {
            "camera": float(reliability[0].mean()),
            "lidar": float(reliability[1].mean()),
            "radar": float(reliability[2].mean()),
        }
    return out


class PerceptionMetricsAccumulator:
    """Exact streaming accumulator for 3D Occupancy mIoU and 3D Detection Localization."""

    def __init__(self) -> None:
        self.inter = np.zeros(NUM_SEMANTIC_CLASSES, dtype=np.int64)
        self.union = np.zeros(NUM_SEMANTIC_CLASSES, dtype=np.int64)
        self.loc_errors_m: List[np.ndarray] = []
        self.reliability_sums = np.zeros(3, dtype=np.float64)
        self.n_frames = 0

    def update(
        self,
        occ_pred: np.ndarray,
        occ_gt: np.ndarray,
        boxes_pred: np.ndarray,
        boxes_gt: np.ndarray,
        reliability_map: Optional[np.ndarray] = None,
    ) -> None:
        for c in range(NUM_SEMANTIC_CLASSES):
            p = occ_pred == c
            t = occ_gt == c
            self.inter[c] += int(np.sum(p & t))
            self.union[c] += int(np.sum(p | t))

        err = np.linalg.norm(boxes_pred[:, :3] - boxes_gt[:, :3], axis=1)  # (5,)
        self.loc_errors_m.append(err)
        if reliability_map is not None:
            self.reliability_sums += reliability_map.reshape(3, -1).mean(axis=1)
        self.n_frames += 1

    def compute(self) -> Dict[str, Any]:
        ious = np.where(self.union > 0, self.inter / np.maximum(self.union, 1), 0.0)
        fg_ious = ious[2:]  # grey_rock, red_ore, left_hopper, right_hopper, loader
        rock_ious = ious[2:4]  # grey_rock, red_ore

        all_err = np.stack(self.loc_errors_m, axis=0) if self.loc_errors_m else np.zeros((1, 5))
        mean_err_cm = float(all_err.mean() * 100.0)
        pile_err_cm = float(all_err[:, :2].mean() * 100.0)
        recall_15cm = float((all_err < 0.15).mean() * 100.0)
        pile_recall_15cm = float((all_err[:, :2] < 0.15).mean() * 100.0)

        rel_mean = self.reliability_sums / max(self.n_frames, 1)
        return {
            "n_frames": self.n_frames,
            "occ_miou_all": float(ious.mean() * 100.0),
            "occ_miou_fg": float(fg_ious.mean() * 100.0),
            "occ_miou_rocks": float(rock_ious.mean() * 100.0),
            "per_class_iou": {
                "free": float(ious[0] * 100.0),
                "ground": float(ious[1] * 100.0),
                "grey_rock": float(ious[2] * 100.0),
                "red_ore": float(ious[3] * 100.0),
                "left_hopper": float(ious[4] * 100.0),
                "right_hopper": float(ious[5] * 100.0),
                "loader": float(ious[6] * 100.0),
            },
            "mean_loc_err_cm": mean_err_cm,
            "pile_loc_err_cm": pile_err_cm,
            "det_recall_15cm": recall_15cm,
            "pile_recall_15cm": pile_recall_15cm,
            "mean_reliability": {
                "camera": float(rel_mean[0]),
                "lidar": float(rel_mean[1]),
                "radar": float(rel_mean[2]),
            },
        }
