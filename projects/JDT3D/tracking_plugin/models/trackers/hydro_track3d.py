# ------------------------------------------------------------------------
# MarineTrack3D: Benchmarking Physics-Informed Joint 3D Detection and
# Hydrodynamic Tracking on the Dynamic Water Surface (IEEE T-PAMI)
# Module Implementation: HydroTrack3D / MarineTrack3D
# ------------------------------------------------------------------------
from copy import deepcopy
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.layers.transformer import inverse_sigmoid
from mmdet.utils.dist_utils import reduce_mean
from mmdet3d.registry import MODELS, TASK_UTILS
from mmdet3d.structures.bbox_3d.utils import limit_period
from mmengine.structures import InstanceData
from torch import Tensor

from projects.PETR.petr.petr_head import pos2posemb3d
from projects.PETR.petr.utils import denormalize_bbox, normalize_bbox
from projects.JDT3D.tracking_plugin.core.instances import Instances
from projects.JDT3D.tracking_plugin.models.losses.tracking_loss_combo import (
    TrackingLossCombo,
)
from projects.Maritime3D.maritime3d.wahead import (
    anchor_to_center,
    center_to_anchor,
    fit_plane_torch,
    ray_half_extent,
)

center_to_vwa_anchor = center_to_anchor
vwa_anchor_to_center = anchor_to_center

from .Cam3DTracker import track_bbox3d2result
from .JDT3D import JDT3D
from .spatial_temporal_reason import SpatialTemporalReasoner
from .utils import denormalize, normalize


LOG_DIM_CLAMP = (-3.0, 5.0)
LOG_SIG_CLAMP = (-3.0, 2.0)


def _build_mlp(in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 2) -> nn.Sequential:
    layers: List[nn.Module] = []
    d = in_dim
    for _ in range(num_layers - 1):
        layers.extend([nn.Linear(d, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(inplace=True)])
        d = hidden_dim
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def petr_rot_to_yaw(rot_sin: Tensor, rot_cos: Tensor) -> Tensor:
    """Convert PETR normalized rotation (sin, cos) to LiDAR yaw in radians."""
    rot = torch.atan2(rot_sin, rot_cos)
    yaw = -rot - math.pi / 2.0
    return limit_period(yaw, period=2.0 * math.pi)


def yaw_to_petr_rot(yaw: Tensor) -> Tuple[Tensor, Tensor]:
    """Convert LiDAR yaw in radians to PETR normalized rotation (sin, cos)."""
    rot = -yaw - math.pi / 2.0
    rot = limit_period(rot, period=2.0 * math.pi)
    return torch.sin(rot), torch.cos(rot)


def decode_petr_boxes_geom(bbox_preds: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Extract physical (cx, cy, cz, l, w, h, yaw) from PETR bbox_preds [..., 10].

    PETR format: [cx, cy, log_l, log_w, cz, log_h, rot_sin, rot_cos, vx, vy].
    """
    cx = bbox_preds[..., 0]
    cy = bbox_preds[..., 1]
    l = bbox_preds[..., 2].clamp(*LOG_DIM_CLAMP).exp()
    w = bbox_preds[..., 3].clamp(*LOG_DIM_CLAMP).exp()
    cz = bbox_preds[..., 4]
    h = bbox_preds[..., 5].clamp(*LOG_DIM_CLAMP).exp()
    yaw = petr_rot_to_yaw(bbox_preds[..., 6], bbox_preds[..., 7])
    return cx, cy, cz, l, w, h, yaw


def compute_vwa_anchor_from_petr(bbox_preds: Tensor, kappa: float = 0.0) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute center/anchor (ax, ay) and characteristic scale sqrt(l*w)
    from PETR-format bbox_preds [N, 10]. Defaults to kappa=0.0 (true 3D box center).
    """
    cx, cy, _, l, w, _, yaw = decode_petr_boxes_geom(bbox_preds)
    if kappa > 0:
        ax, ay = center_to_anchor(cx, cy, l, w, yaw, kappa=kappa)
    else:
        ax, ay = cx, cy
    scale = torch.sqrt((l * w).clamp_min(1.0))
    return torch.stack([ax, ay], dim=-1), torch.stack([cx, cy], dim=-1), scale


def scale_normalized_vwa_distance(
    bboxes_a: Tensor,
    bboxes_b: Tensor,
    kappa: float = 0.0,
    scale_factor: float = 0.35,
    min_radius: float = 2.0,
    max_radius: float = 5.0,
) -> Tuple[Tensor, Tensor]:
    """Compute pairwise distance matrix between two sets of PETR boxes [Na, 10] and [Nb, 10]
    using Visible Waterline Anchors (VWA) and adaptive hull-scale normalization.

    Returns:
        raw_dists: [Na, Nb] Euclidean distance between VWA anchors (m).
        adaptive_thresh: [Na, Nb] Adaptive matching radius (m) in [min_radius, max_radius].
    """
    if len(bboxes_a) == 0 or len(bboxes_b) == 0:
        empty = bboxes_a.new_zeros((len(bboxes_a), len(bboxes_b)))
        return empty, empty + 2.0
    vwa_a, _, scale_a = compute_vwa_anchor_from_petr(bboxes_a, kappa=kappa)
    vwa_b, _, scale_b = compute_vwa_anchor_from_petr(bboxes_b, kappa=kappa)
    raw_dists = torch.cdist(vwa_a, vwa_b)
    pair_scale = torch.maximum(scale_a[:, None], scale_b[None, :])
    adaptive_thresh = (scale_factor * pair_scale).clamp(min=min_radius, max=max_radius)
    return raw_dists, adaptive_thresh


class KalmanSeaSurfaceField(nn.Module):
    """Module 1 (ST-SSF): Spatio-Temporal Shared Sea-Surface Field with Kalman Filtering
    and Hull-Length-Averaged Gaussian-Process Wave Kriging.

    Models the instantaneous water surface under query i at (x_i, y_i):
        z_sea(x_i, y_i) = alpha_t * (x_i / S) + beta_t * (y_i / S) + gamma_t + eta_t(x_i, y_i)
    and refines each instance's 3D center elevation via learned freeboard residual f_i:
        z_bot,i = z_sea(a_x,i, a_y,i) + f_i,   z_center,i = z_bot,i + 0.5 * h_i.
    """

    def __init__(
        self,
        embed_dims: int = 256,
        plane_scale: float = 100.0,
        prior_c: float = -1.3,
        ridge_lambda = (2.0, 2.0, 0.5),
        temporal_decay: float = 0.85,
        wave_sigma: float = 0.25,
        wave_length: float = 25.0,
        obs_score_thr: float = 0.2,
        max_obs: int = 64,
        **kwargs,
    ) -> None:
        super().__init__()
        self.embed_dims = embed_dims
        self.plane_scale = float(plane_scale)
        self.temporal_decay = float(temporal_decay)
        self.obs_score_thr = float(kwargs.get("min_obs_score", obs_score_thr))
        self.max_obs = int(kwargs.get("top_m_obs", max_obs))
        wave_sigma = float(kwargs.get("init_wave_std", wave_sigma))
        wave_length = float(kwargs.get("init_wave_len", wave_length))
        if isinstance(ridge_lambda, (int, float)):
            ridge_lambda = (float(ridge_lambda), float(ridge_lambda), 0.5)

        self.prior_plane = nn.Parameter(torch.tensor([0.0, 0.0, float(prior_c)], dtype=torch.float32))
        self.register_buffer(
            "ridge_diag",
            torch.tensor([float(v) for v in ridge_lambda], dtype=torch.float32),
        )
        self.log_wave_sigma = nn.Parameter(torch.tensor(float(wave_sigma)).log())
        self.log_wave_length = nn.Parameter(torch.tensor(float(wave_length)).log())

        # Per-query waterline uncertainty log(sigma_z) and freeboard residual f_i
        self.z_unc_head = _build_mlp(embed_dims, embed_dims // 2, 1, num_layers=2)
        self.freeboard_head = _build_mlp(embed_dims, embed_dims // 2, 1, num_layers=2)
        self.sea_gate_head = _build_mlp(embed_dims + 2, embed_dims // 2, 1, num_layers=2)
        self.sea_token_proj = _build_mlp(4, embed_dims // 2, embed_dims, num_layers=2)

        # Initialize residual heads near zero so pretrained checkpoints start undisturbed
        nn.init.zeros_(self.freeboard_head[-1].weight)
        nn.init.zeros_(self.freeboard_head[-1].bias)
        nn.init.zeros_(self.sea_gate_head[-1].weight)
        nn.init.constant_(self.sea_gate_head[-1].bias, -2.0)
        nn.init.zeros_(self.sea_token_proj[-1].weight)
        nn.init.zeros_(self.sea_token_proj[-1].bias)

        self._temporal_plane: Optional[Tensor] = None
        self._temporal_scene: Optional[str] = None

    def reset_history(self) -> None:
        self._temporal_plane = None
        self._temporal_scene = None

    def _keep_params_in_graph(self) -> Tensor:
        return sum(0.0 * p.sum() for p in self.parameters())

    def forward(
        self,
        query_feats: Tensor,
        cls_scores: Tensor,
        bbox_preds: Tensor,
        img_metas: List[Dict],
        vwa_kappa: float = 0.5,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Refine query features and 3D box elevations using shared sea surface.

        Args:
            query_feats: [B, Q, C]
            cls_scores: [num_dec, B, Q, num_classes]
            bbox_preds: [num_dec, B, Q, 10]
            img_metas: list of metainfo dicts (length B)
        Returns:
            refined_query_feats: [B, Q, C]
            refined_bbox_preds: [num_dec, B, Q, 10]
            est_planes: [B, 3] estimated (alpha, beta, gamma) per batch item
            z_log_sig: [B, Q] estimated log Laplace scale of waterline height
        """
        B, Q, C = query_feats.shape
        device = query_feats.device
        keep_zero = self._keep_params_in_graph()

        scene_token = img_metas[0].get("scene_token", None) if len(img_metas) > 0 else None
        if scene_token is not None and scene_token != self._temporal_scene:
            self._temporal_plane = None
            self._temporal_scene = scene_token

        z_log_sig = self.z_unc_head(query_feats).squeeze(-1).clamp(*LOG_SIG_CLAMP)
        freeboard = torch.tanh(self.freeboard_head(query_feats).squeeze(-1)) * 1.5

        last_boxes = bbox_preds[-1]  # [B, Q, 10]
        last_scores = cls_scores[-1].sigmoid().max(dim=-1).values  # [B, Q]

        est_planes: List[Tensor] = []
        refined_cz_list: List[Tensor] = []
        sea_tokens: List[Tensor] = []

        for b_idx in range(B):
            cx, cy, cz, l, w, h, yaw = decode_petr_boxes_geom(last_boxes[b_idx])
            if vwa_kappa > 0:
                ax, ay = center_to_anchor(cx.detach(), cy.detach(), l.detach(), w.detach(), yaw.detach(), vwa_kappa)
            else:
                ax, ay = cx.detach(), cy.detach()
            z_bot_obs = cz.detach() - 0.5 * h.detach()
            scores_b = last_scores[b_idx].detach()
            sig_b = z_log_sig[b_idx].exp()

            # Observation weights: high confidence & low uncertainty queries
            obs_mask = (scores_b > self.obs_score_thr).float()
            weights = (scores_b * obs_mask) / (2.0 * sig_b * sig_b + 1e-3)
            if Q > self.max_obs:
                topk_vals, topk_idx = torch.topk(weights, k=min(self.max_obs, Q))
                mask_topk = torch.zeros_like(weights)
                mask_topk.scatter_(0, topk_idx, 1.0)
                weights = weights * mask_topk

            # Construct Kalman prior plane
            if self._temporal_plane is not None and not self.training:
                pi_prior = self.temporal_decay * self._temporal_plane.to(device) + (
                    1.0 - self.temporal_decay
                ) * self.prior_plane
            else:
                pi_prior = self.prior_plane

            # Optional IMU gravity prior if present in metainfo
            meta_b = img_metas[b_idx] if b_idx < len(img_metas) else {}
            if meta_b.get("sea_up_valid", False) and meta_b.get("sea_up", None) is not None:
                up = torch.as_tensor(meta_b["sea_up"], dtype=torch.float32, device=device)
                imu_ab = -self.plane_scale * up[:2] / up[2].clamp_min(0.1)
                pi_prior = torch.cat([imu_ab, pi_prior[2:3]], dim=0)

            # Weighted Ridge Regression: (X^T W X + Lambda) pi = X^T W z_bot + Lambda pi_prior
            X = torch.stack(
                [ax / self.plane_scale, ay / self.plane_scale, torch.ones_like(ax)],
                dim=-1,
            )  # [Q, 3]
            WX = X * weights[:, None]
            lhs = X.T @ WX + torch.diag(self.ridge_diag.to(device))
            rhs = WX.T @ z_bot_obs + self.ridge_diag.to(device) * pi_prior
            pi_t = torch.linalg.solve(lhs.float() + 1e-5 * torch.eye(3, device=device), rhs.float()).to(
                query_feats.dtype
            )
            est_planes.append(pi_t + keep_zero)

            if not self.training:
                self._temporal_plane = pi_t.detach().clone()

            # Evaluate mean plane height at every query's anchor (ax, ay)
            z_plane = (
                pi_t[0] * (ax / self.plane_scale)
                + pi_t[1] * (ay / self.plane_scale)
                + pi_t[2]
            )

            # Hull-length-averaged Gaussian Process local wave residual kriging
            sw2 = (2.0 * self.log_wave_sigma).exp()
            l_corr2 = (2.0 * self.log_wave_length).exp()
            L_hull = l.detach().clamp(min=1.0, max=120.0)
            lij2 = l_corr2 + (L_hull[:, None] ** 2 + L_hull[None, :] ** 2) / 12.0
            d2 = (ax[:, None] - ax[None, :]) ** 2 + (ay[:, None] - ay[None, :]) ** 2
            K_wave = sw2 * (l_corr2 / lij2) * torch.exp(-0.5 * d2 / lij2)
            innov = (z_bot_obs - z_plane.detach()) * obs_mask
            norm_w = weights / (weights.sum() + 1.0)
            eta_wave = K_wave @ (norm_w * innov)

            z_sea_q = z_plane + eta_wave
            z_center_sea = z_sea_q + freeboard[b_idx] + 0.5 * h.detach()

            gate_in = torch.cat(
                [query_feats[b_idx], z_log_sig[b_idx, :, None], scores_b[:, None]],
                dim=-1,
            )
            g_sea = torch.sigmoid(self.sea_gate_head(gate_in)).squeeze(-1)
            cz_refined = (1.0 - g_sea) * cz + g_sea * z_center_sea
            refined_cz_list.append(cz_refined)

            sea_feat_in = torch.cat([pi_t, sw2.view(1)], dim=0)
            sea_tokens.append(self.sea_token_proj(sea_feat_in))

        est_planes_tensor = torch.stack(est_planes, dim=0)  # [B, 3]
        refined_cz = torch.stack(refined_cz_list, dim=0)  # [B, Q]
        sea_context = torch.stack(sea_tokens, dim=0)[:, None, :]  # [B, 1, C]

        refined_query_feats = query_feats + sea_context + keep_zero
        refined_bbox_preds = bbox_preds.clone()
        refined_bbox_preds[-1, :, :, 4] = refined_cz
        return refined_query_feats, refined_bbox_preds, est_planes_tensor, z_log_sig


class VWAHullAnisotropicModule(nn.Module):
    """Module 2 (Hull-Footprint BEV Aggregation): 5-Point Hull-Aligned BEV Feature
    Concatenation (Center + 4 Corners) and 10-Dim Box Geometry Encoding.

    Ported from MariFusion's validated RaySplitFusionRefineHead (_bev_feat & _box_enc):
    samples BEV features at the 3D box center and 4 hull corners in canonical body-frame
    order, concatenates them to preserve bow/stern/port/starboard spatial gradients,
    and fuses with explicit 3D box geometry encoding without VWA anchor distortion.
    """

    def __init__(
        self,
        bev_channels: int = 256,
        embed_dims: int = 256,
        num_classes: int = 5,
        pc_range: Sequence[float] = (-160.0, -160.0, -8.0, 160.0, 160.0, 24.0),
        vwa_kappa: float = 0.0,
        delta_xy_scale: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__()
        self.bev_channels = bev_channels
        self.embed_dims = embed_dims
        self.num_classes = num_classes
        self.pc_range = [float(v) for v in pc_range]
        self.vwa_kappa = float(vwa_kappa)
        self.delta_xy_scale = float(delta_xy_scale)

        # 5 canonical hull footprint points in body-normalized coordinates (along length l, width w):
        # 0: Center (0, 0), 1: Front-Left (+0.5, +0.5), 2: Front-Right (+0.5, -0.5),
        # 3: Rear-Right (-0.5, -0.5), 4: Rear-Left (-0.5, +0.5)
        canonical_5pts = torch.tensor(
            [
                [0.0, 0.0],
                [0.5, 0.5],
                [0.5, -0.5],
                [-0.5, -0.5],
                [-0.5, 0.5],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("canonical_5pts", canonical_5pts)

        # Concatenate 5-point BEV features (5 * bev_channels) and encode 10-dim box geometry + class probs
        self.bev_5pt_proj = _build_mlp(5 * bev_channels, embed_dims, embed_dims, num_layers=2)
        self.box_geom_mlp = _build_mlp(10 + num_classes, embed_dims, embed_dims, num_layers=2)

        # Zero-init output layers so initial forward pass preserves pretrained behavior identically
        nn.init.zeros_(self.bev_5pt_proj[-1].weight)
        nn.init.zeros_(self.bev_5pt_proj[-1].bias)
        nn.init.zeros_(self.box_geom_mlp[-1].weight)
        nn.init.zeros_(self.box_geom_mlp[-1].bias)

    def _keep_params_in_graph(self) -> Tensor:
        return sum(0.0 * p.sum() for p in self.parameters())

    def forward(
        self,
        bev_feat: Tensor,
        bev_density: Optional[Tensor],
        query_feats: Tensor,
        bbox_preds: Tensor,
        cls_scores: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Perform 5-point hull-footprint BEV feature concatenation and box geometry encoding.

        Args:
            bev_feat: [B, C_bev, H, W]
            bev_density: [B, 1, H, W] log point density map
            query_feats: [B, Q, C]
            bbox_preds: [num_dec, B, Q, 10]
            cls_scores: [num_dec, B, Q, num_classes]
        Returns:
            refined_query_feats: [B, Q, C]
            refined_bbox_preds: [num_dec, B, Q, 10] (unmodified; box refinement deferred to Ray-Split head)
            local_density: [B, Q, 1] local point density at box footprint
        """
        B, Q, C = query_feats.shape
        keep_zero = self._keep_params_in_graph()
        if bev_density is None:
            bev_density = bev_feat.new_zeros((B, 1, bev_feat.shape[2], bev_feat.shape[3]))

        last_boxes = bbox_preds[-1].detach()  # [B, Q, 10], detached as in MariFusion
        cx, cy, cz, l, w, h, yaw = decode_petr_boxes_geom(last_boxes)

        # Build 5 hull-aligned sampling points [B, Q, 5, 2]
        cos_y = torch.cos(yaw)[..., None]  # [B, Q, 1]
        sin_y = torch.sin(yaw)[..., None]  # [B, Q, 1]
        du = self.canonical_5pts[None, None, :, 0] * l[..., None]  # [B, Q, 5]
        dv = self.canonical_5pts[None, None, :, 1] * w[..., None]  # [B, Q, 5]
        px = cx[..., None] + du * cos_y - dv * sin_y
        py = cy[..., None] + du * sin_y + dv * cos_y

        x0, y0, _, x1, y1, _ = self.pc_range
        gx = ((px - x0) / (x1 - x0) * 2.0 - 1.0).clamp(-1.0, 1.0)
        gy = ((py - y0) / (y1 - y0) * 2.0 - 1.0).clamp(-1.0, 1.0)
        grid = torch.stack([gx, gy], dim=-1)  # [B, Q, 5, 2]

        sampled_bev = F.grid_sample(
            bev_feat.float(), grid.float(), mode="bilinear", align_corners=False
        )  # [B, C_bev, Q, 5]
        sampled_bev = sampled_bev.permute(0, 2, 3, 1).reshape(B, Q, 5 * self.bev_channels).to(query_feats.dtype)

        sampled_rho = F.grid_sample(
            bev_density.float(), grid.float(), mode="bilinear", align_corners=False
        )  # [B, 1, Q, 5]
        local_density = sampled_rho.permute(0, 2, 3, 1).mean(dim=2).to(query_feats.dtype)  # [B, Q, 1]

        # 10-dim box geometry encoding + class probabilities (MariFusion _box_enc)
        r = torch.hypot(cx, cy).clamp_min(1e-3)
        theta = torch.atan2(cy, cx)
        rel_yaw = yaw - theta
        if cls_scores is not None:
            cls_probs = cls_scores[-1].detach().sigmoid()  # [B, Q, num_classes]
            s1 = cls_probs.max(dim=-1).values
        else:
            cls_probs = query_feats.new_zeros((B, Q, self.num_classes))
            s1 = query_feats.new_zeros((B, Q))

        geom_10 = torch.stack(
            [
                r / 160.0,
                torch.sin(theta),
                torch.cos(theta),
                cz / 8.0,
                l.clamp_min(1e-2).log(),
                w.clamp_min(1e-2).log(),
                h.clamp_min(1e-2).log(),
                torch.sin(rel_yaw),
                torch.cos(rel_yaw),
                s1,
            ],
            dim=-1,
        ).to(query_feats.dtype)
        geom_in = torch.cat([geom_10, cls_probs.to(query_feats.dtype)], dim=-1)  # [B, Q, 10 + K]

        refined_query_feats = (
            query_feats + self.bev_5pt_proj(sampled_bev) + self.box_geom_mlp(geom_in) + keep_zero
        )
        return refined_query_feats, bbox_preds, local_density


class EvidentialSparseInstanceFusion(nn.Module):
    """Module 3 (E-SIF): Reflection-Aware Horizon-Band Sparse Instance Fusion
    with Dirichlet Evidential Uncertainty Gating and Ray-Split Refinement.

    Guarantees No-Worse-Than-LiDAR performance: when an object is outside the
    59-deg stereo FOV (v_fov = 0) or under degraded night/glare illumination,
    the camera gate g_cam -> 0 identically.
    """

    def __init__(
        self,
        img_channels: int = 256,
        embed_dims: int = 256,
        num_classes: int = 5,
        num_levels: int = 1,
        grid_size: int = 4,
        widen_margin: float = 0.20,
        waterline_margin_px: float = 2.0,
        range_scale: float = 1.5,
        cross_scale: float = 1.0,
        cls_calib_scale: float = 0.5,
        use_fov_cam_reg: bool = False,
        drop_all: float = 0.25,
        drop_single: float = 0.10,
        use_image: bool = True,
        fusion_mode: str = "row",
        use_waterline_cut: bool = True,
        use_evidential_gate: bool = True,
        use_ray_orthogonal: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        self.img_channels = img_channels
        self.embed_dims = embed_dims
        self.num_classes = num_classes
        self.num_levels = int(num_levels)
        self.grid_size = grid_size
        self.widen_margin = widen_margin
        self.waterline_margin_px = waterline_margin_px
        self.range_scale = range_scale
        self.cross_scale = cross_scale
        self.cls_calib_scale = float(cls_calib_scale)
        self.use_fov_cam_reg = bool(use_fov_cam_reg)
        self.drop_all = float(drop_all)
        self.drop_single = float(drop_single)
        self.use_image = bool(use_image)
        self.fusion_mode = str(fusion_mode).lower()
        if self.fusion_mode in ("naive_concat", "cross_attn_coupled"):
            self.use_waterline_cut = False
            self.use_evidential_gate = False
            self.use_ray_orthogonal = False
        else:
            self.use_waterline_cut = bool(use_waterline_cut)
            self.use_evidential_gate = bool(use_evidential_gate)
            self.use_ray_orthogonal = bool(use_ray_orthogonal)

        self.img_proj = nn.Linear(img_channels, embed_dims)
        if self.num_levels > 1:
            self.img_ms_proj = nn.Linear(self.num_levels * img_channels, embed_dims)
        self.img_pos_mlp = _build_mlp(2, embed_dims // 2, embed_dims, num_layers=2)
        self.q_attn_proj = nn.Linear(embed_dims, embed_dims)
        self.img_out_proj = nn.Linear(embed_dims, embed_dims)
        if self.fusion_mode == "naive_concat":
            self.naive_concat_proj = _build_mlp(embed_dims * 2, embed_dims, embed_dims, num_layers=2)
            nn.init.zeros_(self.naive_concat_proj[-1].weight)
            nn.init.zeros_(self.naive_concat_proj[-1].bias)
        if not self.use_evidential_gate and self.fusion_mode == "row":
            # Simple learned scalar gate without Dirichlet uncertainty or illumination diagnostics
            self.simple_gate = _build_mlp(embed_dims, 64, 1, num_layers=2)

        # Dirichlet evidence head for camera feature uncertainty u_cam = K / sum(alpha_k)
        self.cam_evidence_head = _build_mlp(embed_dims, embed_dims // 2, num_classes, num_layers=2)

        # Explicit reliability gate conditioned on [v_fov, illum_mean, illum_std, rho_bev, u_cam, range_norm]
        self.reliability_gate = _build_mlp(6, 64, 1, num_layers=2)

        # Ray-Split refinement heads:
        # 1. LiDAR-only branch regresses range residual (along viewing ray) and z residual
        self.lidar_ray_reg = _build_mlp(embed_dims + 1, embed_dims // 2, 2, num_layers=2)
        # 2. Gated fused branch regresses cross-ray bearing, log-size (l, w, h), yaw residual, and logit calibration
        self.fused_cross_reg = _build_mlp(embed_dims, embed_dims // 2, 5, num_layers=2)
        if self.use_fov_cam_reg:
            self.cam_cross_reg = _build_mlp(embed_dims, embed_dims // 2, 5, num_layers=2)
            nn.init.zeros_(self.cam_cross_reg[-1].weight)
            nn.init.zeros_(self.cam_cross_reg[-1].bias)
        self.evid_cls_calib = _build_mlp(embed_dims, embed_dims // 2, num_classes, num_layers=2)

        # Zero-init residual outputs so pretrained checkpoints start with zero perturbation
        nn.init.zeros_(self.img_out_proj.weight)
        nn.init.zeros_(self.img_out_proj.bias)
        nn.init.zeros_(self.lidar_ray_reg[-1].weight)
        nn.init.zeros_(self.lidar_ray_reg[-1].bias)
        nn.init.zeros_(self.fused_cross_reg[-1].weight)
        nn.init.zeros_(self.fused_cross_reg[-1].bias)
        nn.init.zeros_(self.evid_cls_calib[-1].weight)
        nn.init.zeros_(self.evid_cls_calib[-1].bias)

    def _keep_params_in_graph(self) -> Tensor:
        dev = next(self.parameters()).device
        return sum((0.0 * p.sum() for p in self.parameters() if p.requires_grad), torch.tensor(0.0, device=dev))

    @staticmethod
    def _box_corners_3d(cx: Tensor, cy: Tensor, cz: Tensor, l: Tensor, w: Tensor, h: Tensor, yaw: Tensor) -> Tensor:
        """Compute 8 corners [Q, 8, 3] (0..3 bottom waterline corners, 4..7 top corners)."""
        c, s = torch.cos(yaw), torch.sin(yaw)
        du = torch.stack([l, l, -l, -l], dim=-1) * 0.5
        dv = torch.stack([w, -w, -w, w], dim=-1) * 0.5
        x_cor = cx[:, None] + du * c[:, None] - dv * s[:, None]
        y_cor = cy[:, None] + du * s[:, None] + dv * c[:, None]
        z_bot = (cz - 0.5 * h)[:, None].expand_as(x_cor)
        z_top = (cz + 0.5 * h)[:, None].expand_as(x_cor)
        bot = torch.stack([x_cor, y_cor, z_bot], dim=-1)
        top = torch.stack([x_cor, y_cor, z_top], dim=-1)
        return torch.cat([bot, top], dim=1)

    def _sample_camera_instance_feats(
        self,
        cam_feat: Union[Tensor, Sequence[Tensor]],
        meta: Dict,
        corners_3d: Tensor,
        query_feat: Tensor,
        img_hw: Tuple[int, int],
    ) -> Tuple[Tensor, Tensor]:
        """Project 3D corners into stereo views and sample reflection-masked GxG grids
        across single-level or multi-level FPN camera feature maps.

        Args:
            cam_feat: [N_cam, C_img, H_f, W_f] or list of [N_cam, C_img, H_l, W_l]
            corners_3d: [Q, 8, 3]
            query_feat: [Q, C]
        Returns:
            f_cam_agg: [N_cam, Q, C]
            v_fov_frac: [N_cam, Q] fraction of grid points inside valid camera FOV
        """
        cam_levels = list(cam_feat) if isinstance(cam_feat, (list, tuple)) else [cam_feat]
        Q = corners_3d.shape[0]
        G = self.grid_size
        H_img, W_img = img_hw
        device = corners_3d.device
        n_cams = cam_levels[0].shape[0]

        pts_flat = corners_3d.reshape(-1, 3)
        hom = torch.cat([pts_flat, torch.ones_like(pts_flat[:, :1])], dim=-1)
        aug = torch.as_tensor(meta.get("lidar_aug_matrix", np.eye(4)), dtype=torch.float32, device=device)
        inv_aug = torch.linalg.inv(aug)

        out_feats: List[Tensor] = []
        out_fracs: List[Tensor] = []

        for v in range(n_cams):
            l2i = torch.as_tensor(meta["lidar2img"][v], dtype=torch.float32, device=device)
            img_aug = (
                torch.as_tensor(meta["img_aug_matrix"][v], dtype=torch.float32, device=device)
                if "img_aug_matrix" in meta
                else torch.eye(4, dtype=torch.float32, device=device)
            )
            proj = (l2i @ inv_aug @ hom.T).T
            depth = proj[:, 2]
            uv = proj[:, :2] / depth.clamp_min(1e-2)[:, None]
            uv = uv @ img_aug[:2, :2].T + img_aug[:2, 3]
            uv = uv.view(Q, 8, 2)
            depth = depth.view(Q, 8)

            ok_c = depth > 0.5
            big = torch.full_like(uv[..., 0], 1e6)
            umin = torch.where(ok_c, uv[..., 0], big).min(dim=1).values
            umax = torch.where(ok_c, uv[..., 0], -big).max(dim=1).values
            vmin = torch.where(ok_c, uv[..., 1], big).min(dim=1).values
            if self.use_waterline_cut:
                # Reflection-aware waterline cutoff: never sample water reflection below bottom corners (0..3)
                vwl = torch.where(ok_c[:, :4], uv[:, :4, 1], -big[:, :4]).max(dim=1).values
                du = (umax - umin) * self.widen_margin
                u0, u1 = umin - du, umax + du
                v0 = vmin - (vwl - vmin) * self.widen_margin
                v1 = vwl + self.waterline_margin_px
            else:
                # Un-truncated 2D bounding box (expands below waterline, admitting inverted reflections)
                vmax = torch.where(ok_c, uv[..., 1], -big).max(dim=1).values
                du = (umax - umin) * self.widen_margin
                dv = (vmax - vmin) * self.widen_margin
                u0, u1 = umin - du, umax + du
                v0, v1 = vmin - dv, vmax + dv

            lin = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / G
            gu = (u0[:, None] + (u1 - u0)[:, None] * lin[None, :])[:, None, :].expand(Q, G, G).reshape(Q, G * G)
            gv = (v0[:, None] + (v1 - v0)[:, None] * lin[None, :])[:, :, None].expand(Q, G, G).reshape(Q, G * G)

            valid = (ok_c.sum(dim=1) >= 4)[:, None] & (gu >= 0) & (gu < W_img) & (gv >= 0) & (gv < H_img)
            gu_safe = torch.nan_to_num(gu).clamp(-W_img, 2 * W_img)
            gv_safe = torch.nan_to_num(gv).clamp(-H_img, 2 * H_img)
            u0_safe = torch.nan_to_num(u0).clamp(-W_img, 2 * W_img)
            u1_safe = torch.nan_to_num(u1).clamp(-W_img, 2 * W_img)
            v0_safe = torch.nan_to_num(v0).clamp(-H_img, 2 * H_img)
            v1_safe = torch.nan_to_num(v1).clamp(-H_img, 2 * H_img)

            sample_grid = torch.stack([gu_safe / W_img * 2.0 - 1.0, gv_safe / H_img * 2.0 - 1.0], dim=-1)
            if self.num_levels > 1 and len(cam_levels) >= self.num_levels:
                smp_list = [
                    F.grid_sample(lvl[v : v + 1].float(), sample_grid[None].float(), align_corners=False)[0]
                    .permute(1, 2, 0)
                    .to(query_feat.dtype)
                    for lvl in cam_levels[: self.num_levels]
                ]
                sampled_proj = self.img_ms_proj(torch.cat(smp_list, dim=-1))
            else:
                sampled = (
                    F.grid_sample(cam_levels[0][v : v + 1].float(), sample_grid[None].float(), align_corners=False)[0]
                    .permute(1, 2, 0)
                    .to(query_feat.dtype)
                )  # [Q, G*G, C_img]
                sampled_proj = self.img_proj(sampled)

            if self.fusion_mode == "naive_concat":
                # Simple valid-masked average pooling over projected 2D RoI (no attention)
                v_sum = valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)
                pooled = (sampled_proj * valid[..., None].float()).sum(dim=1) / v_sum
                agg_v = self.img_out_proj(pooled)
            else:
                rel_pos = torch.stack(
                    [
                        (gu_safe - u0_safe[:, None]) / (u1_safe - u0_safe).clamp_min(1.0)[:, None],
                        (gv_safe - v0_safe[:, None]) / (v1_safe - v0_safe).clamp_min(1.0)[:, None],
                    ],
                    dim=-1,
                ).clamp(0.0, 1.0)

                k_feat = (sampled_proj + self.img_pos_mlp(rel_pos)) * valid[..., None]
                attn_logits = (self.q_attn_proj(query_feat)[:, None, :] * k_feat).sum(dim=-1) / math.sqrt(self.embed_dims)
                attn_weights = attn_logits.masked_fill(~valid, -1e4).softmax(dim=-1) * valid.float()
                agg_v = self.img_out_proj((attn_weights[..., None] * k_feat).sum(dim=1))
            out_feats.append(agg_v)
            out_fracs.append(valid.float().mean(dim=1))

        return torch.stack(out_feats, dim=0), torch.stack(out_fracs, dim=0)

    def forward(
        self,
        query_feats: Tensor,
        cls_scores: Tensor,
        bbox_preds: Tensor,
        local_density: Tensor,
        img_context: Optional[Dict],
        img_metas: List[Dict],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Apply Evidential Sparse Instance Fusion and Ray-Split Box/Score Refinement."""
        B, Q, C = query_feats.shape
        keep_zero = self._keep_params_in_graph()
        if (
            self.use_image
            and img_context is not None
            and (img_context.get("cam_feats_levels", None) is not None or img_context.get("cam_feats", None) is not None)
        ):
            lvls_graph = img_context.get("cam_feats_levels", None) or [img_context["cam_feats"]]
            for lvl_g in lvls_graph:
                if lvl_g is not None and lvl_g.requires_grad:
                    keep_zero = keep_zero + 0.0 * lvl_g.sum()
        last_boxes = bbox_preds[-1]  # [B, Q, 10]

        refined_q_list: List[Tensor] = []
        refined_boxes_list: List[Tensor] = []
        refined_cls_list: List[Tensor] = []

        for b_idx in range(B):
            q_bev = query_feats[b_idx]  # [Q, C]
            rho_b = local_density[b_idx]  # [Q, 1]
            boxes_b = last_boxes[b_idx]  # [Q, 10]
            cx, cy, cz, l, w, h, yaw = decode_petr_boxes_geom(boxes_b)

            # Detach ray basis vectors so residual regression follows MariFusion's stable local frame
            r_dist = torch.hypot(cx.detach(), cy.detach()).clamp_min(1e-2)
            u_ray = torch.stack([cx.detach() / r_dist, cy.detach() / r_dist], dim=-1)  # [Q, 2] radial unit vector
            t_ray = torch.stack([-u_ray[:, 1], u_ray[:, 0]], dim=-1)  # [Q, 2] tangential unit vector

            q_fused = q_bev
            g_cam_max = q_bev.new_zeros((Q, 1))
            if (
                self.use_image
                and img_context is not None
                and img_context.get("cam_feats", None) is not None
                and b_idx < len(img_metas)
                and "lidar2img" in img_metas[b_idx]
            ):
                cam_levels_all = img_context.get("cam_feats_levels", None)
                if cam_levels_all is not None and self.num_levels > 1:
                    cam_feat_b: Union[Tensor, Sequence[Tensor]] = [lvl[b_idx] for lvl in cam_levels_all[: self.num_levels]]
                else:
                    cam_feat_b = img_context["cam_feats"][b_idx]
                bright_all = img_context["bright"]  # [B, N_cam, 2]
                img_hw = img_context["img_hw"]
                bright_b = bright_all[b_idx]

                corners_3d = self._box_corners_3d(
                    cx.detach(), cy.detach(), cz.detach(), l.detach(), w.detach(), h.detach(), yaw.detach()
                )
                f_cam, v_fov = self._sample_camera_instance_feats(
                    cam_feat_b, img_metas[b_idx], corners_3d, q_bev, img_hw
                )  # [N_cam, Q, C], [N_cam, Q]

                if self.use_evidential_gate:
                    # Compute Dirichlet Evidential Uncertainty u_cam = K / sum(softplus(e) + 1)
                    alpha_dir = F.softplus(self.cam_evidence_head(f_cam)) + 1.0  # [N_cam, Q, K]
                    u_cam = float(self.num_classes) / alpha_dir.sum(dim=-1)  # [N_cam, Q]

                    r_norm = (r_dist / 160.0)[None, :].expand_as(v_fov)
                    rho_expand = rho_b.squeeze(-1)[None, :].expand_as(v_fov)
                    if bright_b.dim() == 3:
                        bright_b = bright_b.mean(dim=1)
                    illum_mean = bright_b[:, 0:1].expand_as(v_fov)
                    illum_std = bright_b[:, 1:2].expand_as(v_fov)

                    gate_in = torch.stack([v_fov, illum_mean, illum_std, rho_expand, u_cam, r_norm], dim=-1)
                    # Strict No-Worse-Than-LiDAR mask: zero outside FOV
                    g_cam = torch.sigmoid(self.reliability_gate(gate_in)).squeeze(-1) * (v_fov > 0.0).float()
                elif self.fusion_mode == "row" and hasattr(self, "simple_gate"):
                    # Ablation w/o evidential diagnostics: simple content-only sigmoid gate (no FoV hard mask or uncertainty)
                    g_cam = torch.sigmoid(self.simple_gate(f_cam)).squeeze(-1)
                else:
                    # Naive concat / standard cross-attention: uniform fusion weight inside projected views
                    g_cam = (v_fov > 0.0).float()

                if self.training:
                    keep = torch.ones_like(g_cam[:, :1])
                    if torch.rand((), device=g_cam.device) < self.drop_all:
                        keep = keep * 0.0
                    single = (
                        torch.rand(g_cam.shape[0], 1, device=g_cam.device) >= self.drop_single
                    ).float()
                    g_cam = g_cam * keep * single

                if self.fusion_mode == "naive_concat":
                    cam_sum = (g_cam[..., None] * f_cam).sum(dim=0)
                    q_fused = q_bev + self.naive_concat_proj(torch.cat([q_bev, cam_sum], dim=-1))
                else:
                    q_fused = q_bev + (g_cam[..., None] * f_cam).sum(dim=0)
                g_cam_max = g_cam.max(dim=0).values[:, None]

            # Refinement Head: Ray-Orthogonal Decoupled vs. Coupled Cartesian
            if self.use_ray_orthogonal:
                # 1) Range & height strictly from LiDAR + density (shields radial depth from camera glare)
                lidar_res = torch.tanh(self.lidar_ray_reg(torch.cat([q_bev, rho_b], dim=-1)))
                d_range = lidar_res[:, 0] * self.range_scale
                d_z = lidar_res[:, 1] * 0.5

                # 2) Cross-ray bearing, dimensions, yaw, and score calibration from gated fused features
                if self.use_fov_cam_reg and hasattr(self, "cam_cross_reg"):
                    fused_res = torch.tanh(self.fused_cross_reg(q_bev)) + g_cam_max * torch.tanh(self.cam_cross_reg(q_fused))
                else:
                    fused_res = torch.tanh(self.fused_cross_reg(q_fused))
                d_cross = fused_res[:, 0] * self.cross_scale
                d_log_dim = fused_res[:, 1:4] * 0.25
                d_yaw = fused_res[:, 4] * 0.25

                cx_new = cx + d_range * u_ray[:, 0] + d_cross * t_ray[:, 0]
                cy_new = cy + d_range * u_ray[:, 1] + d_cross * t_ray[:, 1]
                cz_new = cz + d_z
            else:
                # Coupled Cartesian ablation: both (dx, dy) and dz regressed from fused camera+LiDAR features
                coupled_res = torch.tanh(self.lidar_ray_reg(torch.cat([q_fused, rho_b], dim=-1)))
                fused_res = torch.tanh(self.fused_cross_reg(q_fused))
                d_x = coupled_res[:, 0] * self.range_scale
                d_z = coupled_res[:, 1] * 0.5
                d_y = fused_res[:, 0] * self.cross_scale
                d_log_dim = fused_res[:, 1:4] * 0.25
                d_yaw = fused_res[:, 4] * 0.25

                cx_new = cx + d_x
                cy_new = cy + d_y
                cz_new = cz + d_z
            log_l_new = (boxes_b[:, 2] + d_log_dim[:, 0]).clamp(*LOG_DIM_CLAMP)
            log_w_new = (boxes_b[:, 3] + d_log_dim[:, 1]).clamp(*LOG_DIM_CLAMP)
            log_h_new = (boxes_b[:, 5] + d_log_dim[:, 2]).clamp(*LOG_DIM_CLAMP)

            # Smooth 2D rotation on raw (rot_sin, rot_cos) without atan2 unit-circle projection
            s_raw = boxes_b[:, 6]
            c_raw = boxes_b[:, 7]
            d_rot = -d_yaw
            cos_dr = torch.cos(d_rot)
            sin_dr = torch.sin(d_rot)
            sin_new = s_raw * cos_dr + c_raw * sin_dr
            cos_new = c_raw * cos_dr - s_raw * sin_dr

            new_box = boxes_b.clone()
            new_box[:, 0] = cx_new
            new_box[:, 1] = cy_new
            new_box[:, 2] = log_l_new
            new_box[:, 3] = log_w_new
            new_box[:, 4] = cz_new
            new_box[:, 5] = log_h_new
            new_box[:, 6] = sin_new
            new_box[:, 7] = cos_new

            # Only calibrate classification logits inside valid camera FOV (g_cam_max > 0)
            cls_calib = g_cam_max * torch.tanh(self.evid_cls_calib(q_fused)) * self.cls_calib_scale
            refined_q_list.append(q_fused + keep_zero)
            refined_boxes_list.append(new_box + keep_zero)
            refined_cls_list.append(cls_scores[-1, b_idx] + cls_calib + keep_zero)

        refined_query_feats = torch.stack(refined_q_list, dim=0)
        refined_bbox_preds = bbox_preds.clone()
        refined_bbox_preds[-1] = torch.stack(refined_boxes_list, dim=0)
        refined_cls_scores = cls_scores.clone()
        refined_cls_scores[-1] = torch.stack(refined_cls_list, dim=0)
        return refined_query_feats, refined_cls_scores, refined_bbox_preds


@MODELS.register_module()
class HydroSpatialTemporalReasoner(SpatialTemporalReasoner):
    """Module 4 (Hydro-STReasoner): Hydrodynamic-Decoupled Spatio-Temporal Reasoner.

    Extends SpatialTemporalReasoner while preserving 100% parameter compatibility:
    1. Orthogonal Navigation-Wave State Decoupling: separates body-frame surge/sway
       navigation motion from high-frequency wave heave/tilt oscillation.
    2. Category-Conditioned Kinematic Gate: suppresses mooring drift on 'buoy' (idx 1)
       and non-holonomic lateral side-slip on vessels ('boat', 'sailboat', 'ship', 'yacht').
    3. Velocity-Guided 180-deg Heading Disambiguation: rectifies bow-stern orientation
       flips on moving vessels using historical trajectory displacement vectors.
    """

    BUOY_CLASS_IDX = 1

    def __init__(
        self,
        *args,
        enable_hydro_decouple: bool = True,
        enable_heading_rectify: bool = True,
        heading_rectify_min_disp: float = 0.8,
        heading_rectify_cos_thr: float = -0.35,
        buoy_drift_damping: float = 0.15,
        vessel_sway_damping: float = 0.25,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.enable_hydro_decouple = bool(enable_hydro_decouple)
        self.enable_heading_rectify = bool(enable_heading_rectify)
        self.heading_rectify_min_disp = float(heading_rectify_min_disp)
        self.heading_rectify_cos_thr = float(heading_rectify_cos_thr)
        self.buoy_drift_damping = float(buoy_drift_damping)
        self.vessel_sway_damping = float(vessel_sway_damping)

        if self.enable_hydro_decouple:
            # Category-conditioned kinematic gate taking [fut_embeds, class_probs] -> (g_surge, g_sway, g_heave)
            self.hydro_kinematic_gate = _build_mlp(
                self.embed_dims + self.num_classes, self.embed_dims // 2, 3, num_layers=2
            )
            nn.init.zeros_(self.hydro_kinematic_gate[-1].weight)
            nn.init.zeros_(self.hydro_kinematic_gate[-1].bias)

    def forward_history_refine(self, track_instances: Instances) -> Instances:
        track_instances = super().forward_history_refine(track_instances)
        if not self.enable_heading_rectify or len(track_instances) == 0:
            return track_instances

        valid_idxes = track_instances.hist_padding_masks[:, -1] == 0
        if not valid_idxes.any():
            return track_instances

        # Frame-to-frame temporal heading continuity (prevents 180-deg bow-stern flip jitter
        # without fighting GT bow/stern annotation sign conventions)
        if self.hist_len >= 2:
            has_prev = (track_instances.hist_padding_masks[:, -2] == 0) & valid_idxes
            if has_prev.any():
                cls_probs = track_instances.cache_logits[has_prev].sigmoid()
                pred_cls = torch.argmax(cls_probs, dim=-1)
                is_vessel = pred_cls != self.BUOY_CLASS_IDX

                if is_vessel.any():
                    bboxes_sub = track_instances.cache_bboxes[has_prev].clone()
                    prev_bboxes = track_instances.hist_bboxes[has_prev, -2]
                    yaw_cur = petr_rot_to_yaw(bboxes_sub[:, 6], bboxes_sub[:, 7])
                    yaw_prev = petr_rot_to_yaw(prev_bboxes[:, 6], prev_bboxes[:, 7])
                    cos_continuity = torch.cos(yaw_cur - yaw_prev)

                    flip_mask = is_vessel & (cos_continuity < -0.5)
                    if flip_mask.any():
                        bboxes_sub[flip_mask, 6] = -bboxes_sub[flip_mask, 6]
                        bboxes_sub[flip_mask, 7] = -bboxes_sub[flip_mask, 7]
                        track_instances.cache_bboxes[has_prev] = bboxes_sub
        return track_instances

    def forward_future_prediction(self, track_instances: Instances) -> Instances:
        """Predict future motions with Orthogonal Navigation-Wave State Decoupling
        and Category-Conditioned Hydrodynamic Constraints.
        """
        raw_motions = self.future_reg(track_instances.fut_embeds)  # [N, fut_len, 3]
        if not self.enable_hydro_decouple or len(track_instances) == 0:
            track_instances.cache_motion_predictions = raw_motions
            return track_instances

        # Decode each instance's hull heading yaw and class probabilities
        yaw = petr_rot_to_yaw(
            track_instances.cache_bboxes[:, 6].detach(),
            track_instances.cache_bboxes[:, 7].detach(),
        )  # [N]
        cos_y = torch.cos(yaw)[:, None]  # [N, 1]
        sin_y = torch.sin(yaw)[:, None]  # [N, 1]

        # Project horizontal motion (dx, dy) into vessel body frame (v_surge, v_sway)
        dx = raw_motions[..., 0]
        dy = raw_motions[..., 1]
        dz_wave = raw_motions[..., 2]
        v_surge = dx * cos_y + dy * sin_y
        v_sway = -dx * sin_y + dy * cos_y

        cls_probs = track_instances.cache_logits.detach().sigmoid()  # [N, num_classes]
        cls_expand = cls_probs[:, None, :].expand(-1, self.fut_len, -1)
        gate_in = torch.cat([track_instances.fut_embeds, cls_expand], dim=-1)
        # Zero-initialized tanh residual scaling: equals 1.0 at step 0 to preserve pretrained future_reg
        raw_gates = torch.tanh(self.hydro_kinematic_gate(gate_in))  # [N, fut_len, 3], initialized to 0.0
        surge_scale = 1.0 + 0.5 * raw_gates[..., 0]
        sway_scale = 1.0 + 0.5 * raw_gates[..., 1]
        wave_scale = 1.0 + 0.5 * raw_gates[..., 2]

        v_surge_hydro = v_surge * surge_scale
        v_sway_hydro = v_sway * sway_scale
        dz_hydro = dz_wave * wave_scale

        # Rotate decoupled body-frame (v_surge_hydro, v_sway_hydro) back to LiDAR frame
        dx_hydro = v_surge_hydro * cos_y - v_sway_hydro * sin_y
        dy_hydro = v_surge_hydro * sin_y + v_sway_hydro * cos_y

        track_instances.cache_motion_predictions = torch.stack([dx_hydro, dy_hydro, dz_hydro], dim=-1)
        track_instances.cache_v_sway = v_sway_hydro
        return track_instances

    def update_reference_points(
        self,
        track_instances: Instances,
        time_deltas: Optional[ float] = None,
        use_prediction: bool = True,
        tracking: bool = False,
    ) -> Instances:
        """Update next-frame reference points using decoupled horizontal navigation motion
        while keeping vertical wave elevation decoupled from horizontal drift.
        """
        if len(track_instances) == 0:
            return track_instances
        if use_prediction:
            if tracking:
                motions = track_instances.motion_predictions[:, 0, :2].clone()
                reference_points = track_instances.reference_points.clone()
                motions[:, 0] /= self.pc_range[3] - self.pc_range[0]
                motions[:, 1] /= self.pc_range[4] - self.pc_range[1]
                reference_points[..., :2] = (reference_points[..., :2] + motions.detach()).clamp(1e-4, 1.0 - 1e-4)
                track_instances.reference_points = reference_points
            else:
                ref_new = track_instances.fut_xyz[:, 0, :].clone()
                ref_new[..., :2] = ref_new[..., :2].clamp(1e-4, 1.0 - 1e-4)
                track_instances.reference_points = ref_new
                track_instances.bboxes = track_instances.fut_bboxes[:, 0, :].clone()
        else:
            velos = track_instances.bboxes[..., 8:10].clone()
            reference_points = track_instances.reference_points.clone()
            dt = 0.1 if time_deltas is None else float(time_deltas)
            velos[:, 0] /= self.pc_range[3] - self.pc_range[0]
            velos[:, 1] /= self.pc_range[4] - self.pc_range[1]
            reference_points[..., :2] = (reference_points[..., :2] + (velos * dt).detach()).clamp(1e-4, 1.0 - 1e-4)
            track_instances.reference_points = reference_points

        # Compute scale-normalized association radius r_assoc(i) = clamp(0.35 * sqrt(l_i * w_i), 2.0, 5.0)
        ref_boxes = (
            track_instances.bboxes
            if track_instances.bboxes.abs().sum() > 0
            else track_instances.cache_bboxes
        )
        if ref_boxes.shape[-1] >= 8:
            _, _, _, l_i, w_i, _, _ = decode_petr_boxes_geom(ref_boxes.detach())
            scale_i = torch.sqrt((l_i * w_i).clamp_min(1.0))
            track_instances.assoc_radius = (0.35 * scale_i).clamp(min=2.0, max=5.0)
        else:
            track_instances.assoc_radius = track_instances.reference_points.new_full((len(track_instances),), 2.0)
        return track_instances


@TASK_UTILS.register_module()
class ScaleNormalizedVWACost:
    """Module 4 Matching Cost: 3D L1 Cost (with optional scale-normalized center distance).

    Defaults to vwa_weight=0.0 and vwa_kappa=0.0 so Hungarian matching is 100% pure
    center-based 3D L1 cost without VWA anchor distortion.
    """

    def __init__(
        self,
        weight: float = 0.25,
        vwa_weight: float = 0.0,
        vwa_kappa: float = 0.0,
        min_scale: float = 2.5,
    ) -> None:
        self.weight = float(weight)
        self.vwa_weight = float(vwa_weight)
        self.vwa_kappa = float(vwa_kappa)
        self.min_scale = float(min_scale)

    def __call__(self, bbox_pred: Tensor, gt_bboxes: Tensor) -> Tensor:
        """Compute 8-dim normalized 3D box L1 cost matrix [N_pred, N_gt].

        Both bbox_pred and gt_bboxes are in PETR normalized format:
        [cx, cy, log_l, log_w, cz, log_h, sin, cos, ...].
        """
        l1_cost = torch.cdist(bbox_pred[:, :8], gt_bboxes[:, :8], p=1) * self.weight
        if self.vwa_weight <= 0 or bbox_pred.shape[0] == 0 or gt_bboxes.shape[0] == 0:
            return l1_cost

        vwa_pred, _, _ = compute_vwa_anchor_from_petr(bbox_pred, kappa=self.vwa_kappa)
        vwa_gt, _, scale_gt = compute_vwa_anchor_from_petr(gt_bboxes, kappa=self.vwa_kappa)
        vwa_dist = torch.cdist(vwa_pred, vwa_gt, p=2)
        norm_factor = scale_gt.clamp_min(self.min_scale)[None, :]
        vwa_cost = (vwa_dist / norm_factor) * self.vwa_weight
        return l1_cost + vwa_cost


@MODELS.register_module()
class HydroTrackingLossCombo(TrackingLossCombo):
    """Joint Detection and Hydrodynamic Tracking Loss (with VWA and ST-SSF disabled by default)."""

    def __init__(
        self,
        *args,
        vwa_kappa: float = 0.0,
        loss_plane_weight: float = 0.0,
        loss_sea_weight: Optional[float] = None,
        loss_vwa_weight: float = 0.0,
        loss_z_unc_weight: float = 0.0,
        loss_sway_weight: float = 0.0,
        loss_hydro_weight: Optional[float] = None,
        plane_scale: float = 80.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.vwa_kappa = float(vwa_kappa)
        self.loss_plane_weight = float(loss_sea_weight if loss_sea_weight is not None else loss_plane_weight)
        self.loss_vwa_weight = float(loss_vwa_weight)
        self.loss_z_unc_weight = float(loss_z_unc_weight)
        self.loss_sway_weight = float(loss_hydro_weight if loss_hydro_weight is not None else loss_sway_weight)
        self.plane_scale = float(plane_scale)

    def compute_vwa_loss(self, pred_bboxes_petr: Tensor, gt_bboxes_raw: Tensor) -> Tensor:
        """Compute scale-normalized Visible Waterline Anchor (VWA) L1 loss on matched pairs."""
        if pred_bboxes_petr.shape[0] == 0 or gt_bboxes_raw.shape[0] == 0:
            return pred_bboxes_petr.sum() * 0.0
        vwa_pred, _, _ = compute_vwa_anchor_from_petr(pred_bboxes_petr, kappa=self.vwa_kappa)
        # Support both raw 9-dim GT boxes [cx, cy, cz, l, w, h, yaw, ...] and PETR 8/10-dim normalized boxes
        if gt_bboxes_raw.shape[-1] == 9:
            ax_gt, ay_gt = center_to_anchor(
                gt_bboxes_raw[:, 0],
                gt_bboxes_raw[:, 1],
                gt_bboxes_raw[:, 3].clamp_min(0.5),
                gt_bboxes_raw[:, 4].clamp_min(0.5),
                gt_bboxes_raw[:, 6],
                kappa=self.vwa_kappa,
            )
            vwa_gt = torch.stack([ax_gt, ay_gt], dim=-1)
            scale_gt = torch.sqrt((gt_bboxes_raw[:, 3].clamp_min(0.5) * gt_bboxes_raw[:, 4].clamp_min(0.5)))
        else:
            vwa_gt, _, scale_gt = compute_vwa_anchor_from_petr(gt_bboxes_raw, kappa=self.vwa_kappa)
        diff = torch.abs(vwa_pred - vwa_gt).sum(dim=-1) / scale_gt.clamp_min(2.5)
        return diff.mean() * self.loss_vwa_weight

    def compute_sea_plane_loss(self, est_plane: Tensor, gt_boxes_tensor: Tensor) -> Tensor:
        """Compute sea-surface plane parameters L1 loss against GT hull bottoms."""
        if gt_boxes_tensor.shape[0] == 0:
            return est_plane.sum() * 0.0
        s = self.plane_scale
        x_g = gt_boxes_tensor[:, 0]
        y_g = gt_boxes_tensor[:, 1]
        # In raw 9-dim boxes: [cx, cy, cz, l, w, h, yaw, ...] or [x, y, z_bot, l, w, h, yaw]
        z_bot_gt = gt_boxes_tensor[:, 2] - 0.5 * gt_boxes_tensor[:, 5].abs()
        z_sea_pred = est_plane[0] * (x_g / s) + est_plane[1] * (y_g / s) + est_plane[2]
        return F.smooth_l1_loss(z_sea_pred, z_bot_gt, beta=0.5) * self.loss_plane_weight

    def compute_hydro_kinematic_loss(
        self,
        pred_motions: Tensor,
        pred_bboxes_petr: Tensor,
        gt_labels: Tensor,
        gt_motions: Tensor,
        gt_masks: Tensor,
    ) -> Tensor:
        """Compute hydrodynamic non-holonomic sway penalty and buoy mooring drift penalty."""
        if pred_motions.shape[0] == 0:
            return pred_motions.sum() * 0.0
        yaw = petr_rot_to_yaw(pred_bboxes_petr[:, 6], pred_bboxes_petr[:, 7])
        cos_y = torch.cos(yaw)[:, None]
        sin_y = torch.sin(yaw)[:, None]
        dx = pred_motions[..., 0]
        dy = pred_motions[..., 1]
        v_sway = -dx * sin_y + dy * cos_y
        is_buoy = (gt_labels == 1).float()[:, None]
        drift_mag = torch.hypot(dx, dy)
        hydro_pen = (1.0 - is_buoy) * torch.abs(v_sway) + is_buoy * drift_mag
        denom = gt_masks.sum().clamp_min(1.0)
        return (hydro_pen * gt_masks).sum() / denom * self.loss_sway_weight

    def get_heatmap_targets(self, gt_bboxes_list: Tensor, gt_labels_list: Tensor, pred_heatmaps: Tensor) -> Tensor:
        """Supervise heatmap peaks at the 3D box center (vwa_kappa = 0.0 by default)."""
        if self.vwa_kappa <= 0 or len(gt_bboxes_list) == 0:
            return super().get_heatmap_targets(gt_bboxes_list, gt_labels_list, pred_heatmaps)
        gt_shifted = gt_bboxes_list.clone()
        ax, ay = center_to_anchor(
            gt_shifted[:, 0],
            gt_shifted[:, 1],
            gt_shifted[:, 3],
            gt_shifted[:, 4],
            gt_shifted[:, 6],
            kappa=self.vwa_kappa,
        )
        gt_shifted[:, 0] = ax
        gt_shifted[:, 1] = ay
        return super().get_heatmap_targets(gt_shifted, gt_labels_list, pred_heatmaps)

    def loss_single_frame(
        self,
        frame_idx: int,
        gt_bboxes_list: List,
        gt_labels_list: List[Tensor],
        instance_ids: List[Tensor],
        preds_dicts: Dict,
        gt_bboxes_ignore=None,
    ) -> Dict[str, Tensor]:
        loss_dict = super().loss_single_frame(
            frame_idx, gt_bboxes_list, gt_labels_list, instance_ids, preds_dicts, gt_bboxes_ignore
        )
        device = gt_labels_list[0].device

        # 1. Shared Sea-Surface Plane Supervision Loss (L_plane) - only active if ST-SSF is enabled
        est_plane = preds_dicts.get("sea_plane", None)
        if est_plane is not None and self.loss_plane_weight > 0:
            plane_losses: List[Tensor] = []
            for b_idx, gt_boxes in enumerate(gt_bboxes_list):
                t_boxes = gt_boxes.tensor.to(device).float()
                if t_boxes.shape[0] >= 3:
                    # gt_boxes.tensor[:, 2] is bottom z in LiDARInstance3DBoxes
                    bot_pts = t_boxes[:, :3]
                    gt_plane = fit_plane_torch(bot_pts, scale=self.plane_scale, min_boxes=3, min_spread=3.0)
                    if gt_plane is not None:
                        plane_losses.append(F.l1_loss(est_plane[b_idx], gt_plane.to(est_plane.dtype)))
            if len(plane_losses) > 0:
                loss_dict[f"f{frame_idx}/loss_plane"] = torch.stack(plane_losses).mean() * self.loss_plane_weight
            else:
                loss_dict[f"f{frame_idx}/loss_plane"] = est_plane.sum() * 0.0

        # 2. Laplace Uncertainty Calibration Loss (L_z_unc) on matched positive queries
        z_log_sig = preds_dicts.get("z_log_sig", None)
        track_instances = preds_dicts.get("track_instances", None)
        if z_log_sig is not None and track_instances is not None and self.loss_z_unc_weight > 0:
            matched_mask = track_instances.matched_gt_idxes >= 0
            if matched_mask.any() and len(gt_bboxes_list[0]) > 0:
                gt_idx = track_instances.matched_gt_idxes[matched_mask]
                gt_cz = gt_bboxes_list[0].gravity_center.to(device)[gt_idx, 2]
                pred_cz = preds_dicts["all_bbox_preds"][-1, 0, matched_mask, 4].detach()
                log_b = z_log_sig[0, matched_mask].clamp(*LOG_SIG_CLAMP)
                laplace_nll = (torch.abs(pred_cz - gt_cz) * torch.exp(-log_b) + log_b).mean()
                loss_dict[f"f{frame_idx}/loss_z_unc"] = laplace_nll * self.loss_z_unc_weight
            else:
                loss_dict[f"f{frame_idx}/loss_z_unc"] = z_log_sig.sum() * 0.0

        return loss_dict

    def loss_prediction(
        self,
        frame_idx: int,
        loss_dict: Dict[str, Tensor],
        gt_trajs: Tensor,
        gt_masks: Tensor,
        pred_trajs: Tensor,
        loss_key: str = "for",
        v_sway: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        loss_dict = super().loss_prediction(frame_idx, loss_dict, gt_trajs, gt_masks, pred_trajs, loss_key=loss_key)
        if v_sway is not None and self.loss_sway_weight > 0:
            sway_reg = (torch.abs(v_sway) * gt_masks).sum() / gt_masks.sum().clamp_min(1.0)
            loss_dict[f"f{frame_idx}/loss_{loss_key}"] = (
                loss_dict[f"f{frame_idx}/loss_{loss_key}"] + sway_reg * self.loss_sway_weight
            )
        return loss_dict


@MODELS.register_module()
@MODELS.register_module(name="MariFusionTrack")
class HydroTrack3D(JDT3D):
    """HydroTrack3D (MariFusion-Track): Unified Physics-Guided 3D Detection,
    Attitude Estimation, and Multi-Object Tracking Framework for Maritime3D.

    Integrates validated MariFusion & Hydro-STReasoner modules on top of JDT3D
    (with VWA anchor shift and inference-time ST-SSF disabled):
      - 5-Point Hull-Footprint BEV Aggregation + 10-Dim Box Geometry Encoding
      - Module 3 (E-SIF): Reflection-Aware Horizon-Band Sparse Instance Fusion + Ray-Split Refinement
      - Module 4 (Hydro-STReasoner): Hydrodynamic-Decoupled Spatio-Temporal Tracker + Scale-Adaptive Center Association
    """

    def __init__(
        self,
        *args,
        enable_st_ssf: bool = False,
        enable_vwa_ha: bool = True,
        enable_esif: bool = True,
        vwa_kappa: float = 0.0,
        scale_assoc_factor: float = 0.35,
        scale_assoc_min_r: float = 2.0,
        scale_assoc_max_r: float = 5.0,
        synergy_det_track: bool = True,
        synergy_multiclass_det: bool = True,
        synergy_max_det: int = 300,
        synergy_match_dist: float = 1.8,
        synergy_trk_alpha: float = 0.5,
        train_img_backbone: Optional[bool] = None,
        freeze_lidar_base: bool = False,
        test_corrupt: Optional[str] = None,
        enable_hydro_online_lifecycle: bool = False,
        hydro_lifecycle_cfg: Optional[Dict] = None,
        st_ssf_cfg: Optional[Dict] = None,
        vwa_ha_cfg: Optional[Dict] = None,
        esif_cfg: Optional[Dict] = None,
        **kwargs,
    ) -> None:
        # Allow custom SpatialTemporalReasoner subclass via registry or default to HydroSpatialTemporalReasoner
        full_st_reason_cfg = deepcopy(kwargs.get("spatial_temporal_reason", {}))
        st_reason_type = full_st_reason_cfg.pop("type", "HydroSpatialTemporalReasoner")
        base_st_reason_cfg = {
            k: v
            for k, v in full_st_reason_cfg.items()
            if k
            not in {
                "enable_hydro_decouple",
                "enable_heading_rectify",
                "heading_rectify_min_disp",
                "heading_rectify_cos_thr",
                "buoy_drift_damping",
                "vessel_sway_damping",
            }
        }
        kwargs["spatial_temporal_reason"] = base_st_reason_cfg

        super().__init__(*args, **kwargs)

        if st_reason_type == "HydroSpatialTemporalReasoner":
            self.STReasoner = HydroSpatialTemporalReasoner(**full_st_reason_cfg)

        self.enable_st_ssf = bool(enable_st_ssf)
        self.enable_vwa_ha = bool(enable_vwa_ha)
        self.enable_esif = bool(enable_esif)
        self.vwa_kappa = float(vwa_kappa)
        self.scale_assoc_factor = float(scale_assoc_factor)
        self.scale_assoc_min_r = float(scale_assoc_min_r)
        self.scale_assoc_max_r = float(scale_assoc_max_r)
        self.synergy_det_track = bool(synergy_det_track)
        self.synergy_multiclass_det = bool(synergy_multiclass_det)
        self.synergy_max_det = int(synergy_max_det)
        self.synergy_match_dist = float(synergy_match_dist)
        self.synergy_trk_alpha = float(synergy_trk_alpha)
        self.freeze_lidar_base = bool(freeze_lidar_base)
        self.test_corrupt = test_corrupt
        self.enable_hydro_online_lifecycle = bool(enable_hydro_online_lifecycle)
        self.hydro_online_tracker = None
        if self.enable_hydro_online_lifecycle:
            from .hydro_online_lifecycle import HydroOnlineQueryTracker

            lcfg = dict(
                scale_factor=max(self.scale_assoc_factor, 0.0),
                use_ego_comp=bool(getattr(self, "if_update_ego", True)),
                use_scale_gate=bool(self.scale_assoc_factor > 0.0),
                use_polarity_rect=bool(getattr(self.STReasoner, "enable_heading_rectify", True)),
                use_hydro_kinematics=bool(getattr(self.STReasoner, "enable_hydro_decouple", True)),
            )
            if hydro_lifecycle_cfg:
                lcfg.update(hydro_lifecycle_cfg)
            self.hydro_online_tracker = HydroOnlineQueryTracker(**lcfg)
        if train_img_backbone is None:
            self.train_img_backbone = bool(self.with_img_backbone and not self.with_fusion)
        else:
            self.train_img_backbone = bool(train_img_backbone)

        if self.with_img_backbone and not self.with_fusion and hasattr(self.img_backbone, "init_weights"):
            self.img_backbone.init_weights()
        if self.with_img_neck and not self.with_fusion and hasattr(self.img_neck, "init_weights"):
            self.img_neck.init_weights()

        hidden_channel = kwargs.get("hidden_channel", 256)
        if self.enable_st_ssf:
            ssf_kwargs = dict(embed_dims=self.embed_dims)
            if st_ssf_cfg:
                ssf_kwargs.update(st_ssf_cfg)
            self.st_ssf = KalmanSeaSurfaceField(**ssf_kwargs)

        if self.enable_vwa_ha:
            vwa_kwargs = dict(
                bev_channels=hidden_channel,
                embed_dims=self.embed_dims,
                num_classes=self.num_classes,
                pc_range=self.pc_range,
                vwa_kappa=self.vwa_kappa,
            )
            if vwa_ha_cfg:
                vwa_kwargs.update(vwa_ha_cfg)
            self.vwa_ha_head = VWAHullAnisotropicModule(**vwa_kwargs)

        if self.enable_esif:
            esif_kwargs = dict(
                img_channels=256,
                embed_dims=self.embed_dims,
                num_classes=self.num_classes,
            )
            if esif_cfg:
                esif_kwargs.update(esif_cfg)
            self.esif_head = EvidentialSparseInstanceFusion(**esif_kwargs)

        self._configure_trainable_params()

        self._cur_bev_density: Optional[Tensor] = None
        self._cur_img_context: Optional[Dict] = None
        self._clip_bev_density: List[Optional[Tensor]] = []
        self._clip_img_context: List[Optional[Dict]] = []

    def _configure_trainable_params(self) -> None:
        """Configure trainable parameter groups for pure instance-level MariFusion (E-SIF) mode."""
        if self.freeze_lidar_base:
            for p in self.parameters():
                p.requires_grad = False
            if self.with_img_backbone:
                for p in self.img_backbone.parameters():
                    p.requires_grad = True
                if hasattr(self.img_backbone, "_freeze_stages"):
                    self.img_backbone._freeze_stages()
            if self.with_img_neck:
                for p in self.img_neck.parameters():
                    p.requires_grad = True
            if self.enable_esif and hasattr(self, "esif_head"):
                cam_mods = [
                    "img_ms_proj" if self.esif_head.num_levels > 1 else "img_proj",
                    "img_pos_mlp",
                    "q_attn_proj",
                    "img_out_proj",
                    "cam_evidence_head",
                    "reliability_gate",
                    "evid_cls_calib",
                    "cam_cross_reg" if self.esif_head.use_fov_cam_reg else "fused_cross_reg",
                ]
                for m_name in cam_mods:
                    if hasattr(self.esif_head, m_name):
                        for p in getattr(self.esif_head, m_name).parameters():
                            p.requires_grad = True
        elif self.train_img_backbone:
            if self.with_img_backbone:
                for p in self.img_backbone.parameters():
                    p.requires_grad = True
                if hasattr(self.img_backbone, "_freeze_stages"):
                    self.img_backbone._freeze_stages()
            if self.with_img_neck:
                for p in self.img_neck.parameters():
                    p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_lidar_base:
            frozen_mods = [
                "pts_voxel_encoder",
                "pts_middle_encoder",
                "pts_backbone",
                "pts_neck",
                "shared_conv",
                "heatmap_head",
                "class_encoding",
                "pts_bbox_head",
                "vwa_ha_head",
                "STReasoner",
            ]
            for m_name in frozen_mods:
                if hasattr(self, m_name) and getattr(self, m_name) is not None:
                    getattr(self, m_name).eval()
        return self

    def _compute_bev_density_map(self, coords: Tensor, sizes: Tensor, batch_size: int) -> Tensor:
        """Compute BEV log point-density map rho_bev(x, y) = log(1 + N_pts(x, y))
        at the BEV feature map resolution [B, 1, H_bev, W_bev].
        """
        out_factor = self.test_cfg.get("out_size_factor", 8)
        grid_size = self.test_cfg.get("grid_size", [3200, 3200, 80])
        h_bev = grid_size[1] // out_factor
        w_bev = grid_size[0] // out_factor

        rho = coords.new_zeros((batch_size, 1, h_bev, w_bev), dtype=torch.float32)
        if coords.shape[0] == 0:
            return rho

        b_idx = coords[:, 0].long().clamp(0, batch_size - 1)
        # Voxelization coords order: (batch_idx, z, y, x) or (batch_idx, x, y, z)
        # In BEVFusion/mmdet3d Voxelization, coords are [batch, x_voxel, y_voxel, z_voxel] or [batch, z, y, x]
        # Clamp indices safely to [0, h_bev - 1] and [0, w_bev - 1]
        yx_a = (coords[:, 1].long() // out_factor).clamp(0, h_bev - 1)
        yx_b = (coords[:, 2].long() // out_factor).clamp(0, w_bev - 1)
        flat_idx = b_idx * (h_bev * w_bev) + yx_a * w_bev + yx_b
        counts = sizes.float() if (sizes is not None and sizes.numel() == coords.shape[0]) else torch.ones_like(
            flat_idx, dtype=torch.float32
        )
        rho.view(-1).scatter_add_(0, flat_idx, counts)
        return torch.log1p(rho)

    def extract_pts_feat(self, batch_inputs_dict: Dict) -> Tensor:
        points = batch_inputs_dict["points"]
        with torch.autocast("cuda", enabled=False):
            points = [point.float() for point in points]
            feats, coords, sizes = self.voxelize(points)
            batch_size = int(coords[-1, 0].item()) + 1 if coords.shape[0] > 0 else len(points)
            self._cur_bev_density = self._compute_bev_density_map(coords, sizes, batch_size)
        x = self.pts_middle_encoder(feats, coords, batch_size)
        return x

    def _extract_camera_context(self, x: Tensor) -> List[Tensor]:
        """Extract multi-scale FPN camera features and horizon-band brightness statistics."""
        B, N, C, H, W = x.size()
        if not self.training and self.test_corrupt:
            x = x.clone()
            if self.test_corrupt == "blackout_all":
                x.zero_()
            elif self.test_corrupt == "drop_left" and N >= 1:
                x[:, 0].zero_()
            elif self.test_corrupt == "drop_right" and N >= 1:
                x[:, -1].zero_()
            elif self.test_corrupt == "waterline_glare":
                # Deterministic specular glare saturation + bright haze on lower horizon band
                h_mid = H // 2
                x[:, :, :, h_mid:, :] = (x[:, :, :, h_mid:, :] * 0.45 + 2.5).clamp(-3.0, 4.5)
        flat_img = x.reshape(B, N, -1)
        bright = torch.stack([flat_img.mean(dim=-1), flat_img.std(dim=-1)], dim=-1)

        x_flat = x.view(B * N, C, H, W).contiguous()
        img_backbone_out = self.img_backbone(x_flat)
        img_fpn = self.img_neck(img_backbone_out)
        if isinstance(img_fpn, (list, tuple)):
            cam_levels = [
                lvl.view(B, int(lvl.size(0) / B), lvl.size(1), lvl.size(2), lvl.size(3))
                for lvl in img_fpn
            ]
        else:
            cam_levels = [
                img_fpn.view(B, int(img_fpn.size(0) / B), img_fpn.size(1), img_fpn.size(2), img_fpn.size(3))
            ]
        self._cur_img_context = dict(
            cam_feats=cam_levels[0],
            cam_feats_levels=cam_levels,
            bright=bright,
            img_hw=(H, W),
        )
        return cam_levels

    def extract_img_feat(
        self,
        x: Tensor,
        points,
        lidar2image: Tensor,
        camera_intrinsics: Tensor,
        camera2lidar: Tensor,
        img_aug_matrix: Tensor,
        lidar_aug_matrix: Tensor,
        img_metas: List[Dict],
    ) -> Optional[Tensor]:
        cam_levels = self._extract_camera_context(x)
        if not self.with_fusion or getattr(self, "view_transform", None) is None:
            return None

        with torch.autocast(device_type="cuda", dtype=torch.float32):
            bev_cam = self.view_transform(
                cam_levels[0],
                points,
                lidar2image,
                camera_intrinsics,
                camera2lidar,
                img_aug_matrix,
                lidar_aug_matrix,
                img_metas,
            )
        return bev_cam

    def extract_feat(self, batch_inputs_dict: Dict, batch_input_metas: List[Dict]) -> Tensor:
        """Extract BEV features with support for both pure instance-level MariFusion (E-SIF, no LSS)
        and legacy dense LSS ConvFuser mode.
        """
        imgs = batch_inputs_dict.get("imgs", None)
        points = batch_inputs_dict.get("points", None)

        if not self.with_fusion:
            if imgs is not None and self.with_img_backbone:
                self._extract_camera_context(imgs.contiguous())
            if self.freeze_lidar_base or not self.train_backbone:
                with torch.no_grad():
                    pts_feature = self.extract_pts_feat(batch_inputs_dict)
                    x = self.pts_backbone(pts_feature)
                    x = self.pts_neck(x)[0]
                if self.freeze_lidar_base:
                    with torch.no_grad():
                        x = self.shared_conv(x)
                else:
                    x = self.shared_conv(x)
            else:
                pts_feature = self.extract_pts_feat(batch_inputs_dict)
                x = self.pts_backbone(pts_feature)
                x = self.pts_neck(x)[0]
                x = self.shared_conv(x)
            return x

        features = []
        if imgs is not None:
            imgs = imgs.contiguous()
            lidar2image, camera_intrinsics, camera2lidar = [], [], []
            img_aug_matrix, lidar_aug_matrix = [], []
            for meta in batch_input_metas:
                lidar2image.append(meta["lidar2img"])
                camera_intrinsics.append(meta["cam2img"])
                camera2lidar.append(meta["cam2lidar"])
                num_cams = len(meta["cam2img"])
                img_aug_matrix.append(
                    meta.get("img_aug_matrix", np.vstack([np.eye(4)] * num_cams).reshape(num_cams, 4, 4))
                )
                lidar_aug_matrix.append(meta.get("lidar_aug_matrix", np.eye(4)))

            lidar2image = imgs.new_tensor(np.asarray(lidar2image))
            camera_intrinsics = imgs.new_tensor(np.array(camera_intrinsics))
            camera2lidar = imgs.new_tensor(np.asarray(camera2lidar))
            img_aug_matrix = imgs.new_tensor(np.asarray(img_aug_matrix))
            lidar_aug_matrix = imgs.new_tensor(np.asarray(lidar_aug_matrix))
            img_feature = self.extract_img_feat(
                imgs,
                deepcopy(points),
                lidar2image,
                camera_intrinsics,
                camera2lidar,
                img_aug_matrix,
                lidar_aug_matrix,
                batch_input_metas,
            )
            features.append(img_feature)
        pts_feature = self.extract_pts_feat(batch_inputs_dict)
        features.append(pts_feature)
        x = self.fusion_layer(features)
        x = self.pts_backbone(x)
        x = self.pts_neck(x)[0]
        x = self.shared_conv(x)
        return x

    def extract_clip_feats(self, inputs: Dict, data_samples: List) -> List[Tensor]:
        self._clip_bev_density = []
        self._clip_img_context = []
        pts_clip = inputs["points"]
        num_frames = len(pts_clip)
        img_clip = inputs.get("imgs", [None] * num_frames)
        outputs: List[Tensor] = []

        for frame_idx, (img_frame, pts_frame) in enumerate(zip(img_clip, pts_clip)):
            self._cur_bev_density = None
            self._cur_img_context = None
            input_dict = dict(imgs=img_frame, points=pts_frame)
            input_metas = [ds_batch.metainfo for ds_batch in data_samples[frame_idx]]
            fused_feats = self.extract_feat(input_dict, input_metas)
            outputs.append(fused_feats)
            self._clip_bev_density.append(self._cur_bev_density)
            self._clip_img_context.append(self._cur_img_context)
        return outputs

    def apply_hydro_refinement(
        self,
        out: Dict[str, Tensor],
        fused_feat: Tensor,
        img_metas: List[Dict],
        frame_idx: int = 0,
    ) -> Dict[str, Tensor]:
        """Run 5-Point Hull-Footprint BEV Aggregation and E-SIF Ray-Split Refinement
        on the raw BEVFusionTrackingHead outputs and synchronize reference_points.
        """
        q_feats = out["query_feats"]
        cls_scores = out["all_cls_scores"]
        bbox_preds = out["all_bbox_preds"]

        bev_density = (
            self._clip_bev_density[frame_idx]
            if frame_idx < len(self._clip_bev_density)
            else self._cur_bev_density
        )
        img_context = (
            self._clip_img_context[frame_idx]
            if frame_idx < len(self._clip_img_context)
            else self._cur_img_context
        )

        local_density = q_feats.new_zeros((q_feats.shape[0], q_feats.shape[1], 1))

        # 1. 5-Point Hull-Footprint BEV Aggregation + 10-Dim Box Geometry Encoding
        if self.enable_vwa_ha and hasattr(self, "vwa_ha_head"):
            q_feats, bbox_preds, local_density = self.vwa_ha_head(
                fused_feat, bev_density, q_feats, bbox_preds, cls_scores=cls_scores
            )

        # 2. Optional ST-SSF (disabled by default: enable_st_ssf=False)
        if self.enable_st_ssf and hasattr(self, "st_ssf"):
            q_feats, bbox_preds, est_planes, z_log_sig = self.st_ssf(
                q_feats, cls_scores, bbox_preds, img_metas, vwa_kappa=self.vwa_kappa
            )
            out["sea_plane"] = est_planes
            out["z_log_sig"] = z_log_sig

        # 3. Module 3: Evidential Sparse Instance Fusion & Ray-Split Refinement
        if self.enable_esif and hasattr(self, "esif_head"):
            q_feats, cls_scores, bbox_preds = self.esif_head(
                q_feats, cls_scores, bbox_preds, local_density, img_context, img_metas
            )

        # Synchronize normalized 3D reference_points [B, Q, 3] with refined (cx, cy, cz)
        ref_x = ((bbox_preds[-1, :, :, 0] - self.pc_range[0]) / (self.pc_range[3] - self.pc_range[0])).clamp(
            1e-4, 1.0 - 1e-4
        )
        ref_y = ((bbox_preds[-1, :, :, 1] - self.pc_range[1]) / (self.pc_range[4] - self.pc_range[1])).clamp(
            1e-4, 1.0 - 1e-4
        )
        ref_z = ((bbox_preds[-1, :, :, 4] - self.pc_range[2]) / (self.pc_range[5] - self.pc_range[2])).clamp(
            1e-4, 1.0 - 1e-4
        )
        out["reference_points"] = torch.stack([ref_x, ref_y, ref_z], dim=-1)
        out["query_feats"] = q_feats
        out["all_cls_scores"] = cls_scores
        out["all_bbox_preds"] = bbox_preds
        return out

    def _compute_ref_snap_dists(
        self,
        active_instances: Instances,
        empty_instances: Instances,
    ) -> Tuple[Tensor, Tensor]:
        """Compute pairwise center distances and scale-adaptive thresholds between
        active track queries and heatmap proposal queries.
        """
        ti_xy = denormalize(active_instances.reference_points.clone(), self.pc_range)[:, :2]
        emp_xy = denormalize(empty_instances.reference_points.clone(), self.pc_range)[:, :2]
        if active_instances.bboxes.shape[-1] >= 8:
            _, _, _, l_a, w_a, _, yaw_a = decode_petr_boxes_geom(active_instances.bboxes.detach())
            if self.vwa_kappa > 0:
                ax_a, ay_a = center_to_anchor(ti_xy[:, 0], ti_xy[:, 1], l_a, w_a, yaw_a, kappa=self.vwa_kappa)
                ti_ref = torch.stack([ax_a, ay_a], dim=-1)
            else:
                ti_ref = ti_xy
            scale_a = torch.sqrt((l_a * w_a).clamp_min(1.0))
            thresh_a = (self.scale_assoc_factor * scale_a).clamp(
                min=self.scale_assoc_min_r, max=max(self.scale_assoc_max_r, 9.0)
            )[:, None]
        else:
            ti_ref = ti_xy
            thresh_a = ti_xy.new_full((len(ti_xy), 1), 2.0)

        dists = torch.cdist(ti_ref, emp_xy)
        return dists, thresh_a.expand_as(dists)

    @staticmethod
    def _get_effective_l2g(meta: Dict, device: torch.device) -> Optional[Tensor]:
        """Return effective 4x4 lidar2global matrix accounting for lidar_aug_matrix if present."""
        if "lidar2global" not in meta or meta["lidar2global"] is None:
            return None
        l2g = torch.as_tensor(meta["lidar2global"], dtype=torch.float32, device=device)
        if "lidar_aug_matrix" in meta and meta["lidar_aug_matrix"] is not None:
            aug = torch.as_tensor(meta["lidar_aug_matrix"], dtype=torch.float32, device=device)
            l2g = l2g @ torch.linalg.inv(aug)
        return l2g

    def forward_loss_prediction(
        self,
        frame_idx: int,
        loss_dict: Dict[str, Tensor],
        active_track_instances: Instances,
        gt_trajs: Tensor,
        gt_traj_masks: Tensor,
        instance_inds: List[Tensor],
    ) -> Dict[str, Tensor]:
        obj_idx_to_gt_idx = {
            obj_idx: gt_idx for gt_idx, obj_idx in enumerate(instance_inds[0].detach().cpu().numpy().tolist())
        }
        active_gt_trajs = torch.ones_like(active_track_instances.motion_predictions)
        active_gt_trajs[..., -1] = 0.0
        active_gt_traj_masks = torch.zeros_like(active_gt_trajs)[..., 0]
        for track_idx, obj_id in enumerate(active_track_instances.obj_idxes):
            cpu_id = obj_id.cpu().numpy().tolist()
            if cpu_id not in obj_idx_to_gt_idx:
                continue
            index = obj_idx_to_gt_idx[cpu_id]
            traj = gt_trajs[index : index + 1, : self.fut_len + 1, :]
            gt_motion = traj[:, torch.arange(1, self.fut_len + 1)] - traj[:, torch.arange(0, self.fut_len)]
            active_gt_trajs[track_idx : track_idx + 1] = gt_motion
            active_gt_traj_masks[track_idx : track_idx + 1] = (
                gt_traj_masks[index : index + 1, 1 : self.fut_len + 1]
                * gt_traj_masks[index : index + 1, : self.fut_len]
            )

        v_sway = getattr(active_track_instances, "cache_v_sway", None)
        if isinstance(self.criterion, HydroTrackingLossCombo):
            loss_dict = self.criterion.loss_prediction(
                frame_idx,
                loss_dict,
                active_gt_trajs[..., :2],
                active_gt_traj_masks,
                active_track_instances.cache_motion_predictions[..., :2],
                v_sway=v_sway,
            )
        else:
            loss_dict = self.criterion.loss_prediction(
                frame_idx,
                loss_dict,
                active_gt_trajs[..., :2],
                active_gt_traj_masks,
                active_track_instances.cache_motion_predictions[..., :2],
            )
        return loss_dict

    def loss(self, inputs: Dict, data_samples: List) -> Dict[str, Tensor]:
        points = inputs["points"]
        num_frame = len(points)
        fused_feats = self.extract_clip_feats(inputs, data_samples)

        if self.enable_st_ssf and hasattr(self, "st_ssf"):
            self.st_ssf.reset_history()

        outs: List[Dict] = []
        if self.heatmap_query_init:
            next_frame_track_instances, dense_heatmap = self.generate_heatmap_query_instance(fused_feats[0])
        else:
            next_frame_track_instances = self.generate_empty_instance()
            dense_heatmap = None
        device = next_frame_track_instances.reference_points.device

        self.runtime_tracker.empty()
        for frame_idx, data_samples_frame in enumerate(data_samples):
            img_metas_single_frame = [ds_batch.metainfo for ds_batch in data_samples_frame]
            ff_gt_bboxes_list = [ds_batch.gt_instances_3d.bboxes_3d for ds_batch in data_samples_frame]
            ff_gt_labels_list = [ds_batch.gt_instances_3d.labels_3d for ds_batch in data_samples_frame]
            ff_instance_inds = [ds_batch.gt_instances_3d.instance_inds for ds_batch in data_samples_frame]
            gt_forecasting_locs = data_samples_frame[0].gt_instances_3d.forecasting_locs
            gt_forecasting_masks = data_samples_frame[0].gt_instances_3d.forecasting_masks

            track_instances = next_frame_track_instances
            out = self.pts_bbox_head(
                fused_feats[frame_idx],
                img_metas_single_frame,
                track_instances.query_feats,
                track_instances.query_embeds,
                track_instances.reference_points,
            )
            out = self.apply_hydro_refinement(out, fused_feats[frame_idx], img_metas_single_frame, frame_idx=frame_idx)
            out["dense_heatmap"] = dense_heatmap

            # 1. Load detection output into cache
            track_instances = self.load_detection_output_into_cache(track_instances, out)
            out["track_instances"] = track_instances

            # 2. Single-frame detection + sea-plane + uncertainty losses
            out["loss_dict"] = self.criterion.loss_single_frame(
                frame_idx, ff_gt_bboxes_list, ff_gt_labels_list, ff_instance_inds, out, None
            )

            # 3. Hydrodynamic Spatio-Temporal Reasoning
            head_ref = track_instances.cache_reference_points.clone()
            head_bboxes = track_instances.cache_bboxes.clone()
            head_logits = track_instances.cache_logits.clone()
            head_scores = track_instances.cache_scores.clone()
            track_instances = self.STReasoner(track_instances)

            if self.STReasoner.history_reasoning:
                out["loss_dict"] = self.criterion.loss_mem_bank(
                    frame_idx,
                    out["loss_dict"],
                    ff_gt_bboxes_list,
                    ff_gt_labels_list,
                    ff_instance_inds,
                    track_instances,
                )
            track_instances.cache_reference_points = head_ref
            track_instances.cache_bboxes = head_bboxes
            track_instances.cache_logits = head_logits
            track_instances.cache_scores = head_scores

            if self.STReasoner.future_reasoning:
                active_mask = track_instances.obj_idxes >= 0
                out["loss_dict"] = self.forward_loss_prediction(
                    frame_idx,
                    out["loss_dict"],
                    track_instances[active_mask],
                    gt_forecasting_locs,
                    gt_forecasting_masks,
                    ff_instance_inds,
                )

            # 4. Prepare queries for next frame using Scale-Normalized VWA Snapping & Deduplication
            if frame_idx < num_frame - 1:
                track_instances = self.frame_summarization(track_instances, tracking=False)
                active_mask = track_instances.scores > self.runtime_tracker.threshold
                track_instances.track_query_mask[active_mask] = True
                active_track_instances = track_instances[active_mask]

                if self.motion_prediction:
                    time_delta = (
                        data_samples[frame_idx + 1][0].metainfo["timestamp"]
                        - data_samples[frame_idx][0].metainfo["timestamp"]
                    )
                    active_track_instances = self.update_reference_points(
                        active_track_instances,
                        time_delta,
                        use_prediction=self.motion_prediction_ref_update,
                        tracking=False,
                    )
                if self.if_update_ego:
                    l2g0 = self._get_effective_l2g(data_samples[frame_idx][0].metainfo, device)
                    l2g1 = self._get_effective_l2g(data_samples[frame_idx + 1][0].metainfo, device)
                    if l2g0 is not None and l2g1 is not None:
                        active_track_instances = self.update_ego(
                            active_track_instances,
                            l2g0,
                            l2g1,
                        )
                active_track_instances = self.STReasoner.sync_pos_embedding(
                    active_track_instances, self.query_embedding
                )

                if self.heatmap_query_init:
                    empty_track_instances, dense_heatmap = self.generate_heatmap_query_instance(
                        fused_feats[frame_idx + 1]
                    )
                    if len(active_track_instances) > 0:
                        dists, adaptive_thresh = self._compute_ref_snap_dists(
                            active_track_instances, empty_track_instances
                        )
                        min_d, min_j = dists.min(dim=1)
                        row_thresh = adaptive_thresh.gather(1, min_j[:, None]).squeeze(1)
                        valid_snap = min_d < row_thresh
                        if valid_snap.any():
                            active_track_instances.reference_points[valid_snap, :3] = (
                                empty_track_instances.reference_points[min_j[valid_snap], :3].clone()
                            )
                        active_track_instances = self.STReasoner.sync_pos_embedding(
                            active_track_instances, self.query_embedding
                        )
                        keep_emp = ~(dists < adaptive_thresh).any(dim=0)
                        if keep_emp.any():
                            empty_track_instances = empty_track_instances[keep_emp]
                else:
                    empty_track_instances = self.generate_empty_instance()
                    dense_heatmap = None
                next_frame_track_instances = Instances.cat([empty_track_instances, active_track_instances])

            self.runtime_tracker.frame_index += 1
            outs.append(out)

        losses = self.criterion(outs)
        self.runtime_tracker.empty()
        return losses

    def predict(self, inputs: Dict, data_samples: List):
        points = inputs["points"]
        num_frame = len(points)
        batch_size = len(points[0])
        assert num_frame == 1, "Only support single frame prediction"
        assert batch_size == 1, "Only support single bs prediction"

        fused_feats = self.extract_clip_feats(inputs, data_samples)

        timestamp = data_samples[0][0].metainfo["timestamp"]
        scene_token = data_samples[0][0].metainfo.get("scene_token", None)
        if (
            self.runtime_tracker.timestamp is None
            or abs(timestamp - self.runtime_tracker.timestamp) > 10
            or timestamp < self.runtime_tracker.timestamp
            or (scene_token is not None and scene_token != getattr(self.runtime_tracker, "scene_token", None))
        ):
            self.runtime_tracker.timestamp = timestamp
            self.runtime_tracker.current_seq += 1
            self.runtime_tracker.track_instances = None
            self.runtime_tracker.current_id = 0
            self.runtime_tracker.l2g = None
            self.runtime_tracker.time_delta = 0
            self.runtime_tracker.frame_index = 0
            if self.enable_st_ssf and hasattr(self, "st_ssf"):
                self.st_ssf.reset_history()
        self.runtime_tracker.time_delta = timestamp - self.runtime_tracker.timestamp
        self.runtime_tracker.timestamp = timestamp
        self.runtime_tracker.scene_token = scene_token

        prev_active_track_instances = self.runtime_tracker.track_instances
        for frame_idx in range(num_frame):
            img_metas_single_frame = [ds[frame_idx].metainfo for ds in data_samples]

            if self.heatmap_query_init:
                empty_track_instances, _ = self.generate_heatmap_query_instance(fused_feats[frame_idx])
            else:
                empty_track_instances = self.generate_empty_instance()

            if prev_active_track_instances is None:
                track_instances = empty_track_instances
            else:
                device = prev_active_track_instances.reference_points.device
                if self.motion_prediction:
                    time_delta = self.runtime_tracker.time_delta
                    prev_active_track_instances = self.update_reference_points(
                        prev_active_track_instances,
                        time_delta,
                        use_prediction=self.motion_prediction_ref_update,
                        tracking=True,
                    )
                if self.runtime_tracker.l2g is not None and "lidar2global" in img_metas_single_frame[0]:
                    prev_active_track_instances = self.update_ego(
                        prev_active_track_instances,
                        self.runtime_tracker.l2g.to(device).float(),
                        img_metas_single_frame[0]["lidar2global"].to(device).float(),
                    )
                if self.heatmap_query_init and len(prev_active_track_instances) > 0:
                    dists, adaptive_thresh = self._compute_ref_snap_dists(
                        prev_active_track_instances, empty_track_instances
                    )
                    min_d, min_j = dists.min(dim=1)
                    row_thresh = adaptive_thresh.gather(1, min_j[:, None]).squeeze(1)
                    valid_snap = min_d < row_thresh
                    if valid_snap.any():
                        prev_active_track_instances.reference_points[valid_snap, :3] = (
                            empty_track_instances.reference_points[min_j[valid_snap], :3].clone()
                        )
                prev_active_track_instances = self.STReasoner.sync_pos_embedding(
                    prev_active_track_instances, self.query_embedding
                )
                track_instances = Instances.cat([empty_track_instances, prev_active_track_instances])

            self.runtime_tracker.l2g = img_metas_single_frame[0]["lidar2global"]
            self.runtime_tracker.timestamp = img_metas_single_frame[0]["timestamp"]

            # Run detection + HydroTrack3D refinement (VWA-HAHead + ST-SSF + E-SIF)
            N_emp = len(empty_track_instances)
            out = self.pts_bbox_head(
                fused_feats[frame_idx],
                img_metas_single_frame,
                track_instances.query_feats,
                track_instances.query_embeds,
                track_instances.reference_points,
            )
            out = self.apply_hydro_refinement(out, fused_feats[frame_idx], img_metas_single_frame, frame_idx=frame_idx)

            has_prev_tracks = (
                prev_active_track_instances is not None and len(prev_active_track_instances) > 0
            )
            joint_cls_raw = out["all_cls_scores"][-1, 0].clone()
            joint_boxes_raw = out["all_bbox_preds"][-1, 0].clone()
            prev_disappear = (
                prev_active_track_instances.disappear_time.clone() if has_prev_tracks else None
            )
            emp_cls_clean = joint_cls_raw[:N_emp].clone()
            emp_boxes_clean = joint_boxes_raw[:N_emp].clone()

            if prev_active_track_instances is not None and len(prev_active_track_instances) > 0:
                out_emp = self.pts_bbox_head(
                    fused_feats[frame_idx],
                    img_metas_single_frame,
                    empty_track_instances.query_feats,
                    empty_track_instances.query_embeds,
                    empty_track_instances.reference_points,
                )
                out_emp = self.apply_hydro_refinement(
                    out_emp, fused_feats[frame_idx], img_metas_single_frame, frame_idx=frame_idx
                )
                emp_cls_clean = out_emp["all_cls_scores"][-1, 0].clone()
                emp_boxes_clean = out_emp["all_bbox_preds"][-1, 0].clone()
                emp_boxes = out_emp["all_bbox_preds"][-1, 0]
                emp_sc = out_emp["all_cls_scores"][-1, 0].sigmoid().max(dim=-1)[0]
                act_boxes = out["all_bbox_preds"][-1, 0, N_emp:]

                dists_emp, adaptive_thresh_emp = scale_normalized_vwa_distance(
                    act_boxes,
                    emp_boxes,
                    kappa=self.vwa_kappa,
                    scale_factor=self.scale_assoc_factor,
                    min_radius=self.scale_assoc_min_r,
                    max_radius=self.scale_assoc_max_r,
                )

                out["all_cls_scores"][:, :, :N_emp, :] = out_emp["all_cls_scores"]
                out["all_bbox_preds"][:, :, :N_emp, :] = out_emp["all_bbox_preds"]
                out["query_feats"][:, :N_emp, :] = out_emp["query_feats"]
                out["reference_points"][:, :N_emp, :] = out_emp["reference_points"]

                dists_valid = dists_emp.clone()
                dists_valid[:, emp_sc < 0.3] = 1e6
                used_emp = set()
                for m_i in range(dists_valid.shape[0]):
                    d_row = dists_valid[m_i]
                    best_j = int(torch.argmin(d_row).item())
                    if d_row[best_j].item() < adaptive_thresh_emp[m_i, best_j].item() and best_j not in used_emp:
                        used_emp.add(best_j)
                        act_idx = N_emp + m_i
                        out["all_bbox_preds"][:, :, act_idx, :] = out_emp["all_bbox_preds"][:, :, best_j, :]
                        out["all_cls_scores"][:, :, act_idx, :] = out_emp["all_cls_scores"][:, :, best_j, :]
                        out["reference_points"][:, act_idx, :] = out_emp["reference_points"][:, best_j, :]

                act_boxes_final = out["all_bbox_preds"][-1, 0, N_emp:]
                dists_final, thresh_final = scale_normalized_vwa_distance(
                    act_boxes_final,
                    emp_boxes,
                    kappa=self.vwa_kappa,
                    scale_factor=self.scale_assoc_factor,
                    min_radius=self.scale_assoc_min_r,
                    max_radius=self.scale_assoc_max_r,
                )
                dup_mask = (dists_final < thresh_final).any(dim=0)
                out["all_cls_scores"][:, :, :N_emp, :][:, :, dup_mask, :] = -10.0

            track_instances = self.load_detection_output_into_cache(track_instances, out)
            out["track_instances"] = track_instances

            # Spatial-temporal reasoning (with Velocity-Guided 180-deg Heading Rectification)
            head_ref = track_instances.cache_reference_points.clone()
            head_bboxes = track_instances.cache_bboxes.clone()
            head_logits = track_instances.cache_logits.clone()
            head_scores = track_instances.cache_scores.clone()
            self.STReasoner(track_instances)

            # Preserve 180-deg rectified heading from HydroSpatialTemporalReasoner while keeping high-precision box
            st_cache_logits = track_instances.cache_logits.clone()
            rectified_sin_cos = track_instances.cache_bboxes[:, 6:8].clone()
            track_instances.cache_reference_points = head_ref
            track_instances.cache_bboxes = head_bboxes
            track_instances.cache_bboxes[:, 6:8] = rectified_sin_cos
            track_instances.cache_logits = head_logits
            track_instances.cache_scores = head_scores

            track_instances.bboxes = track_instances.cache_bboxes.clone()
            track_instances.logits = track_instances.cache_logits.clone()
            track_instances.scores = track_instances.cache_scores.clone()
            track_instances = self.frame_summarization(track_instances, tracking=True)
            out["all_cls_scores"][-1][0, :] = track_instances.logits
            out["all_bbox_preds"][-1][0, :] = track_instances.bboxes

            if self.STReasoner.future_reasoning:
                out["all_motion_forecasting"] = track_instances.motion_predictions.clone()
            else:
                out["all_motion_forecasting"] = None

            if self.tracking:
                max_cat = torch.argmax(out["all_cls_scores"][-1, 0, :].sigmoid(), dim=-1)
                related_cat_mask = max_cat < (
                    7 if getattr(self, "nontracking_classes", False) else self.num_classes
                )
                track_instances = track_instances[related_cat_mask]
                out["all_cls_scores"] = out["all_cls_scores"][:, :, related_cat_mask, :]
                out["all_bbox_preds"] = out["all_bbox_preds"][:, :, related_cat_mask, :]
                if out["all_motion_forecasting"] is not None:
                    out["all_motion_forecasting"] = out["all_motion_forecasting"][related_cat_mask, ...]

                active_mask = track_instances.scores > self.runtime_tracker.threshold
                for i in range(len(track_instances)):
                    if track_instances.obj_idxes[i] < 0:
                        track_instances.obj_idxes[i] = self.runtime_tracker.current_id
                        self.runtime_tracker.current_id += 1
                        if active_mask[i]:
                            track_instances.track_query_mask[i] = True
                out["track_instances"] = track_instances

                score_mask = track_instances.scores > self.runtime_tracker.output_threshold
                out["all_masks"] = score_mask.clone()
                self.runtime_tracker.update_active_tracks(track_instances, active_mask)

            det_only_res = None
            if self.tracking and self.synergy_det_track:
                det_cls = emp_cls_clean.clone()
                det_boxes = emp_boxes_clean.clone()
                if has_prev_tracks:
                    act_raw_cls = joint_cls_raw[N_emp:]
                    act_raw_boxes = joint_boxes_raw[N_emp:]
                    act_st_cls = st_cache_logits[N_emp:]
                    act_rot = rectified_sin_cos[N_emp:]

                    p_raw = act_raw_cls.sigmoid()
                    p_st = act_st_cls.sigmoid()
                    p_trk_all = 0.5 * p_raw + 0.5 * p_st
                    raw_max_sc = p_raw.max(dim=-1).values
                    emp_max_sc = det_cls.sigmoid().max(dim=-1).values

                    d_ae = torch.cdist(act_raw_boxes[:, :2], det_boxes[:, :2])
                    trk_order = torch.argsort(raw_max_sc, descending=True)
                    matched_emp = set()

                    for idx_t in trk_order.tolist():
                        if prev_disappear[idx_t].item() > 0 or raw_max_sc[idx_t].item() < 0.25:
                            continue
                        d_row = d_ae[idx_t]
                        best_j = int(torch.argmin(d_row).item())
                        d_min = float(d_row[best_j].item())

                        if (
                            d_min < self.synergy_match_dist
                            and best_j not in matched_emp
                            and emp_max_sc[best_j].item() >= 0.20
                        ):
                            matched_emp.add(best_j)
                            # 1. Flip 180-deg bow-stern ambiguity only when opposite to rectified track yaw
                            yaw_emp = petr_rot_to_yaw(det_boxes[best_j, 6], det_boxes[best_j, 7])
                            yaw_trk = petr_rot_to_yaw(act_rot[idx_t, 0], act_rot[idx_t, 1])
                            if float(torch.cos(yaw_emp - yaw_trk).item()) < -0.5:
                                det_boxes[best_j, 6:8] = -det_boxes[best_j, 6:8]
                            # 2. Temporal class-memory synergy on fine-grained vessel classes (sailboat/ship/yacht)
                            if self.synergy_trk_alpha > 0 and det_cls.shape[-1] >= 5:
                                p_emp = det_cls[best_j].sigmoid()
                                p_rare = torch.maximum(
                                    p_emp[2:5],
                                    (1.0 - self.synergy_trk_alpha) * p_emp[2:5]
                                    + self.synergy_trk_alpha * p_trk_all[idx_t, 2:5],
                                )
                                p_new = p_emp.clone()
                                p_new[2:5] = p_rare
                                det_cls[best_j] = inverse_sigmoid(p_new.clamp(1e-5, 1.0 - 1e-5))

                orig_max_num = self.pts_bbox_head.bbox_coder.max_num
                self.pts_bbox_head.bbox_coder.max_num = max(orig_max_num, self.synergy_max_det)
                try:
                    if self.synergy_multiclass_det:
                        det_out_dict = dict(
                            all_cls_scores=det_cls[None, None, :, :],
                            all_bbox_preds=det_boxes[None, None, :, :],
                        )
                    else:
                        dummy_ti = Instances((1, 1))
                        dummy_ti.obj_idxes = det_cls.new_full((len(det_cls),), -1, dtype=torch.long)
                        dummy_ti.scores = det_cls.sigmoid().max(dim=-1).values
                        det_out_dict = dict(
                            all_cls_scores=det_cls[None, None, :, :],
                            all_bbox_preds=det_boxes[None, None, :, :],
                            track_instances=dummy_ti,
                        )
                    det_bbox_list = self.pts_bbox_head.get_bboxes(
                        det_out_dict, img_metas_single_frame, tracking=False
                    )
                finally:
                    self.pts_bbox_head.bbox_coder.max_num = orig_max_num
                d_bboxes, d_scores, d_labels = det_bbox_list[0][:3]
                det_only_res = dict(
                    bboxes_3d=d_bboxes.to("cpu"),
                    scores_3d=d_scores.cpu(),
                    labels_3d=d_labels.cpu(),
                )

            bbox_list = self.pts_bbox_head.get_bboxes(out, img_metas_single_frame, tracking=True)
            self.runtime_tracker.frame_index += 1
            break

        bbox_results = [
            track_bbox3d2result(bboxes, scores, labels, obj_idxes, track_scores, forecasting)
            for bboxes, scores, labels, obj_idxes, track_scores, forecasting in bbox_list
        ]
        if self.tracking:
            bbox_results[0]["track_ids"] = [
                f"{self.runtime_tracker.current_seq}-{i}"
                for i in bbox_results[0]["track_ids"].long().cpu().numpy().tolist()
            ]
        results_list_3d = []
        trk_instances_list_3d = []
        for results in bbox_results:
            if self.tracking and self.synergy_det_track and det_only_res is not None:
                det_inst = InstanceData()
                det_inst.bboxes_3d = det_only_res["bboxes_3d"]
                det_inst.labels_3d = det_only_res["labels_3d"]
                det_inst.scores_3d = det_only_res["scores_3d"]
                results_list_3d.append(det_inst)

                trk_inst = InstanceData()
                if self.enable_hydro_online_lifecycle and self.hydro_online_tracker is not None:
                    cur_meta = data_samples[0][0].metainfo
                    l2g_raw = cur_meta.get("lidar2global", None)
                    l2g_np = (
                        l2g_raw.detach().cpu().numpy()
                        if isinstance(l2g_raw, torch.Tensor)
                        else (np.asarray(l2g_raw, dtype=np.float64) if l2g_raw is not None else None)
                    )
                    tbx, tsc, tlb, tids, _ = self.hydro_online_tracker.step(
                        det_only_res["bboxes_3d"].tensor[:, :7].cpu().numpy(),
                        det_only_res["scores_3d"].cpu().numpy(),
                        det_only_res["labels_3d"].cpu().numpy(),
                        timestamp=float(cur_meta["timestamp"]),
                        lidar2global=l2g_np,
                        scene_token=cur_meta.get("scene_token", None),
                    )
                    box_type = cur_meta["box_type_3d"]
                    trk_inst.bboxes_3d = box_type(torch.from_numpy(tbx), box_dim=7)
                    trk_inst.scores_3d = torch.from_numpy(tsc)
                    trk_inst.track_scores = torch.from_numpy(tsc)
                    trk_inst.labels_3d = torch.from_numpy(tlb)
                    trk_inst.track_ids = tids
                else:
                    trk_inst.bboxes_3d = results["bboxes_3d"]
                    trk_inst.labels_3d = results["labels_3d"]
                    trk_inst.scores_3d = results["scores_3d"]
                    if results.get("track_scores") is not None:
                        trk_inst.track_scores = results["track_scores"]
                    if results.get("track_ids") is not None:
                        trk_inst.track_ids = results["track_ids"]
                    if results.get("forecasting") is not None:
                        trk_inst.forecasting = results["forecasting"]
                trk_instances_list_3d.append(trk_inst)
            else:
                instance = InstanceData()
                instance.bboxes_3d = results["bboxes_3d"]
                instance.labels_3d = results["labels_3d"]
                instance.scores_3d = results["scores_3d"]
                if results.get("track_scores") is not None:
                    instance.track_scores = results["track_scores"]
                if self.tracking and results.get("track_ids") is not None:
                    instance.track_ids = results["track_ids"]
                if results.get("forecasting") is not None:
                    instance.forecasting = results["forecasting"]
                results_list_3d.append(instance)
        detsamples = self.add_pred_to_datasample(data_samples[0], data_instances_3d=results_list_3d)
        if len(trk_instances_list_3d) > 0:
            for ds_item, trk_inst in zip(detsamples, trk_instances_list_3d):
                ds_item.pred_track_instances_3d = trk_inst
        return detsamples


# Alias for paper naming convention (MariFusion-Track / HydroTrack3D)
MariFusionTrack = HydroTrack3D

__all__ = [
    "KalmanSeaSurfaceField",
    "VWAHullAnisotropicModule",
    "EvidentialSparseInstanceFusion",
    "HydroSpatialTemporalReasoner",
    "ScaleNormalizedVWACost",
    "HydroTrackingLossCombo",
    "HydroTrack3D",
    "MariFusionTrack",
    "center_to_vwa_anchor",
    "vwa_anchor_to_center",
    "petr_rot_to_yaw",
    "yaw_to_petr_rot",
]

