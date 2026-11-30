# -*- coding: utf-8 -*-
"""Plug-and-Play ROW-Fusion (Section IV-C) on top of standalone CenterPoint.

Implements the exact TPAMI Section IV-C Ray-Orthogonal Waterline Fusion module
on a standalone CenterPoint LiDAR detector (without any unpublished Sea-Surface
supervision), verifying plug-and-play generality across both dense detectors
and end-to-end trackers:
  1. 5-Point Hull-Conforming BEV Instance Encoding + local log point density rho_bar.
  2. Waterline-Truncated 4x4 RoI Masked Cross-Attention across 2-level FPN.
  3. Dirichlet Evidential Uncertainty Head (alpha = Softplus(MLP) + 1, u_cam = K / sum(alpha))
     with 6-dim diagnostic gate [v_fov, mu_illum, sigma_illum, rho_bar, u_cam, r / 160]
     and strict I(v_fov > 0) fallback outside the stereo field of view.
  4. Ray-Orthogonal Decoupled Refinement (LiDAR-only radial + height conditioned on rho_bar;
     fused tangential + log-size + heading + quality calibration).

Supports controlled ablation flags (all defaulting to full ROW-Fusion for 100%
backward compatibility with existing checkpoints):
  - fusion_mode: 'row' (default), 'naive_concat', 'cross_attn_coupled'
  - use_hull5pt: True (default) or False (center-only BEV sampling)
  - use_evidential_gate: True (default) or False (fixed FoV gate = 1)
  - use_ray_orthogonal: True (default) or False (coupled radial regression from fused)
"""
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mmdet3d.registry import MODELS
from .mari_fusion import (
    MariFusionCenterPoint,
    RaySplitFusionRefineHead,
    _corners,
    _mlp,
    refine_losses,
    refine_predictions,
)


def _compute_bev_density(
    points_list: List[Tensor],
    pc_range: List[float],
    bev_h: int,
    bev_w: int,
    device: torch.device,
) -> Tensor:
    """Compute per-frame BEV log point-density map rho = log(1 + N_pts) of shape [B, 1, H, W]."""
    x0, y0, _, x1, y1, _ = pc_range
    B = len(points_list)
    rho = torch.zeros((B, 1, bev_h, bev_w), dtype=torch.float32, device=device)
    for b_idx, pts in enumerate(points_list):
        if pts is None or pts.numel() == 0:
            continue
        px, py = pts[:, 0], pts[:, 1]
        ix = ((px - x0) / (x1 - x0) * bev_w).long()
        iy = ((py - y0) / (y1 - y0) * bev_h).long()
        valid = (ix >= 0) & (ix < bev_w) & (iy >= 0) & (iy < bev_h)
        if valid.any():
            flat_idx = iy[valid] * bev_w + ix[valid]
            counts = torch.bincount(flat_idx, minlength=bev_h * bev_w).float()
            rho[b_idx, 0] = torch.log1p(counts.view(bev_h, bev_w))
    return rho


@MODELS.register_module()
class ROWFusionRefineHead(RaySplitFusionRefineHead):
    """Exact TPAMI Section IV-C ROW-Fusion plug-in refinement head for CenterPoint."""

    def __init__(
        self,
        *args,
        hidden: int = 256,
        num_classes: int = 5,
        fusion_mode: str = "row",
        use_hull5pt: bool = True,
        use_evidential_gate: bool = True,
        use_ray_orthogonal: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(*args, hidden=hidden, num_classes=num_classes, **kwargs)
        self.fusion_mode = str(fusion_mode)
        self.use_hull5pt = bool(use_hull5pt)
        self.use_evidential_gate = bool(use_evidential_gate)
        self.use_ray_orthogonal = bool(use_ray_orthogonal)
        # Dirichlet evidence head: alpha = Softplus(MLP(f_cam)) + 1, u_cam = K / sum(alpha)
        self.evid_head = _mlp(hidden, hidden // 2, num_classes, n=2)
        # 6-dim diagnostic gate: [v_fov, mu_illum, sigma_illum, rho_bar, u_cam, r_norm]
        self.row_gate = _mlp(6, 64, 1, n=2)
        # LiDAR-only radial & height refinement conditioned on [q_bev, rho_bar]
        self.row_lidar_reg = _mlp(hidden + 1, hidden // 2, 2, n=2)
        nn.init.zeros_(self.row_lidar_reg[-1].weight)
        nn.init.zeros_(self.row_lidar_reg[-1].bias)
        self._cur_rho_map: Optional[Tensor] = None

    def _sample_rho_5pt(self, rho_map: Tensor, b: Tensor) -> Tensor:
        """Sample mean log point density rho_bar over 5 canonical hull points (or center-only) -> [n, 1]."""
        if self.use_hull5pt:
            pts = torch.cat([b[:, None, :2], _corners(b)[:, :4, :2]], dim=1)  # [n, 5, 2]
        else:
            pts = b[:, None, :2]  # [n, 1, 2]
        x0, y0, _, x1, y1, _ = self.pc_range
        g = torch.stack(
            [(pts[..., 0] - x0) / (x1 - x0) * 2.0 - 1.0, (pts[..., 1] - y0) / (y1 - y0) * 2.0 - 1.0],
            dim=-1,
        )
        smp = F.grid_sample(rho_map[None].float(), g[None], align_corners=False)[0, 0]
        return smp.mean(dim=-1, keepdim=True)

    def _bev_feat_ablatable(self, bev: Tensor, b: Tensor) -> Tensor:
        """5-point hull BEV sampling (default) or center-only BEV sampling repeated 5x."""
        if self.use_hull5pt:
            return self._bev_feat(bev, b)
        pts = b[:, None, :2]  # [n, 1, 2]
        x0, y0, _, x1, y1, _ = self.pc_range
        g = torch.stack(
            [(pts[..., 0] - x0) / (x1 - x0) * 2.0 - 1.0, (pts[..., 1] - y0) / (y1 - y0) * 2.0 - 1.0],
            dim=-1,
        )
        f = F.grid_sample(bev[None].float(), g[None], align_corners=False)[0]  # [C, n, 1]
        f1 = f[:, :, 0].permute(1, 0)  # [n, C]
        return f1.repeat(1, 5)

    def _img_feat_mean_pool(self, feats, meta, b, img_hw):
        """Naive instance mean-pooling over projected 4x4 box RoI (no cross-attention)."""
        n, G = b.shape[0], self.grid
        H, W = img_hw
        out, frac = [], []
        cor = _corners(b)
        for v in range(feats[0].shape[0]):
            uv, d = self._project(cor.reshape(-1, 3), meta, v)
            uv, d = uv.view(n, 8, 2), d.view(n, 8)
            ok_c = d > 0.5
            big = torch.full_like(uv[..., 0], 1e6)
            umin = torch.where(ok_c, uv[..., 0], big).min(1).values
            umax = torch.where(ok_c, uv[..., 0], -big).max(1).values
            vmin = torch.where(ok_c, uv[..., 1], big).min(1).values
            vmax = torch.where(ok_c, uv[..., 1], -big).max(1).values
            du = (umax - umin) * self.widen
            u0, u1 = umin - du, umax + du
            v0, v1 = vmin - (vmax - vmin) * self.widen, vmax + self.wl_margin
            lin = (torch.arange(G, device=b.device).float() + 0.5) / G
            gu = (u0[:, None] + (u1 - u0)[:, None] * lin[None])[:, None, :].expand(n, G, G).reshape(n, G * G)
            gv = (v0[:, None] + (v1 - v0)[:, None] * lin[None])[:, :, None].expand(n, G, G).reshape(n, G * G)
            valid = (ok_c.sum(1) >= 4)[:, None] & (gu >= 0) & (gu < W) & (gv >= 0) & (gv < H)
            gu = torch.nan_to_num(gu).clamp(-W, 2 * W)
            gv = torch.nan_to_num(gv).clamp(-H, 2 * H)
            grid = torch.stack([gu / W * 2 - 1, gv / H * 2 - 1], -1)
            smp = [
                F.grid_sample(f[v : v + 1].float(), grid[None], align_corners=False)[0].permute(1, 2, 0)
                for f in feats[: self.num_levels]
            ]
            k = self.img_proj(torch.cat(smp, -1)) * valid[..., None]
            cnt = valid.float().sum(1, keepdim=True).clamp_min(1.0)
            pooled = self.img_out(k.sum(1) / cnt)
            out.append(pooled)
            frac.append(valid.float().mean(1))
        return torch.stack(out, 0), torch.stack(frac, 0)

    def forward(
        self,
        props: List[Tensor],
        scores: List[Tensor],
        labels: List[Tensor],
        bev: Tensor,
        img_feats: Optional[List[Tensor]],
        metas: List[dict],
        bright: Optional[Tensor],
        img_hw=None,
    ) -> List[Optional[dict]]:
        outs = []
        rho_all = self._cur_rho_map
        zero_keep = 0.0 * (
            sum(p.sum() for p in self.lidar_reg.parameters())
            + sum(p.sum() for p in self.evid_head.parameters())
            + sum(p.sum() for p in self.row_gate.parameters())
        )
        if hasattr(self, "gate"):
            zero_keep = zero_keep + 0.0 * sum(p.sum() for p in self.gate.parameters())
        if hasattr(self, "q_proj"):
            zero_keep = zero_keep + 0.0 * (sum(p.sum() for p in self.q_proj.parameters()) + sum(p.sum() for p in self.img_pos.parameters()))
        for i, (b, s, lab) in enumerate(zip(props, scores, labels)):
            if b.shape[0] == 0:
                outs.append(None)
                continue
            b = self.sanitize(b.float())
            f_bev = self.bev_proj(self._bev_feat_ablatable(bev[i], b)) + self.box_enc(self._box_enc(b, s.float(), lab))
            if rho_all is not None:
                rho_bar = self._sample_rho_5pt(rho_all[i], b)
            else:
                rho_bar = f_bev.new_zeros((b.shape[0], 1))

            fused = f_bev
            gates = None
            if self.use_image and img_feats is not None:
                n_cam = len(metas[i]["lidar2img"])
                lv = [f[i * n_cam : (i + 1) * n_cam] for f in img_feats]
                if self.fusion_mode == "naive_concat":
                    f_img, frac = self._img_feat_mean_pool(lv, metas[i], b, img_hw)
                else:
                    f_img, frac = self._img_feat(lv, metas[i], b, f_bev, bright[i], img_hw)

                use_evid = self.use_evidential_gate and (self.fusion_mode == "row")
                if use_evid:
                    alpha = F.softplus(self.evid_head(f_img)) + 1.0
                    u_cam = float(self.num_classes) / alpha.sum(dim=-1)
                    r = torch.hypot(b[:, 0], b[:, 1]) / 160.0
                    rho_exp = rho_bar.squeeze(-1)[None].expand_as(frac)
                    gin = torch.stack(
                        [
                            frac,
                            bright[i][:, None, 0].expand_as(frac),
                            bright[i][:, None, 1].expand_as(frac),
                            rho_exp,
                            u_cam,
                            r[None].expand_as(frac),
                        ],
                        dim=-1,
                    )
                    gates = torch.sigmoid(self.row_gate(gin))[..., 0] * (frac > 0.0).float()
                else:
                    gates = (frac > 0.0).float()

                if self.training:
                    keep = torch.ones_like(gates[:, :1])
                    if self.drop_all > 0.0 and torch.rand((), device=gates.device) < self.drop_all:
                        keep = keep * 0.0
                    if self.drop_single > 0.0:
                        single = (torch.rand(gates.shape[0], 1, device=gates.device) >= self.drop_single).float()
                    else:
                        single = torch.ones((gates.shape[0], 1), device=gates.device, dtype=gates.dtype)
                    gates = gates * keep * single
                fused = f_bev + (gates[..., None] * f_img).sum(dim=0)

            use_ray_ortho = self.use_ray_orthogonal and (self.fusion_mode == "row")
            lr_in = torch.cat([f_bev if use_ray_ortho else fused, rho_bar], dim=-1)
            lr = self.row_lidar_reg(lr_in) + zero_keep
            fr = self.fused_reg(fused)
            outs.append(
                dict(
                    d_range=lr[:, 0],
                    d_z=lr[:, 1],
                    d_cross=fr[:, 0],
                    d_dim=fr[:, 1:4],
                    d_yaw=fr[:, 4],
                    q=self.quality(fused)[:, 0],
                    gates=gates,
                    fused_feat=fused,
                )
            )
        return outs


@MODELS.register_module()
class ROWFusionCenterPoint(MariFusionCenterPoint):
    """Standalone CenterPoint augmented with plug-and-play TPAMI ROW-Fusion."""

    def __init__(self, *args, freeze_lidar_stage1: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.freeze_lidar_stage1 = bool(freeze_lidar_stage1)
        if self.freeze_lidar_stage1:
            for mod_name in ("pts_voxel_encoder", "pts_middle_encoder", "pts_backbone", "pts_neck", "pts_bbox_head"):
                mod = getattr(self, mod_name, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad = False

    def _set_rho_map(self, batch_inputs_dict: dict, bev_feat: Tensor) -> None:
        pts = batch_inputs_dict.get("points", None)
        if pts is not None:
            H, W = bev_feat.shape[-2], bev_feat.shape[-1]
            self.refine_head._cur_rho_map = _compute_bev_density(
                pts, self.refine_head.pc_range, H, W, bev_feat.device
            )
        else:
            self.refine_head._cur_rho_map = None

    def loss(self, batch_inputs_dict, batch_data_samples, **kwargs):
        metas = [s.metainfo for s in batch_data_samples]
        gts = [s.gt_instances_3d for s in batch_data_samples]
        pts_feats, img_feats, bright, img_hw = self._feats(batch_inputs_dict, metas)
        self._set_rho_map(batch_inputs_dict, pts_feats[0])
        outs, dets = self._stage1(pts_feats, metas)
        losses = {}
        if not self.freeze_lidar_stage1:
            losses.update(self.pts_bbox_head.loss_by_feat(outs, gts))
        losses.update(
            refine_losses(self.refine_head, dets, gts, pts_feats[0], img_feats, metas, bright, img_hw)
        )
        return losses

    def predict(self, batch_inputs_dict, batch_data_samples, **kwargs):
        metas = [s.metainfo for s in batch_data_samples]
        pts_feats, img_feats, bright, img_hw = self._feats(batch_inputs_dict, metas)
        self._set_rho_map(batch_inputs_dict, pts_feats[0])
        _, dets = self._stage1(pts_feats, metas)
        results = refine_predictions(self.refine_head, dets, pts_feats[0], img_feats, metas, bright, img_hw)
        return self.add_pred_to_datasample(batch_data_samples, results)
