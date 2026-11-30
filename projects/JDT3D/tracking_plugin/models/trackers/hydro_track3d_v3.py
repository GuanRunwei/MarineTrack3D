# -*- coding: utf-8 -*-
"""Hydro-Track3D V3: End-to-End Multi-Frame Joint Detection, Re-ID & Hydrodynamic Tracking.

Supports BOTH Pure-LiDAR (`Hydro-Track3D-L`, `use_image=False`) and Multimodal Stereo+LiDAR
(`Hydro-Track3D-LC`, `use_image=True`) implementations of TPAMI Section IV:
  - Stage 1 (Section IV-C): GroupNorm SECOND + SECONDFPN LiDAR encoder + optional ResNet-50/FPN
    stereo encoder + CenterHead BEV proposals + Ray-Orthogonal Waterline Fusion (5-pt hull BEV +
    log point density + waterline-truncated 4x4 cross-attn + Dirichlet evidential 6-dim gating +
    ray-orthogonal decoupled refinement).
  - Stage 2 (Section IV-D & IV-E): End-to-end multi-frame Surge-Sway Hydrodynamic Reasoner:
      * SE(3) ego-aligned temporal-spatial query cross-attention over L_h=3 frames (handling
        training `lidar_aug_matrix` exactly);
      * Zero-initialized temporal quality calibration (strict 1-to-1 GT matching to boost
        persistent TPs and suppress 1-frame clutter & duplicate queries) & 7-DoF box refinement;
      * Cross-frame supervised contrastive instance Re-ID head (`reid_head`, 128-dim L2-norm);
      * Eq. (4) Surge-Sway decoupled L_f=8 future motion forecasting + moored-buoy zero-drift prior;
      * Strictly online causal `HydroOnlineQueryTracker` combining Gyro-RANSAC ego alignment,
        Hull-Scale Adaptive Query Gating, 180-deg Bow-Stern Polarity Rectification, learned
        1-step Surge-Sway motion forecast, and learned query Re-ID cosine affinity.
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.ops import box_iou_rotated
from mmengine.structures import InstanceData
from torch import Tensor

from mmdet3d.registry import MODELS
from projects.Maritime3D.maritime3d.mari_fusion import refine_losses
from projects.Maritime3D.maritime3d.row_fusion_centerpoint import ROWFusionCenterPoint
from .hydro_online_lifecycle import BUOY_CLS, HydroOnlineQueryTracker


def _apply_optical_corruption(imgs: Optional[Tensor], mode: Optional[str]) -> Optional[Tensor]:
    """Apply test-time optical sensor corruptions identically to HydroTrack3D / JDT3D."""
    if imgs is None or not mode:
        return imgs
    out = imgs.clone()
    if mode == "blackout_all":
        out.zero_()
    elif mode == "drop_left":
        if out.dim() == 5 and out.shape[1] >= 1:
            out[:, 0].zero_()
    elif mode == "drop_right":
        if out.dim() == 5 and out.shape[1] >= 1:
            out[:, -1].zero_()
    elif mode == "waterline_glare":
        h_mid = out.shape[-2] // 2
        out[..., h_mid:, :] = (out[..., h_mid:, :] * 0.45 + 2.5).clamp(-3.0, 4.5)
    elif mode == "gaussian_noise":
        gen = torch.Generator(device=out.device)
        gen.manual_seed(42)
        noise = torch.randn(out.shape, dtype=out.dtype, device=out.device, generator=gen)
        out = (out + 0.5 * noise).clamp(-3.5, 4.5)
    elif mode == "dark_exposure":
        out = (out * 0.25 - 1.2).clamp(-3.5, 4.5)
    return out


def _transform_boxes_se3(boxes: Tensor, t_rel: Tensor) -> Tensor:
    """Rigidly transform 7-DoF LiDAR boxes [N, 7] by 4x4 SE(3) matrix t_rel (out-of-place)."""
    if boxes.shape[0] == 0:
        return boxes
    pts = boxes[:, :3].float()
    rot = t_rel[:3, :3].to(pts.device, pts.dtype)
    trans = t_rel[:3, 3].to(pts.device, pts.dtype)
    new_xyz = pts @ rot.T + trans
    dyaw = torch.atan2(rot[1, 0], rot[0, 0])
    new_yaw = torch.atan2(torch.sin(boxes[:, 6:7] + dyaw), torch.cos(boxes[:, 6:7] + dyaw))
    return torch.cat([new_xyz, boxes[:, 3:6].float(), new_yaw], dim=-1)


def _boxes_to_bev5(boxes: Tensor) -> Tensor:
    return torch.stack([boxes[:, 0], boxes[:, 1], boxes[:, 3], boxes[:, 4], boxes[:, 6]], dim=-1)


def _match_one_to_one(
    pred_boxes: Tensor,
    pred_labels: Tensor,
    gt_boxes: Tensor,
    gt_labels: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Strict 1-to-1 class-consistent GT matching (BEV-IoU primary + hull-scale center fallback).

    Returns:
        q_target [K]: calibrated soft quality target in [0, 1] (0 for background AND duplicates).
        pos_mask [K]: boolean mask of matched unique TPs.
        matched_gt [K]: index of matched GT (valid where pos_mask is True).
    """
    k = pred_boxes.shape[0]
    m = gt_boxes.shape[0]
    dev = pred_boxes.device
    q_t = torch.zeros((k,), dtype=torch.float32, device=dev)
    pos_mask = torch.zeros((k,), dtype=torch.bool, device=dev)
    matched_gt = torch.full((k,), -1, dtype=torch.long, device=dev)
    if k == 0 or m == 0:
        return q_t, pos_mask, matched_gt

    iou = box_iou_rotated(_boxes_to_bev5(pred_boxes), _boxes_to_bev5(gt_boxes))  # [K, M]
    dist = torch.cdist(pred_boxes[:, :2], gt_boxes[:, :2])  # [K, M]
    same = pred_labels[:, None] == gt_labels[None, :]  # [K, M]

    gt_scale = torch.sqrt((gt_boxes[:, 3] * gt_boxes[:, 4]).clamp(min=1.0))
    gt_tau = torch.clamp(0.35 * gt_scale, 2.0, 8.0)
    gt_tau = torch.where(gt_labels == BUOY_CLS, torch.full_like(gt_tau, 1.8), gt_tau)
    iou_floor = torch.where(gt_labels == BUOY_CLS, 0.10, 0.25)

    # Combined affinity score for 1-to-1 greedy assignment (prioritize IoU, fallback to center dist)
    valid = same & ((iou >= iou_floor[None, :]) | (dist <= gt_tau[None, :]))
    if not valid.any():
        return q_t, pos_mask, matched_gt

    score_mat = torch.where(
        valid,
        iou + 0.35 * (1.0 - (dist / gt_tau[None, :].clamp(min=0.5)).clamp(0.0, 1.0)),
        torch.full_like(iou, -1.0),
    )

    # Strict 1-to-1 assignment by descending affinity (guarantees duplicates receive q_t = 0!)
    used_p = set()
    used_g = set()
    flat_order = torch.argsort(score_mat.reshape(-1), descending=True)
    for flat_idx in flat_order.tolist():
        val = float(score_mat.reshape(-1)[flat_idx].item())
        if val < 0.0:
            break
        pi = flat_idx // m
        gi = flat_idx % m
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        pos_mask[pi] = True
        matched_gt[pi] = gi
        cur_iou = float(iou[pi, gi].item())
        flr = float(iou_floor[gi].item())
        if cur_iou >= flr:
            tgt = min(1.0, max(0.65, 0.65 + 0.35 * (cur_iou - flr) / max(0.45, 1e-3)))
        else:
            # Center-matched (e.g., thin buoy or slightly rotated vessel)
            d_norm = float(dist[pi, gi].item()) / max(float(gt_tau[gi].item()), 0.5)
            tgt = min(0.75, max(0.50, 0.75 - 0.25 * d_norm))
        q_t[pi] = tgt
        if len(used_g) == m or len(used_p) == k:
            break

    return q_t, pos_mask, matched_gt


class SurgeSwayQueryReasoner(nn.Module):
    """Exact TPAMI Section IV-D Temporal-Spatial Reasoner + Re-ID + Surge-Sway Forecaster."""

    def __init__(
        self,
        embed_dims: int = 256,
        reid_dims: int = 128,
        num_classes: int = 5,
        num_heads: int = 8,
        num_layers: int = 2,
        fut_len: int = 8,
        enable_hydro_decouple: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dims = embed_dims
        self.reid_dims = reid_dims
        self.num_classes = num_classes
        self.fut_len = fut_len
        self.enable_hydro_decouple = bool(enable_hydro_decouple)

        # 14-dim geometric + semantic token encoding:
        # [x/160, y/160, z/16, log l, log w, log h, sin y, cos y, score, 5-cls]
        self.geo_enc = nn.Sequential(
            nn.Linear(9 + num_classes, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=embed_dims,
            nhead=num_heads,
            dim_feedforward=embed_dims * 2,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.temporal_decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)

        # Zero-initialized temporal residuals guarantee Stage-2 starts strictly at Stage-1 mAP!
        self.temp_q_head = nn.Sequential(
            nn.Linear(embed_dims, embed_dims // 2),
            nn.LayerNorm(embed_dims // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims // 2, 1),
        )
        nn.init.zeros_(self.temp_q_head[-1].weight)
        nn.init.zeros_(self.temp_q_head[-1].bias)

        self.temp_box_head = nn.Sequential(
            nn.Linear(embed_dims, embed_dims // 2),
            nn.LayerNorm(embed_dims // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims // 2, 7),
        )
        nn.init.zeros_(self.temp_box_head[-1].weight)
        nn.init.zeros_(self.temp_box_head[-1].bias)

        # Contrastive Cross-Frame Query Re-ID Head (128-dim L2-normalized embedding)
        self.reid_head = nn.Sequential(
            nn.Linear(embed_dims, reid_dims),
            nn.LayerNorm(reid_dims),
            nn.ReLU(inplace=True),
            nn.Linear(reid_dims, reid_dims),
        )

        # Section IV-D Eq. (4): Surge-Sway Hydrodynamic Future Forecasting Head
        self.fut_reg_head = nn.Sequential(
            nn.Linear(embed_dims, embed_dims // 2),
            nn.LayerNorm(embed_dims // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims // 2, fut_len * 3),
        )
        self.hydro_gate_mlp = nn.Sequential(
            nn.Linear(embed_dims + num_classes, embed_dims // 2),
            nn.LayerNorm(embed_dims // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims // 2, 3),
        )
        nn.init.zeros_(self.hydro_gate_mlp[-1].weight)
        nn.init.zeros_(self.hydro_gate_mlp[-1].bias)

    def encode_queries(self, feat: Tensor, boxes: Tensor, scores: Tensor, labels: Tensor) -> Tensor:
        cls_oh = F.one_hot(labels.clamp(0, self.num_classes - 1).long(), self.num_classes).float()
        geo = torch.cat(
            [
                boxes[:, 0:2] / 160.0,
                boxes[:, 2:3] / 16.0,
                torch.log(boxes[:, 3:6].clamp(min=0.2)),
                torch.sin(boxes[:, 6:7]),
                torch.cos(boxes[:, 6:7]),
                scores[:, None].float(),
                cls_oh,
            ],
            dim=-1,
        )
        return feat + self.geo_enc(geo)

    def forward(
        self,
        cur_feat: Tensor,
        cur_boxes: Tensor,
        cur_scores: Tensor,
        cur_labels: Tensor,
        mem_tokens: Optional[Tensor] = None,
    ):
        """Return (q_ref, q_emb, ref_boxes, ref_scores, ref_logits, dq, db, fut_disp, v_pair)."""
        k = cur_boxes.shape[0]
        if k == 0:
            empty_f = cur_feat.new_zeros((0, self.embed_dims))
            empty_e = cur_feat.new_zeros((0, self.reid_dims))
            empty_b = cur_boxes.new_zeros((0, 7))
            empty_s = cur_scores.new_zeros((0,))
            empty_fut = cur_boxes.new_zeros((0, self.fut_len, 3))
            return empty_f, empty_e, empty_b, empty_s, empty_s, empty_s, empty_b, empty_fut, None

        q = self.encode_queries(cur_feat, cur_boxes, cur_scores, cur_labels)
        mem = q if (mem_tokens is None or mem_tokens.shape[0] == 0) else torch.cat([q, mem_tokens], dim=0)
        q_ref = self.temporal_decoder(q.unsqueeze(0), mem.unsqueeze(0)).squeeze(0)
        q_emb = F.normalize(self.reid_head(q_ref), p=2, dim=-1)

        # Temporal quality residual in logit space (strictly zero-initialized)
        base_logit = torch.logit(cur_scores.float().clamp(1e-4, 1.0 - 1e-4))
        dq = self.temp_q_head(q_ref).squeeze(-1).clamp(-2.5, 2.5)
        ref_logits = base_logit + dq
        ref_scores = torch.sigmoid(ref_logits)

        # Bounded temporal 7-DoF box refinement (strictly out-of-place for autograd)
        db = self.temp_box_head(q_ref)
        cb = cur_boxes.float()
        rxy = cb[:, :2] + db[:, :2].clamp(-1.5, 1.5)
        rz = cb[:, 2:3] + db[:, 2:3].clamp(-0.5, 0.5)
        rdim = cb[:, 3:6] * torch.exp(db[:, 3:6].clamp(-0.2, 0.2))
        dyaw = db[:, 6:7].clamp(-0.35, 0.35)
        ryaw = torch.atan2(torch.sin(cb[:, 6:7] + dyaw), torch.cos(cb[:, 6:7] + dyaw))
        ref_boxes = torch.cat([rxy, rz, rdim, ryaw], dim=-1)

        # Section IV-D Eq. (4): Surge-Sway Hydrodynamic Future Forecasting
        raw_fut = self.fut_reg_head(q_ref).view(k, self.fut_len, 3)
        v_pair = None
        if self.enable_hydro_decouple:
            cls_oh = F.one_hot(cur_labels.clamp(0, self.num_classes - 1).long(), self.num_classes).float()
            gates = 1.0 + 0.5 * torch.tanh(self.hydro_gate_mlp(torch.cat([q_ref, cls_oh], dim=-1)))  # [K, 3]
            yaw = ref_boxes[:, 6:7]
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            v_surge = (raw_fut[..., 0] * cy + raw_fut[..., 1] * sy) * gates[:, 0:1]
            v_sway = (-raw_fut[..., 0] * sy + raw_fut[..., 1] * cy) * gates[:, 1:2]
            dz = raw_fut[..., 2] * gates[:, 2:3]
            fx = v_surge * cy - v_sway * sy
            fy = v_surge * sy + v_sway * cy
            fut_disp = torch.stack([fx, fy, dz], dim=-1)
            v_pair = (v_surge, v_sway)
        else:
            fut_disp = raw_fut

        return q_ref, q_emb, ref_boxes, ref_scores, ref_logits, dq, db, fut_disp, v_pair


@MODELS.register_module()
class HydroTrack3DV3(ROWFusionCenterPoint):
    """End-to-End Multi-Frame Hydro-Track3D V3 (ROWFusionCenterPoint + Surge-Sway Reasoner + Re-ID + ISR Prior)."""

    LIDAR_BASE_MODS = (
        "pts_voxel_encoder",
        "pts_middle_encoder",
        "pts_backbone",
        "pts_neck",
        "pts_bbox_head",
    )
    STAGE1_MODS = (
        "pts_voxel_encoder",
        "pts_middle_encoder",
        "pts_backbone",
        "pts_neck",
        "pts_bbox_head",
        "img_backbone",
        "img_neck",
        "refine_head",
    )

    def __init__(
        self,
        *args,
        freeze_stage1: bool = True,
        max_queries_per_frame: int = 128,
        hist_len: int = 3,
        fut_len: int = 8,
        num_classes: int = 5,
        embed_dims: int = 256,
        reid_dims: int = 128,
        if_update_ego: bool = True,
        scale_assoc_factor: float = 0.35,
        enable_heading_rectify: bool = True,
        enable_hydro_decouple: bool = True,
        test_corrupt: Optional[str] = None,
        hydro_lifecycle_cfg: Optional[Dict] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.freeze_stage1 = bool(freeze_stage1)
        self.max_queries_per_frame = int(max_queries_per_frame)
        self.hist_len = int(hist_len)
        self.fut_len = int(fut_len)
        self.num_classes = int(num_classes)
        self.if_update_ego = bool(if_update_ego)
        self.scale_assoc_factor = float(scale_assoc_factor)
        self.enable_heading_rectify = bool(enable_heading_rectify)
        self.enable_hydro_decouple = bool(enable_hydro_decouple)
        self.test_corrupt = test_corrupt

        if self.freeze_stage1:
            for mod_name in self.STAGE1_MODS:
                mod = getattr(self, mod_name, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad = False

        self.reasoner = SurgeSwayQueryReasoner(
            embed_dims=embed_dims,
            reid_dims=reid_dims,
            num_classes=num_classes,
            fut_len=fut_len,
            enable_hydro_decouple=self.enable_hydro_decouple,
        )

        lcfg = dict(
            high_thr=0.25,
            low_thr=0.10,
            birth_thr=0.25,
            init_high_thr=0.25,
            min_hits=1,
            max_coast_out=0,
            score_out_blend=0.0,
            birth_score_scale=1.0,
            box_ema=0.80,
            scale_factor=max(self.scale_assoc_factor, 0.0),
            use_ego_comp=self.if_update_ego,
            use_scale_gate=bool(self.scale_assoc_factor > 0.0),
            use_polarity_rect=self.enable_heading_rectify,
            use_hydro_kinematics=self.enable_hydro_decouple,
        )
        if hydro_lifecycle_cfg:
            lcfg.update(hydro_lifecycle_cfg)
        self.online_tracker = HydroOnlineQueryTracker(**lcfg)

        # Online inference memory queue: list of (q_feat, boxes, scores, labels, l2g)
        self._mem_queue: List[Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]] = []
        self._mem_last_ts: Optional[float] = None
        self._mem_last_scene: Optional[str] = None

    def forward(self, inputs, data_samples=None, mode: str = "tensor", **kwargs):
        if mode == "loss":
            return self.loss(inputs, data_samples, **kwargs)
        if mode == "predict":
            return self.predict(inputs, data_samples, **kwargs)
        if mode == "tensor":
            return self._forward(inputs, data_samples, **kwargs)
        raise RuntimeError(f"Invalid mode '{mode}' for HydroTrack3DV3")

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            if self.freeze_stage1:
                for mod_name in self.STAGE1_MODS:
                    mod = getattr(self, mod_name, None)
                    if mod is not None:
                        mod.eval()
            elif self.freeze_lidar_stage1:
                for mod_name in self.LIDAR_BASE_MODS:
                    mod = getattr(self, mod_name, None)
                    if mod is not None:
                        mod.eval()
        return self

    def _run_stage1_single_frame(
        self,
        pts_list: List[Tensor],
        imgs: Optional[Tensor],
        metas: List[dict],
        voxels: Optional[dict] = None,
        gt_for_refine=None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[dict]]:
        """Run ROWFusionCenterPoint on a single frame and return top-K (boxes, scores, labels, fused_feats, aux_losses)."""
        aux_losses = None
        if voxels is None:
            voxels = self.data_preprocessor.voxelize(pts_list, None)
        inp = dict(points=pts_list, voxels=voxels)
        if imgs is not None:
            inp["imgs"] = imgs

        if self.freeze_stage1:
            with torch.no_grad():
                pts_feats, img_feats, bright, img_hw = self._feats(inp, metas)
                self._set_rho_map(inp, pts_feats[0])
                _, dets = self._stage1(pts_feats, metas)
                props = [d.bboxes_3d.tensor[:, :7] for d in dets]
                outs = self.refine_head(
                    props,
                    [d.scores_3d for d in dets],
                    [d.labels_3d for d in dets],
                    pts_feats[0],
                    img_feats,
                    metas,
                    bright,
                    img_hw,
                )
        else:
            # Trainable refine_head (e.g. HydroTrack3DV3-L from CP80e with frozen LiDAR base)
            with torch.no_grad() if self.freeze_lidar_stage1 else torch.enable_grad():
                pts_feats, img_feats, bright, img_hw = self._feats(inp, metas)
                self._set_rho_map(inp, pts_feats[0])
                _, dets = self._stage1(pts_feats, metas)
            if self.training and gt_for_refine is not None:
                aux_losses = refine_losses(
                    self.refine_head, dets, [gt_for_refine], pts_feats[0], img_feats, metas, bright, img_hw
                )
            with torch.no_grad():
                props = [d.bboxes_3d.tensor[:, :7] for d in dets]
                outs = self.refine_head(
                    props,
                    [d.scores_3d for d in dets],
                    [d.labels_3d for d in dets],
                    pts_feats[0],
                    img_feats,
                    metas,
                    bright,
                    img_hw,
                )

        d0, b0, o0 = dets[0], props[0], outs[0]
        if o0 is None or b0.shape[0] == 0:
            dev = pts_feats[0].device
            return (
                torch.zeros((0, 7), device=dev),
                torch.zeros((0,), device=dev),
                torch.zeros((0,), dtype=torch.long, device=dev),
                torch.zeros((0, self.reasoner.embed_dims), device=dev),
                aux_losses,
            )
        rb = self.refine_head.refine_boxes(b0.float(), o0)
        sc = self.refine_head.score(d0.scores_3d.float(), o0)
        lb = d0.labels_3d.long()
        ft = o0["fused_feat"].float()

        if sc.shape[0] > self.max_queries_per_frame:
            top_idx = torch.topk(sc, self.max_queries_per_frame).indices
            rb, sc, lb, ft = rb[top_idx], sc[top_idx], lb[top_idx], ft[top_idx]
        return rb.detach(), sc.detach(), lb.detach(), ft.detach(), aux_losses

    def _ego_align_memory(
        self,
        mem_list: List[Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]],
        cur_l2g: Optional[Tensor],
    ) -> Optional[Tensor]:
        """Rigidly transform historical queries into current ego frame via Gyro-RANSAC pose T_t^{-1} T_h."""
        if not mem_list:
            return None
        cur_inv = None
        if self.if_update_ego and cur_l2g is not None:
            try:
                cur_inv = torch.linalg.inv(cur_l2g.float())
            except RuntimeError:
                cur_inv = None

        toks = []
        for q_h, b_h, s_h, l_h, h_l2g in mem_list:
            if b_h.shape[0] == 0:
                continue
            if cur_inv is not None and h_l2g is not None:
                t_rel = cur_inv @ h_l2g.float()
                b_aligned = _transform_boxes_se3(b_h, t_rel)
            else:
                b_aligned = b_h
            toks.append(self.reasoner.encode_queries(q_h, b_aligned, s_h, l_h))
        if not toks:
            return None
        return torch.cat(toks, dim=0)

    def _contrastive_reid_loss(self, clip_embs: List[Tensor], clip_ids: List[Tensor], zero: Tensor) -> Tensor:
        """Supervised contrastive InfoNCE loss across frames in a clip using GT instance_inds."""
        if not clip_embs:
            return zero
        embs = torch.cat(clip_embs, dim=0)
        ids = torch.cat(clip_ids, dim=0)
        n = embs.shape[0]
        if n < 2:
            return zero
        sim = (embs @ embs.T) / 0.12  # [N, N]
        eye = torch.eye(n, dtype=torch.bool, device=embs.device)
        pos_m = (ids[:, None] == ids[None, :]) & (~eye)
        has_pos = pos_m.any(dim=1)
        if not has_pos.any():
            return zero
        sim_masked = sim.masked_fill(eye, -1e4)
        log_prob = F.log_softmax(sim_masked, dim=-1)
        pos_cnt = pos_m.float().sum(dim=-1).clamp(min=1.0)
        loss_i = -(log_prob * pos_m.float()).sum(dim=-1) / pos_cnt
        return 0.20 * loss_i[has_pos].mean()

    def loss(self, batch_inputs_dict: dict, batch_data_samples: list, **kwargs) -> dict:
        """End-to-end multi-frame clip loss over L_h consecutive frames."""
        pts_in = batch_inputs_dict["points"]
        imgs_in = batch_inputs_dict.get("imgs", None)
        vox_in = batch_inputs_dict.get("voxels", None)

        is_clip = isinstance(batch_data_samples[0], (list, tuple))
        if is_clip:
            num_frames = len(batch_data_samples)
            frame_samples = [batch_data_samples[t] for t in range(num_frames)]
            frame_pts = [pts_in[t] for t in range(num_frames)]
            frame_imgs = [imgs_in[t] if imgs_in is not None else None for t in range(num_frames)]
            frame_vox = [vox_in[t] if isinstance(vox_in, list) else None for t in range(num_frames)]
        else:
            num_frames = 1
            frame_samples = [batch_data_samples]
            frame_pts = [pts_in]
            frame_imgs = [imgs_in]
            frame_vox = [vox_in]

        mem_queue: List[Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]] = []
        loss_cls_all, loss_box_all, loss_fut_all = [], [], []
        loss_ref_reg_all, loss_ref_q_all = [], []
        clip_embs, clip_ids = [], []
        zero = sum(p.sum() for p in self.reasoner.parameters()) * 0.0

        for t in range(num_frames):
            ds = frame_samples[t][0]
            meta = ds.metainfo
            gt = ds.gt_instances_3d
            rb, sc, lb, ft, aux_l = self._run_stage1_single_frame(
                frame_pts[t],
                frame_imgs[t],
                [meta],
                voxels=frame_vox[t],
                gt_for_refine=gt if not self.freeze_stage1 else None,
            )
            if aux_l is not None:
                if "loss_refine_reg" in aux_l:
                    loss_ref_reg_all.append(aux_l["loss_refine_reg"])
                if "loss_refine_q" in aux_l:
                    loss_ref_q_all.append(aux_l["loss_refine_q"])

            cur_l2g = meta.get("lidar2global", None)
            if cur_l2g is not None:
                cur_l2g = (
                    cur_l2g.to(rb.device).float()
                    if isinstance(cur_l2g, Tensor)
                    else torch.as_tensor(cur_l2g, dtype=torch.float32, device=rb.device)
                )
                aug_m = meta.get("lidar_aug_matrix", None)
                if aug_m is not None:
                    aug_t = (
                        aug_m.to(rb.device).float()
                        if isinstance(aug_m, Tensor)
                        else torch.as_tensor(aug_m, dtype=torch.float32, device=rb.device)
                    )
                    try:
                        cur_l2g = cur_l2g @ torch.linalg.inv(aug_t)
                    except RuntimeError:
                        pass

            mem_tok = self._ego_align_memory(mem_queue, cur_l2g)
            q_ref, q_emb, ref_b, ref_s, ref_logits, dq, db, fut_disp, v_pair = self.reasoner(
                ft, rb, sc, lb, mem_tok
            )

            gt_b = gt.bboxes_3d.tensor[:, :7].to(rb.device).float() if len(gt.bboxes_3d) > 0 else rb.new_zeros((0, 7))
            gt_l = gt.labels_3d.to(rb.device).long() if len(gt.labels_3d) > 0 else lb.new_zeros((0,))
            gt_inst_ids = getattr(gt, "instance_inds", None)
            gt_fut = getattr(gt, "forecasting_locs", None)
            gt_fmask = getattr(gt, "forecasting_masks", None)

            if rb.shape[0] > 0:
                q_t, pos_mask, matched_gt = _match_one_to_one(rb, lb, gt_b, gt_l)

                # Positive-balanced BCE in logit space + trust-region regularization on residual dq
                bce_raw = F.binary_cross_entropy_with_logits(ref_logits, q_t, reduction="none")
                w_bal = torch.where(pos_mask, 3.0, 1.0)
                l_cls = (bce_raw * w_bal).sum() / w_bal.sum().clamp(min=1.0) + 0.05 * (dq ** 2).mean()
                loss_cls_all.append(l_cls)

                if pos_mask.any():
                    pi = torch.where(pos_mask)[0]
                    gi = matched_gt[pi]

                    # Collect cross-frame embeddings & GT instance IDs for contrastive Re-ID
                    if gt_inst_ids is not None and len(gt_inst_ids) == gt_b.shape[0]:
                        gids = gt_inst_ids.to(rb.device).long()[gi]
                        valid_id = gids >= 0
                        if valid_id.any():
                            clip_embs.append(q_emb[pi[valid_id]])
                            clip_ids.append(gids[valid_id])

                    l_xyz = F.smooth_l1_loss(ref_b[pi, :3], gt_b[gi, :3], beta=0.2)
                    l_dim = F.smooth_l1_loss(
                        torch.log(ref_b[pi, 3:6].clamp(min=0.2)),
                        torch.log(gt_b[gi, 3:6].clamp(min=0.2)),
                        beta=0.1,
                    )
                    dy = (ref_b[pi, 6] - gt_b[gi, 6] + math.pi / 2.0) % math.pi - math.pi / 2.0
                    l_yaw = F.smooth_l1_loss(dy, torch.zeros_like(dy), beta=0.1)
                    loss_box_all.append(0.25 * (l_xyz + l_dim + l_yaw) + 0.02 * (db ** 2).mean())

                    # Exact JDT3D/HydroTrack3D per-step future displacement target
                    if gt_fut is not None and gt_fmask is not None and gt_fut.shape[1] >= self.fut_len + 1:
                        gf_abs = gt_fut.to(rb.device).float()[gi, : self.fut_len + 1]
                        gm_abs = gt_fmask.to(rb.device).float()[gi, : self.fut_len + 1]
                        gf_disp = gf_abs[:, 1 : self.fut_len + 1] - gf_abs[:, 0 : self.fut_len]
                        gm_disp = gm_abs[:, 1 : self.fut_len + 1] * gm_abs[:, 0 : self.fut_len]
                        dim_f = min(gf_disp.shape[-1], 3)
                        valid_m = gm_disp.unsqueeze(-1)
                        denom = valid_m.sum().clamp(min=1.0)
                        l_fut = (
                            F.smooth_l1_loss(fut_disp[pi, :, :dim_f], gf_disp[..., :dim_f], reduction="none")
                            * valid_m
                        ).sum() / denom
                        if v_pair is not None:
                            vs_p, vw_p = v_pair[0][pi], v_pair[1][pi]
                            is_buoy = (lb[pi] == BUOY_CLS).float().unsqueeze(-1)
                            l_hydro = (
                                (1.0 - is_buoy) * (vw_p ** 2) + is_buoy * (vs_p ** 2 + vw_p ** 2)
                            ).mean()
                            l_fut = l_fut + 0.05 * l_hydro
                        loss_fut_all.append(0.5 * l_fut)
                    else:
                        loss_fut_all.append(0.0 * fut_disp.sum())
                else:
                    loss_box_all.append(0.02 * (db ** 2).mean())
                    loss_fut_all.append(0.0 * fut_disp.sum())
            else:
                loss_cls_all.append(zero)
                loss_box_all.append(zero)
                loss_fut_all.append(zero)

            if len(ref_s) > 0:
                keep_m = torch.topk(ref_s.detach(), min(64, len(ref_s))).indices
                mem_queue.append(
                    (
                        q_ref[keep_m].detach(),
                        ref_b[keep_m].detach(),
                        ref_s[keep_m].detach(),
                        lb[keep_m].detach(),
                        cur_l2g.detach() if cur_l2g is not None else None,
                    )
                )
                if len(mem_queue) > self.hist_len:
                    mem_queue.pop(0)

        out_losses = dict(
            loss_temp_cls=sum(loss_cls_all) / max(1, len(loss_cls_all)) + zero,
            loss_temp_box=sum(loss_box_all) / max(1, len(loss_box_all)) + zero,
            loss_hydro_fut=sum(loss_fut_all) / max(1, len(loss_fut_all)) + zero,
            loss_reid=self._contrastive_reid_loss(clip_embs, clip_ids, zero) + zero,
        )
        if loss_ref_reg_all:
            out_losses["loss_refine_reg"] = sum(loss_ref_reg_all) / len(loss_ref_reg_all)
        if loss_ref_q_all:
            out_losses["loss_refine_q"] = sum(loss_ref_q_all) / len(loss_ref_q_all)
        return out_losses

    def predict(self, batch_inputs_dict: dict, batch_data_samples: list, **kwargs):
        """Strictly online causal single-frame detection + tracking inference."""
        is_clip = isinstance(batch_data_samples[0], (list, tuple))
        ds = batch_data_samples[0][0] if is_clip else batch_data_samples[0]
        pts = batch_inputs_dict["points"][0] if is_clip else batch_inputs_dict["points"]
        imgs = batch_inputs_dict.get("imgs", None)
        vox = batch_inputs_dict.get("voxels", None)
        if is_clip:
            if imgs is not None:
                imgs = imgs[0]
            if isinstance(vox, list):
                vox = vox[0]
        if imgs is not None and self.test_corrupt:
            imgs = _apply_optical_corruption(imgs, self.test_corrupt)

        meta = ds.metainfo
        ts = float(meta["timestamp"])
        ts_sec = ts * 1e-9 if abs(ts) > 1e14 else (ts * 1e-6 if abs(ts) > 1e11 else ts)
        scene = meta.get("scene_token", None)
        if (
            self._mem_last_ts is None
            or abs(ts_sec - self._mem_last_ts) > 10.0
            or ts_sec < self._mem_last_ts
            or (scene is not None and scene != self._mem_last_scene)
        ):
            self._mem_queue = []
        self._mem_last_ts = ts_sec
        self._mem_last_scene = scene

        rb, sc, lb, ft, _ = self._run_stage1_single_frame(pts, imgs, [meta], voxels=vox)
        cur_l2g_raw = meta.get("lidar2global", None)
        cur_l2g_t = (
            cur_l2g_raw.detach().to(rb.device).float()
            if isinstance(cur_l2g_raw, Tensor)
            else (torch.as_tensor(cur_l2g_raw, dtype=torch.float32, device=rb.device) if cur_l2g_raw is not None else None)
        )
        cur_l2g_np = cur_l2g_t.cpu().numpy().astype(np.float64) if cur_l2g_t is not None else None

        mem_tok = self._ego_align_memory(self._mem_queue, cur_l2g_t)
        q_ref, q_emb, ref_b, ref_s, _, _, _, fut_disp, _ = self.reasoner(ft, rb, sc, lb, mem_tok)

        if len(ref_s) > 0:
            keep_m = torch.topk(ref_s, min(64, len(ref_s))).indices
            self._mem_queue.append(
                (
                    q_ref[keep_m].detach(),
                    ref_b[keep_m].detach(),
                    ref_s[keep_m].detach(),
                    lb[keep_m].detach(),
                    cur_l2g_t.detach() if cur_l2g_t is not None else None,
                )
            )
            if len(self._mem_queue) > self.hist_len:
                self._mem_queue.pop(0)

        box_type = meta["box_type_3d"]
        det_inst = InstanceData()
        det_inst.bboxes_3d = box_type(ref_b.cpu(), box_dim=7)
        det_inst.scores_3d = ref_s.cpu()
        det_inst.labels_3d = lb.cpu()

        tbx, tsc, tlb, tids, qidx = self.online_tracker.step(
            ref_b.cpu().numpy(),
            ref_s.cpu().numpy(),
            lb.cpu().numpy(),
            timestamp=ts,
            lidar2global=cur_l2g_np,
            scene_token=scene,
            det_embs=q_emb.cpu().numpy() if q_emb.shape[0] > 0 else None,
            det_fut_vel=fut_disp[:, 0, :2].cpu().numpy() if fut_disp.shape[0] > 0 else None,
        )
        trk_inst = InstanceData()
        trk_inst.bboxes_3d = box_type(torch.from_numpy(tbx), box_dim=7)
        trk_inst.scores_3d = torch.from_numpy(tsc)
        trk_inst.track_scores = torch.from_numpy(tsc)
        trk_inst.labels_3d = torch.from_numpy(tlb)
        trk_inst.track_ids = tids
        if len(qidx) > 0 and fut_disp.shape[0] > 0:
            f_cpu = fut_disp[:, :, :2].cpu()
            trk_fut = torch.zeros((len(qidx), self.fut_len, 2), dtype=torch.float32)
            for idx_k, qi in enumerate(qidx):
                if 0 <= int(qi) < f_cpu.shape[0]:
                    trk_fut[idx_k] = f_cpu[int(qi)]
            trk_inst.forecasting = trk_fut

        ds.pred_instances_3d = det_inst
        ds.pred_track_instances_3d = trk_inst
        return [ds]
