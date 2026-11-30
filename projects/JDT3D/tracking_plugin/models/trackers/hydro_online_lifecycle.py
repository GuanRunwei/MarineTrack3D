# -*- coding: utf-8 -*-
"""Strictly Online Causal Hydro-Query Lifecycle & Association Module for Hydro-Track3D.

Implements the exact TPAMI Section IV-D & IV-E online inference mechanisms inside
HydroTrack3D.predict() with zero future leakage:
  1. Gyro-RANSAC Ego-Motion Alignment (T_t^{-1} T_{t-1}) for active track queries.
  2. Surge-Sway Hydrodynamic Motion Extrapolation (axial surge + damped lateral sway;
     zero velocity for moored buoys).
  3. Online Class-Aware Hull-Scale BEV NMS on ROW-Fusion query proposals (eliminating
     same-frame duplicate overlapping queries).
  4. Two-Stage Class-Consistent Hungarian Matching using Scale-Normalized VWA Distance
     (Eq. 5) + Axial-Invariant Rotated BEV-GIoU Affinity.
  5. Online 180-deg Bow-Stern Polarity Rectification (Section IV-D) and Causal Temporal
     Confidence Calibration (suppressing 1-frame transient FPs while preserving rare-class
     continuity across temporary sparsity).
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


BUOY_CLS = 1
NUM_CLASSES = 5

# Class-aware hull-scale physical priors (meters, m/s)
DEFAULT_NMS_RADII = {0: 1.4, 1: 0.9, 2: 1.8, 3: 5.0, 4: 2.0}
DEFAULT_MIN_RADIUS = {0: 2.0, 1: 1.5, 2: 2.2, 3: 4.5, 4: 2.2}
DEFAULT_MAX_RADIUS = {0: 6.0, 1: 2.8, 2: 6.5, 3: 16.0, 4: 7.0}
DEFAULT_MAX_SPEED = {0: 18.0, 1: 0.0, 2: 12.0, 3: 12.0, 4: 18.0}
DEFAULT_MAX_AGE = {0: 5, 1: 8, 2: 6, 3: 8, 4: 6}


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _rotated_bev_giou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized axial-invariant rotated BEV GIoU and Euclidean center distance [M, N]."""
    m, n = len(boxes_a), len(boxes_b)
    if m == 0 or n == 0:
        return np.zeros((m, n), np.float32), np.zeros((m, n), np.float32)

    dx = boxes_b[None, :, 0] - boxes_a[:, None, 0]
    dy = boxes_b[None, :, 1] - boxes_a[:, None, 1]
    dist = np.hypot(dx, dy).astype(np.float32)

    yaw_a = boxes_a[:, 6:7]
    ca, sa = np.cos(yaw_a), np.sin(yaw_a)
    lx = np.abs(dx * ca + dy * sa)
    ly = np.abs(-dx * sa + dy * ca)

    dyaw = boxes_b[None, :, 6] - yaw_a
    cd, sd = np.abs(np.cos(dyaw)), np.abs(np.sin(dyaw))
    la, wa = 0.5 * np.maximum(boxes_a[:, 3:4], 0.5), 0.5 * np.maximum(boxes_a[:, 4:5], 0.5)
    lb, wb = 0.5 * np.maximum(boxes_b[None, :, 3], 0.5), 0.5 * np.maximum(boxes_b[None, :, 4], 0.5)
    eb_x = lb * cd + wb * sd
    eb_y = lb * sd + wb * cd

    inter_x = np.maximum(0.0, np.minimum(la, lx + eb_x) - np.maximum(-la, lx - eb_x))
    inter_y = np.maximum(0.0, np.minimum(wa, ly + eb_y) - np.maximum(-wa, ly - eb_y))
    inter = inter_x * inter_y

    area_a = np.maximum(boxes_a[:, 3:4] * boxes_a[:, 4:5], 0.25)
    area_b = np.maximum(boxes_b[None, :, 3] * boxes_b[None, :, 4], 0.25)
    union = np.maximum(area_a + area_b - inter, 1e-6)
    iou = inter / union

    enc_x = np.maximum(la, lx + eb_x) - np.minimum(-la, lx - eb_x)
    enc_y = np.maximum(wa, ly + eb_y) - np.minimum(-wa, ly - eb_y)
    enc_area = np.maximum(enc_x * enc_y, union)
    giou = iou - (enc_area - union) / enc_area
    return giou.astype(np.float32), dist


def _scale_aware_bev_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    nms_radii: Dict[int, float],
    iou_thr: float = 0.25,
) -> np.ndarray:
    """Fast online class-aware hull-scale BEV NMS."""
    n = len(boxes)
    if n == 0:
        return np.zeros((0,), dtype=bool)
    order = np.argsort(-scores)
    keep = np.zeros((n,), dtype=bool)
    for c in np.unique(labels):
        c_inds = order[labels[order] == c]
        if len(c_inds) == 0:
            continue
        c_boxes = boxes[c_inds]
        base_r = nms_radii.get(int(c), 1.5)
        sup = np.zeros((len(c_inds),), dtype=bool)
        for i in range(len(c_inds)):
            if sup[i]:
                continue
            keep[c_inds[i]] = True
            if i + 1 < len(c_inds):
                rem = c_boxes[i + 1 :]
                dx = rem[:, 0] - c_boxes[i, 0]
                dy = rem[:, 1] - c_boxes[i, 1]
                d = np.hypot(dx, dy)
                r_thr = max(base_r, 0.35 * min(float(c_boxes[i, 3]), float(c_boxes[i, 4])))
                hit = d < r_thr
                # Also check rotated IoU for elongated hulls with slightly shifted centers
                near = (~hit) & (d < max(float(c_boxes[i, 3]), float(c_boxes[i, 4])) + 2.0)
                if np.any(near):
                    giou_near, _ = _rotated_bev_giou(c_boxes[i : i + 1], rem[near])
                    hit[near] = giou_near[0] > iou_thr
                sup[i + 1 :] |= hit
    return keep


class _OnlineTrackState:
    __slots__ = (
        "tid",
        "box",
        "cls",
        "score",
        "ema_score",
        "v_surge",
        "v_sway",
        "hits",
        "age",
        "disappear",
        "query_idx",
        "emb",
        "pred_dxy",
    )

    def __init__(
        self,
        tid: int,
        box: np.ndarray,
        cls: int,
        score: float,
        query_idx: int = -1,
        emb: Optional[np.ndarray] = None,
        pred_dxy: Optional[np.ndarray] = None,
    ):
        self.tid = int(tid)
        self.box = box.astype(np.float32).copy()
        self.cls = int(cls)
        self.score = float(score)
        self.ema_score = float(score)
        self.v_surge = 0.0
        self.v_sway = 0.0
        self.hits = 1
        self.age = 1
        self.disappear = 0
        self.query_idx = int(query_idx)
        self.emb = emb.astype(np.float32).copy() if emb is not None else None
        self.pred_dxy = pred_dxy.astype(np.float32).copy() if pred_dxy is not None else None


class HydroOnlineQueryTracker:
    """Strictly online causal query lifecycle & association engine for Hydro-Track3D."""

    def __init__(
        self,
        high_thr: float = 0.30,
        low_thr: float = 0.12,
        birth_thr: float = 0.30,
        init_high_thr: float = 0.30,
        min_hits: int = 1,
        birth_score_scale: float = 1.0,
        score_ema_alpha: float = 0.70,
        score_out_blend: float = 0.0,
        coast_decay: float = 0.55,
        max_coast_out: int = 0,
        scale_factor: float = 0.35,
        gate_mult: float = 1.6,
        giou_weight: float = 0.45,
        giou_min: float = -0.60,
        emb_weight: float = 0.0,
        emb_ema: float = 0.35,
        fut_blend: float = 0.0,
        sway_damping: float = 0.35,
        vel_ema: float = 0.45,
        box_ema: float = 0.80,
        nms_iou_thr: float = 0.25,
        use_ego_comp: bool = True,
        use_scale_gate: bool = True,
        use_polarity_rect: bool = True,
        use_hydro_kinematics: bool = True,
        max_age_scale: float = 1.0,
    ):
        self.high_thr = float(high_thr)
        self.low_thr = float(low_thr)
        self.birth_thr = float(birth_thr)
        self.init_high_thr = float(init_high_thr)
        self.min_hits = int(min_hits)
        self.birth_score_scale = float(birth_score_scale)
        self.score_ema_alpha = float(score_ema_alpha)
        self.score_out_blend = float(score_out_blend)
        self.coast_decay = float(coast_decay)
        self.max_coast_out = int(max_coast_out)
        self.scale_factor = float(scale_factor)
        self.gate_mult = float(gate_mult)
        self.giou_weight = float(giou_weight)
        self.giou_min = float(giou_min)
        self.emb_weight = float(emb_weight)
        self.emb_ema = float(emb_ema)
        self.fut_blend = float(fut_blend)
        self.sway_damping = float(sway_damping)
        self.vel_ema = float(vel_ema)
        self.box_ema = float(box_ema)
        self.nms_iou_thr = float(nms_iou_thr)
        self.use_ego_comp = bool(use_ego_comp)
        self.use_scale_gate = bool(use_scale_gate)
        self.use_polarity_rect = bool(use_polarity_rect)
        self.use_hydro_kinematics = bool(use_hydro_kinematics)
        self.max_age_scale = float(max_age_scale)
        self.reset()

    def reset(self) -> None:
        self.tracks: List[_OnlineTrackState] = []
        self.next_id: int = 1
        self.seq_id: int = 0
        self.last_l2g: Optional[np.ndarray] = None
        self.last_ts: Optional[float] = None
        self.last_scene: Optional[str] = None
        self.frame_idx: int = 0

    def _new_clip(self, scene_token: Optional[str], timestamp: float) -> None:
        self.tracks = []
        self.next_id = 1
        self.seq_id += 1
        self.last_l2g = None
        self.last_ts = timestamp
        self.last_scene = scene_token
        self.frame_idx = 0

    def _predict_tracks(self, cur_l2g: Optional[np.ndarray], dt: float) -> None:
        """Apply Gyro-RANSAC ego-motion transform + Surge-Sway hydrodynamic kinematics."""
        if not self.tracks:
            return
        # 1. Ego-motion compensation T_rel = inv(cur_l2g) @ last_l2g
        if self.use_ego_comp and cur_l2g is not None and self.last_l2g is not None:
            try:
                t_rel = np.linalg.inv(cur_l2g.astype(np.float64)) @ self.last_l2g.astype(np.float64)
                r2 = t_rel[:2, :2]
                t3 = t_rel[:3, 3]
                dyaw_ego = math.atan2(float(r2[1, 0]), float(r2[0, 0]))
                for tr in self.tracks:
                    p = t_rel[:3, :3] @ tr.box[:3].astype(np.float64) + t3
                    tr.box[:3] = p.astype(np.float32)
                    tr.box[6] = _wrap_pi(float(tr.box[6]) + dyaw_ego)
            except np.linalg.LinAlgError:
                pass

        # 2. Surge-Sway hydrodynamic propagation (Section IV-D) + learned 1-step forecast prior
        if self.use_hydro_kinematics and 0.01 < dt < 1.5:
            for tr in self.tracks:
                if tr.cls == BUOY_CLS:
                    continue
                yaw = float(tr.box[6])
                vs = tr.v_surge
                vw = tr.v_sway * self.sway_damping
                dx = (vs * math.cos(yaw) - vw * math.sin(yaw)) * dt
                dy = (vs * math.sin(yaw) + vw * math.cos(yaw)) * dt
                if self.fut_blend > 0.0 and tr.pred_dxy is not None:
                    scale_dt = min(max(dt / 0.1, 0.2), 2.5)
                    fdx = float(tr.pred_dxy[0]) * scale_dt
                    fdy = float(tr.pred_dxy[1]) * scale_dt
                    if tr.hits == 1:
                        dx = self.fut_blend * fdx
                        dy = self.fut_blend * fdy
                    else:
                        wb = 0.5 * self.fut_blend
                        dx = (1.0 - wb) * dx + wb * fdx
                        dy = (1.0 - wb) * dy + wb * fdy
                tr.box[0] += float(dx)
                tr.box[1] += float(dy)

    def _match_stage(
        self,
        trk_indices: List[int],
        det_indices: List[int],
        det_boxes: np.ndarray,
        det_labels: np.ndarray,
        det_embs: Optional[np.ndarray] = None,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Class-consistent optimal Hungarian matching with Scale-Normalized VWA + BEV-GIoU + Re-ID."""
        if not trk_indices or not det_indices:
            return [], list(trk_indices), list(det_indices)

        matched: List[Tuple[int, int]] = []
        unmatched_t = set(trk_indices)
        unmatched_d = set(det_indices)

        for c in range(NUM_CLASSES):
            tc = [ti for ti in trk_indices if self.tracks[ti].cls == c]
            dc = [di for di in det_indices if int(det_labels[di]) == c]
            if not tc or not dc:
                continue

            tb = np.stack([self.tracks[ti].box for ti in tc], axis=0)
            db = det_boxes[dc]
            giou, dist = _rotated_bev_giou(tb, db)

            # Hull-scale adaptive gating radius tau_i (Eq. 5)
            if self.use_scale_gate:
                l_eff = np.maximum(tb[:, 3], 0.5)
                w_eff = np.maximum(tb[:, 4], 0.5)
                tau = np.clip(
                    self.scale_factor * np.sqrt(l_eff * w_eff),
                    DEFAULT_MIN_RADIUS[c],
                    DEFAULT_MAX_RADIUS[c],
                )
            else:
                tau = np.full((len(tc),), 2.0, dtype=np.float32)

            dis_arr = np.array([self.tracks[ti].disappear for ti in tc], dtype=np.float32)
            tau_exp = (tau * (1.0 + 0.18 * np.minimum(dis_arr, 5.0)))[:, None]

            # Viewing-ray / hull-axis scale-normalized distance
            norm_d = dist / np.maximum(tau_exp, 0.5)
            cost = self.giou_weight * (1.0 - giou) + (1.0 - self.giou_weight) * norm_d

            # End-to-end learned query Re-ID cosine affinity (Section IV-D)
            if self.emb_weight > 0.0 and det_embs is not None:
                if all(self.tracks[ti].emb is not None for ti in tc):
                    t_emb = np.stack([self.tracks[ti].emb for ti in tc], axis=0)
                    d_emb = det_embs[dc]
                    cos_sim = np.clip(t_emb @ d_emb.T, -1.0, 1.0)
                    cost = cost + self.emb_weight * (1.0 - cos_sim)

            invalid = (dist > self.gate_mult * tau_exp) & (giou < 0.05)
            invalid |= giou < self.giou_min
            cost_mat = np.where(invalid, 1e6, cost)

            rows, cols = linear_sum_assignment(cost_mat)
            for r, col in zip(rows, cols):
                if cost_mat[r, col] < 1e5:
                    ti, di = tc[r], dc[col]
                    matched.append((ti, di))
                    unmatched_t.discard(ti)
                    unmatched_d.discard(di)

        return matched, sorted(unmatched_t), sorted(unmatched_d)

    def step(
        self,
        det_boxes: np.ndarray,
        det_scores: np.ndarray,
        det_labels: np.ndarray,
        timestamp: float,
        lidar2global: Optional[np.ndarray] = None,
        scene_token: Optional[str] = None,
        query_indices: Optional[np.ndarray] = None,
        det_embs: Optional[np.ndarray] = None,
        det_fut_vel: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], np.ndarray]:
        """Process one frame causally and return (boxes[K,7], scores[K], labels[K], track_ids[K], q_idx[K])."""
        ts_sec = float(timestamp)
        if abs(ts_sec) > 1e14:
            ts_sec *= 1e-9  # nanoseconds -> seconds
        elif abs(ts_sec) > 1e11:
            ts_sec *= 1e-6  # microseconds -> seconds

        if (
            self.last_ts is None
            or abs(ts_sec - self.last_ts) > 10.0
            or ts_sec < self.last_ts
            or (scene_token is not None and scene_token != self.last_scene)
        ):
            self._new_clip(scene_token, ts_sec)

        dt = float(ts_sec - self.last_ts) if self.last_ts is not None else 0.1
        if dt <= 1e-4 or dt > 1.5:
            dt = 0.1

        # 1. Propagate active tracks via Gyro-RANSAC + Surge-Sway kinematics
        self._predict_tracks(lidar2global, dt)

        # Save ego-aligned predicted centers for velocity estimation after matching
        pred_xy = [tr.box[:2].copy() for tr in self.tracks]

        # 2. Filter and apply class-aware hull-scale BEV NMS on ROW-Fusion proposals
        det_boxes = np.asarray(det_boxes, dtype=np.float32).reshape(-1, 7)
        det_scores = np.asarray(det_scores, dtype=np.float32).reshape(-1)
        det_labels = np.asarray(det_labels, dtype=np.int64).reshape(-1)
        if query_indices is None:
            query_indices = np.arange(len(det_boxes), dtype=np.int64)
        else:
            query_indices = np.asarray(query_indices, dtype=np.int64).reshape(-1)
        if det_embs is not None:
            det_embs = np.asarray(det_embs, dtype=np.float32)
            norms = np.linalg.norm(det_embs, axis=-1, keepdims=True)
            det_embs = det_embs / np.maximum(norms, 1e-6)
        if det_fut_vel is not None:
            det_fut_vel = np.asarray(det_fut_vel, dtype=np.float32).reshape(-1, 2)

        if len(det_boxes) > 0:
            vm = det_scores >= self.low_thr
            det_boxes, det_scores, det_labels, query_indices = (
                det_boxes[vm],
                det_scores[vm],
                det_labels[vm],
                query_indices[vm],
            )
            if det_embs is not None:
                det_embs = det_embs[vm]
            if det_fut_vel is not None:
                det_fut_vel = det_fut_vel[vm]
        if len(det_boxes) > 1:
            keep = _scale_aware_bev_nms(
                det_boxes, det_scores, det_labels, DEFAULT_NMS_RADII, iou_thr=self.nms_iou_thr
            )
            det_boxes, det_scores, det_labels, query_indices = (
                det_boxes[keep],
                det_scores[keep],
                det_labels[keep],
                query_indices[keep],
            )
            if det_embs is not None:
                det_embs = det_embs[keep]
            if det_fut_vel is not None:
                det_fut_vel = det_fut_vel[keep]

        # 3. Two-Stage Hungarian Association (High-confidence first, then Low-confidence recovery)
        high_dets = [i for i in range(len(det_scores)) if det_scores[i] >= self.high_thr]
        low_dets = [i for i in range(len(det_scores)) if self.low_thr <= det_scores[i] < self.high_thr]
        all_trks = list(range(len(self.tracks)))

        m1, rem_t1, rem_high = self._match_stage(all_trks, high_dets, det_boxes, det_labels, det_embs)
        m2, rem_t2, _ = self._match_stage(rem_t1, low_dets, det_boxes, det_labels, det_embs)

        # 4. Update matched tracks (Bow-Stern 180-deg rectifier + Surge-Sway velocity + Causal score + Re-ID)
        for ti, di in m1 + m2:
            tr = self.tracks[ti]
            nb = det_boxes[di].copy()
            ns = float(det_scores[di])

            # Section IV-D Online 180-deg Bow-Stern Polarity Rectifier
            if self.use_polarity_rect and tr.cls != BUOY_CLS:
                if math.cos(float(nb[6]) - float(tr.box[6])) < -0.5:
                    nb[6] = _wrap_pi(float(nb[6]) + math.pi)

            # Estimate hull-frame surge/sway velocity from ego-aligned residual
            if tr.cls != BUOY_CLS and dt > 0.01:
                prev_obs_dx = float(nb[0] - pred_xy[ti][0])
                prev_obs_dy = float(nb[1] - pred_xy[ti][1])
                yaw = float(nb[6])
                dv_s = (prev_obs_dx * math.cos(yaw) + prev_obs_dy * math.sin(yaw)) / dt
                dv_w = (-prev_obs_dx * math.sin(yaw) + prev_obs_dy * math.cos(yaw)) / dt
                max_v = DEFAULT_MAX_SPEED[tr.cls]
                new_vs = float(np.clip(tr.v_surge + self.vel_ema * dv_s, -max_v, max_v))
                new_vw = float(np.clip((tr.v_sway + self.vel_ema * dv_w) * self.sway_damping, -0.4 * max_v, 0.4 * max_v))
                tr.v_surge = new_vs
                tr.v_sway = new_vw

            # Stabilize size & elevation with light EMA; keep crisp current-frame x,y
            a = self.box_ema
            tr.box[0] = nb[0]
            tr.box[1] = nb[1]
            tr.box[2] = a * nb[2] + (1.0 - a) * tr.box[2]
            tr.box[3:6] = a * nb[3:6] + (1.0 - a) * tr.box[3:6]
            tr.box[6] = nb[6]

            if det_embs is not None:
                ne = det_embs[di]
                if tr.emb is None:
                    tr.emb = ne.copy()
                else:
                    blended = self.emb_ema * ne + (1.0 - self.emb_ema) * tr.emb
                    tr.emb = (blended / max(float(np.linalg.norm(blended)), 1e-6)).astype(np.float32)
            if det_fut_vel is not None:
                tr.pred_dxy = det_fut_vel[di].copy()

            tr.ema_score = self.score_ema_alpha * ns + (1.0 - self.score_ema_alpha) * tr.ema_score
            tr.score = (1.0 - self.score_out_blend) * ns + self.score_out_blend * tr.ema_score
            tr.hits += 1
            tr.age += 1
            tr.disappear = 0
            tr.query_idx = int(query_indices[di])

        # 5. Update unmatched tracks (coasting memory with exponential score decay)
        for ti in rem_t2:
            tr = self.tracks[ti]
            tr.disappear += 1
            tr.age += 1
            tr.score *= self.coast_decay
            tr.query_idx = -1

        # 6. Birth new tracks from unmatched proposals >= birth_thr
        birth_cands = rem_high + [i for i in low_dets if det_scores[i] >= self.birth_thr and all(di != i for _, di in m2)]
        for di in birth_cands:
            if det_scores[di] < self.birth_thr:
                continue
            tr = _OnlineTrackState(
                tid=self.next_id,
                box=det_boxes[di],
                cls=int(det_labels[di]),
                score=float(det_scores[di]),
                query_idx=int(query_indices[di]),
                emb=det_embs[di] if det_embs is not None else None,
                pred_dxy=det_fut_vel[di] if det_fut_vel is not None else None,
            )
            self.next_id += 1
            self.tracks.append(tr)

        # 7. Retire expired or duplicate-converged active tracks
        alive: List[_OnlineTrackState] = []
        for tr in self.tracks:
            max_age = max(1, int(round(DEFAULT_MAX_AGE[tr.cls] * self.max_age_scale)))
            if tr.disappear <= max_age:
                alive.append(tr)

        # Deduplicate active tracks that converged onto the same physical hull
        if len(alive) > 1:
            alive.sort(key=lambda t: (t.disappear == 0, t.hits >= self.min_hits, t.score), reverse=True)
            kept: List[_OnlineTrackState] = []
            for tr in alive:
                dup = False
                for kt in kept:
                    if kt.cls != tr.cls:
                        continue
                    d = math.hypot(float(tr.box[0] - kt.box[0]), float(tr.box[1] - kt.box[1]))
                    r_dup = max(DEFAULT_NMS_RADII[tr.cls], 0.30 * min(float(kt.box[3]), float(kt.box[4])))
                    if d < r_dup:
                        dup = True
                        break
                if not dup:
                    kept.append(tr)
            alive = kept
        self.tracks = alive

        # 8. Build strictly online causal output for current frame
        try:
            import torch.distributed as _dist
            _rk = _dist.get_rank() if (_dist.is_available() and _dist.is_initialized()) else 0
        except Exception:
            _rk = 0
        out_boxes, out_scores, out_labels, out_ids, out_qidx = [], [], [], [], []
        for tr in self.tracks:
            if tr.disappear == 0:
                if tr.hits >= self.min_hits or self.frame_idx < self.min_hits or tr.score >= self.init_high_thr:
                    sc = tr.score if tr.hits >= self.min_hits else tr.score * self.birth_score_scale
                    out_boxes.append(tr.box.copy())
                    out_scores.append(sc)
                    out_labels.append(tr.cls)
                    out_ids.append(f"r{_rk}-{self.seq_id}-{tr.tid}")
                    out_qidx.append(tr.query_idx)
            elif tr.disappear <= self.max_coast_out and tr.hits >= max(2, self.min_hits):
                out_boxes.append(tr.box.copy())
                out_scores.append(tr.score)
                out_labels.append(tr.cls)
                out_ids.append(f"r{_rk}-{self.seq_id}-{tr.tid}")
                out_qidx.append(-1)

        self.last_l2g = lidar2global.copy() if lidar2global is not None else None
        self.last_ts = ts_sec
        self.frame_idx += 1

        if not out_boxes:
            return (
                np.zeros((0, 7), np.float32),
                np.zeros((0,), np.float32),
                np.zeros((0,), np.int64),
                [],
                np.zeros((0,), np.int64),
            )
        return (
            np.stack(out_boxes, axis=0).astype(np.float32),
            np.asarray(out_scores, dtype=np.float32),
            np.asarray(out_labels, dtype=np.int64),
            out_ids,
            np.asarray(out_qidx, dtype=np.int64),
        )
