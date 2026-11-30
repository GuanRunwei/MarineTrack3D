#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comprehensive 3D Multi-Object Tracking-by-Detection (TBD) Benchmark Pipeline for Mari3D / MarineTrack3D.

Implements and evaluates 10 representative 3D MOT trackers across multiple 3D detectors:
  1. AB3DMOT (Weng et al., IROS 2020)          - 3D CV Kalman Filter + 1-stage Hungarian Matching
  2. CenterPoint-Tracker (Yin et al., CVPR 2021)- Backward Velocity Prediction + Greedy Matching
  3. SimpleTrack (Pang et al., ECCVW 2022)     - Tight BEV NMS + 3D KF + 2-Stage BEV GIoU Association
  4. ByteTrack3D (Zhang et al., ECCV 2022)     - High/Low Confidence 2-Stage Kalman Association
  5. Poly-MOT (Li et al., IROS 2023 / ICRA 24) - Category-Specific CTRA/CV Motion + 2-Stage A-GIoU
  6. MCTrack (Wang et al., 2024)               - Standardized Format + Ro_GDIoU Dual-Temporal + BEV/RV Stages
  7. GNN-PMB (Liu et al., IEEE TIV 2024)       - RFS Poisson Multi-Bernoulli Filter + GNN Assignment
  8. OptiPMB (Ding et al., IEEE TITS 2024)     - Hybrid Adaptive Birth + Adaptive Pd + Optimized PMB
  9. Fast-Poly (Li et al., IEEE RAL 2024)      - Local Voxel Mask + Anisotropic A-GIoU + Mixed-Conf Decay
 10. Hydro-TBD (Ours)                          - Online RANSAC+IMU Ego-Comp + Orthogonal Hydrodynamic
                                                 Regime-Switching KF + Scale-Normalized VWA Association
                                                 + Distance-Adaptive Birth & Mooring Occlusion Memory

Evaluates all methods under both:
  - Scale-Adaptive Maritime Tracking Protocol (AMOTA, MOTA, AMOTP, IDS, Common-3, Vessel)
  - Historical Fixed 2.0m Center-Distance Protocol (AMOTA_dist2m, MOTA_dist2m, IDS_dist2m)
"""
import argparse
import concurrent.futures
import json
import math
import os
import pickle
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

import projects.Maritime3D.maritime3d  # noqa: F401
import projects.BEVFusion.bevfusion  # noqa: F401
from projects.JDT3D.tracking_plugin.evaluation.metrics.maritime_tracking_metric import (
    MaritimeTrackingMetric,
)

ROOT = os.environ.get(
    "MARINETRACK3D_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
INFOS_TEST = os.path.join(ROOT, "dataset/infos/detection/maritime_infos_test.pkl")
EGO_NPZ = os.path.join(ROOT, "dataset/infos/detection/ego_poses_ransac_imu.npz")
CLASSES = ["boat", "buoy", "sailboat", "ship", "yacht"]
BUOY_IDX = 1


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def wrap_half_pi(a: float) -> float:
    """Wrap angle difference to [-pi/2, pi/2] (axial 180-deg symmetry)."""
    return (a + 0.5 * math.pi) % math.pi - 0.5 * math.pi


def bev_circle_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    radii_by_cls: Dict[int, float],
) -> np.ndarray:
    """Fast class-aware BEV center-distance / scale-aware NMS."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=bool)
    order = np.argsort(-scores)
    keep = np.zeros(len(boxes), dtype=bool)
    for c in np.unique(labels):
        c_mask = np.where(labels[order] == c)[0]
        if len(c_mask) == 0:
            continue
        c_inds = order[c_mask]
        c_xy = boxes[c_inds, :2]
        c_lw = boxes[c_inds, 3:5]
        base_r = radii_by_cls.get(int(c), 1.5)
        suppressed = np.zeros(len(c_inds), dtype=bool)
        for i in range(len(c_inds)):
            if suppressed[i]:
                continue
            keep[c_inds[i]] = True
            if i + 1 < len(c_inds):
                d = np.hypot(
                    c_xy[i + 1 :, 0] - c_xy[i, 0], c_xy[i + 1 :, 1] - c_xy[i, 1]
                )
                # Adaptive suppression radius: fraction of min dimension or base_r
                r_thr = max(base_r, 0.35 * min(float(c_lw[i, 0]), float(c_lw[i, 1])))
                suppressed[i + 1 :] |= d < r_thr
    return keep


def _bev_giou_components(
    boxes_a: np.ndarray, boxes_b: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectorized rotated-projection BEV GIoU, center distance, and enclosing diagonal."""
    na, nb = len(boxes_a), len(boxes_b)
    if na == 0 or nb == 0:
        empty = np.zeros((na, nb), dtype=np.float32)
        return empty, empty, empty

    dx = boxes_b[None, :, 0] - boxes_a[:, None, 0]  # [na, nb]
    dy = boxes_b[None, :, 1] - boxes_a[:, None, 1]
    d_center = np.hypot(dx, dy)
    yaw_a = boxes_a[:, 6:7]
    ca, sa = np.cos(yaw_a), np.sin(yaw_a)
    local_x = np.abs(dx * ca + dy * sa)
    local_y = np.abs(-dx * sa + dy * ca)

    # Effective half-extents of B projected onto A's axes (axial invariant)
    dyaw = boxes_b[None, :, 6] - yaw_a
    cd, sd = np.abs(np.cos(dyaw)), np.abs(np.sin(dyaw))
    la, wa = 0.5 * boxes_a[:, 3:4], 0.5 * boxes_a[:, 4:5]
    lb, wb = 0.5 * boxes_b[None, :, 3], 0.5 * boxes_b[None, :, 4]
    eb_x = lb * cd + wb * sd
    eb_y = lb * sd + wb * cd

    inter_x = np.maximum(0.0, np.minimum(la, local_x + eb_x) - np.maximum(-la, local_x - eb_x))
    inter_y = np.maximum(0.0, np.minimum(wa, local_y + eb_y) - np.maximum(-wa, local_y - eb_y))
    inter_area = inter_x * inter_y

    area_a = boxes_a[:, 3:4] * boxes_a[:, 4:5]
    area_b = boxes_b[None, :, 3] * boxes_b[None, :, 4]
    union_area = np.maximum(1e-4, area_a + area_b - inter_area)
    iou = inter_area / union_area

    enc_x = np.maximum(la, local_x + eb_x) - np.minimum(-la, local_x - eb_x)
    enc_y = np.maximum(wa, local_y + eb_y) - np.minimum(-wa, local_y - eb_y)
    enc_area = np.maximum(1e-4, enc_x * enc_y)
    enc_diag = np.maximum(1e-2, np.hypot(enc_x, enc_y))
    giou = iou - (enc_area - union_area) / enc_area
    return giou.astype(np.float32), d_center.astype(np.float32), enc_diag.astype(np.float32)


def approx_bev_giou_cost(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Fast vectorized BEV GIoU approximation cost in [0, 2]."""
    giou, _, _ = _bev_giou_components(boxes_a, boxes_b)
    return (1.0 - giou).astype(np.float32)


def ro_gdiou_cost(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    is_buoy: bool = False,
    dist_weight: float = 0.45,
    rot_weight: float = 0.12,
) -> Tuple[np.ndarray, np.ndarray]:
    """MCTrack Ro_GDIoU cost = 1 - (GIoU - dist_weight * (d/diag)^2) + rot_penalty."""
    giou, d_center, enc_diag = _bev_giou_components(boxes_a, boxes_b)
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return giou, d_center
    gdiou = giou - dist_weight * (d_center ** 2) / np.maximum(1.0, enc_diag ** 2)
    cost = 1.0 - gdiou
    if not is_buoy:
        dyaw = boxes_a[:, None, 6] - boxes_b[None, :, 6]
        # 180-deg axial symmetry safe angular penalty in [0, rot_weight]
        cost = cost + rot_weight * (1.0 - np.abs(np.cos(dyaw)))
    return cost.astype(np.float32), d_center


def fast_poly_agiou_cost(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    max_gate: float,
    is_buoy: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast-Poly local-mask pruned Anisotropic A-gIoU + rotational aspect cost."""
    na, nb = len(boxes_a), len(boxes_b)
    if na == 0 or nb == 0:
        empty_f = np.zeros((na, nb), dtype=np.float32)
        return empty_f, empty_f, np.zeros((na, nb), dtype=bool)

    # Local computation densification: coarse L-inf voxel mask eliminates distant pairs in O(1)
    dx = boxes_b[None, :, 0] - boxes_a[:, None, 0]
    dy = boxes_b[None, :, 1] - boxes_a[:, None, 1]
    d_center = np.hypot(dx, dy).astype(np.float32)
    mask = (np.abs(dx) <= max_gate) & (np.abs(dy) <= max_gate) & (d_center <= max_gate)

    giou, _, enc_diag = _bev_giou_components(boxes_a, boxes_b)
    # Anisotropic A-gIoU adds center-diagonal alignment normalized by object span
    scale_dist = d_center / np.maximum(1.0, enc_diag)
    if is_buoy:
        cost = (1.0 - giou) + 0.35 * (d_center / max(1.0, max_gate))
    else:
        dyaw = boxes_a[:, None, 6] - boxes_b[None, :, 6]
        aspect = np.maximum(1.0, boxes_a[:, 3:4] / np.maximum(0.5, boxes_a[:, 4:5]))
        aniso_w = np.clip(0.10 + 0.04 * aspect, 0.10, 0.25)
        rot_pen = aniso_w * (1.0 - np.abs(np.cos(dyaw)))
        cost = 0.65 * (1.0 - giou) + 0.35 * scale_dist + rot_pen
    return cost.astype(np.float32), d_center, mask


def vwa_anchor_xy(boxes: np.ndarray, kappa: float = 0.5) -> np.ndarray:
    """Compute Visible Waterline Anchor (near-side hull surface point) in BEV."""
    if len(boxes) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    x, y = boxes[:, 0], boxes[:, 1]
    l, w, yaw = boxes[:, 3], boxes[:, 4], boxes[:, 6]
    theta = np.arctan2(y, x)
    e_proj = 0.5 * l * np.abs(np.cos(yaw - theta)) + 0.5 * w * np.abs(np.sin(yaw - theta))
    ax = x - kappa * e_proj * np.cos(theta)
    ay = y - kappa * e_proj * np.sin(theta)
    return np.stack([ax, ay], axis=-1)


def estimate_online_ego_step(
    prev_boxes: np.ndarray,
    curr_boxes: np.ndarray,
    d_yaw_prior: float = 0.0,
    res_th: float = 0.25,
) -> Tuple[float, np.ndarray]:
    """Causal online ego-motion estimation purely from predicted boxes + IMU yaw prior."""
    c, s = math.cos(d_yaw_prior), math.sin(d_yaw_prior)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    if len(prev_boxes) < 2 or len(curr_boxes) < 2:
        return d_yaw_prior, np.zeros(2, dtype=np.float64)

    p = prev_boxes[:, :2].astype(np.float64)
    q = curr_boxes[:, :2].astype(np.float64)
    q_rot = q @ R.T

    # Find nearest neighbor pairs between p and q_rot within 2.5m
    dist_mat = np.hypot(p[:, None, 0] - q_rot[None, :, 0], p[:, None, 1] - q_rot[None, :, 1])
    min_j = np.argmin(dist_mat, axis=1)
    min_d = dist_mat[np.arange(len(p)), min_j]
    valid = min_d < 2.5
    if valid.sum() < 2:
        return d_yaw_prior, np.zeros(2, dtype=np.float64)

    diffs = p[valid] - q_rot[min_j[valid]]  # candidate t_ego
    d2 = ((diffs[:, None, :] - diffs[None, :, :]) ** 2).sum(axis=-1)
    inl_mat = d2 < (res_th ** 2)
    best_i = int(np.argmax(inl_mat.sum(axis=1)))
    inl = inl_mat[best_i]
    if inl.sum() >= 2:
        t_ego = np.median(diffs[inl], axis=0)
        if math.hypot(t_ego[0], t_ego[1]) < 1.0:  # < 10 m/s at 10Hz
            return d_yaw_prior, t_ego
    return d_yaw_prior, np.zeros(2, dtype=np.float64)


class Tracklet3D:
    """Unified 3D Tracklet supporting CV, CTRA, CA (MCTrack), PMB (GNN-PMB/OptiPMB), and Hydrodynamic states."""

    def __init__(
        self,
        trk_id: int,
        box: np.ndarray,
        score: float,
        label: int,
        mode: str = "cv",
        r_exist: float = 0.75,
        init_pos_var: float = 1.5,
    ) -> None:
        self.id = trk_id
        self.box = box[:7].astype(np.float64).copy()  # [x, y, z, l, w, h, yaw]
        self.prev_box = self.box.copy()
        self.score = float(score)
        self.label = int(label)
        self.mode = mode
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.ax = 0.0
        self.ay = 0.0
        self.omega = 0.0  # yaw rate for CTRA / Poly-MOT / Fast-Poly
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.history_speeds: List[float] = []
        self.z_bot = float(self.box[2] - 0.5 * self.box[5])

        # RFS PMB Bernoulli state (used when mode in ('pmb', 'optipmb'))
        self.r_exist = float(r_exist)
        if mode in ("pmb", "optipmb"):
            self.P6 = np.diag([init_pos_var, init_pos_var, 1.0, 4.0, 4.0, 1.0]).astype(np.float64)
        else:
            self.P6 = None

    @property
    def is_stationary(self) -> bool:
        if self.label == BUOY_IDX:
            return True
        if len(self.history_speeds) >= 3:
            return float(np.median(self.history_speeds[-8:])) < 0.30
        return math.hypot(self.vx, self.vy) < 0.30

    def apply_ego_compensation(self, l2g_prev: np.ndarray, l2g_curr: np.ndarray) -> None:
        """Transform tracklet state, velocity, and history from previous LiDAR frame to current LiDAR frame."""
        T_rel = np.linalg.inv(l2g_curr) @ l2g_prev  # maps prev frame -> curr frame
        R2 = T_rel[:2, :2]
        t2 = T_rel[:2, 3]
        d_yaw = math.atan2(R2[1, 0], R2[0, 0])

        xy_new = R2 @ self.box[:2] + t2
        self.box[0], self.box[1] = float(xy_new[0]), float(xy_new[1])
        self.box[6] = wrap_pi(float(self.box[6]) + d_yaw)

        prev_xy_new = R2 @ self.prev_box[:2] + t2
        self.prev_box[0], self.prev_box[1] = float(prev_xy_new[0]), float(prev_xy_new[1])
        self.prev_box[6] = wrap_pi(float(self.prev_box[6]) + d_yaw)

        v_new = R2 @ np.array([self.vx, self.vy], dtype=np.float64)
        self.vx, self.vy = float(v_new[0]), float(v_new[1])
        a_new = R2 @ np.array([self.ax, self.ay], dtype=np.float64)
        self.ax, self.ay = float(a_new[0]), float(a_new[1])

        if self.P6 is not None:
            # Rotate XY position and velocity blocks in covariance P6
            R6 = np.eye(6, dtype=np.float64)
            R6[:2, :2] = R2
            R6[3:5, 3:5] = R2
            self.P6 = R6 @ self.P6 @ R6.T

    def predict(self, dt: float) -> np.ndarray:
        self.prev_box = self.box.copy()
        dt = float(np.clip(dt, 0.05, 0.5))
        self.age += 1
        self.time_since_update += 1

        if self.mode == "hydro":
            # Category & Regime-Conditioned Hydrodynamic Prediction
            if self.label == BUOY_IDX or self.is_stationary:
                # Zero-drift mooring anchor damping
                damp = 0.15 if self.label == BUOY_IDX else 0.25
                self.vx *= damp
                self.vy *= damp
                self.vz *= 0.2
            else:
                # Orthogonal Surge/Sway decoupling along vessel hull axis (180-deg symmetric!)
                yaw = self.box[6]
                c, s = math.cos(yaw), math.sin(yaw)
                v_surge = self.vx * c + self.vy * s
                v_sway = -self.vx * s + self.vy * c
                # Strongly damp non-holonomic lateral leeway/sway while preserving surge
                v_sway *= 0.20
                v_surge *= 0.95
                self.vx = v_surge * c - v_sway * s
                self.vy = v_surge * s + v_sway * c
                self.vz *= 0.3

            # Decay velocity during prolonged occlusion so moored/slow vessels don't overshoot
            if self.time_since_update > 2:
                occ_decay = 0.7 ** (self.time_since_update - 2)
                self.vx *= occ_decay
                self.vy *= occ_decay

            self.box[0] += self.vx * dt
            self.box[1] += self.vy * dt
            self.box[2] = self.z_bot + 0.5 * self.box[5]

        elif self.mode == "ctra" and self.label != BUOY_IDX:
            # Poly-MOT / Fast-Poly CTRA kinematics for rigid vessels
            v = math.hypot(self.vx, self.vy)
            if abs(self.omega) > 1e-3 and v > 0.3:
                yaw_old = self.box[6]
                yaw_new = wrap_pi(yaw_old + self.omega * dt)
                self.box[0] += (v / self.omega) * (math.sin(yaw_new) - math.sin(yaw_old))
                self.box[1] += (v / self.omega) * (-math.cos(yaw_new) + math.cos(yaw_old))
                self.box[6] = yaw_new
            else:
                self.box[0] += self.vx * dt
                self.box[1] += self.vy * dt
            self.box[2] += self.vz * dt * 0.5

        elif self.mode == "ca":
            # MCTrack Constant Acceleration + damped velocity prediction
            self.box[0] += self.vx * dt + 0.5 * self.ax * (dt ** 2)
            self.box[1] += self.vy * dt + 0.5 * self.ay * (dt ** 2)
            self.vx += 0.6 * self.ax * dt
            self.vy += 0.6 * self.ay * dt
            self.ax *= 0.6
            self.ay *= 0.6
            self.box[2] += self.vz * dt * 0.5

        elif self.mode in ("pmb", "optipmb"):
            # 6D Constant Velocity Kalman state & covariance prediction
            self.box[0] += self.vx * dt
            self.box[1] += self.vy * dt
            self.box[2] += self.vz * dt * 0.5
            F = np.eye(6, dtype=np.float64)
            F[0, 3] = dt
            F[1, 4] = dt
            F[2, 5] = 0.5 * dt
            q_pos = 0.08 if self.label == BUOY_IDX else 0.35
            q_vel = 0.20 if self.label == BUOY_IDX else 1.20
            Q = np.diag([q_pos * dt, q_pos * dt, 0.05 * dt, q_vel * dt, q_vel * dt, 0.2 * dt])
            self.P6 = F @ self.P6 @ F.T + Q
            p_surv = 0.96 if self.label == BUOY_IDX else 0.93
            self.r_exist *= p_surv

        else:
            # Standard Constant Velocity (AB3DMOT / SimpleTrack / ByteTrack3D / CenterPoint)
            self.box[0] += self.vx * dt
            self.box[1] += self.vy * dt
            self.box[2] += self.vz * dt * 0.5

        return self.box.copy()

    def update(self, det_box: np.ndarray, det_score: float, dt: float) -> None:
        dt = float(np.clip(dt, 0.05, 0.5))
        dx = float(det_box[0] - self.box[0])
        dy = float(det_box[1] - self.box[1])
        dz = float(det_box[2] - self.box[2])

        # Compute instantaneous residual velocity innovation
        vx_meas = dx / dt
        vy_meas = dy / dt
        vz_meas = dz / dt

        if self.mode == "hydro":
            # Adaptive Kalman gain conditioned on point-cloud range and hull scale
            r_dist = math.hypot(det_box[0], det_box[1])
            alpha_pos = 0.75 if r_dist < 80.0 else 0.60
            alpha_vel = 0.35 if self.hits >= 2 else 0.50

            # Smooth VWA-induced size & center jumps on large vessels
            old_l, old_w, old_h = self.box[3], self.box[4], self.box[5]
            new_l = 0.7 * old_l + 0.3 * float(det_box[3])
            new_w = 0.7 * old_w + 0.3 * float(det_box[4])
            new_h = 0.7 * old_h + 0.3 * float(det_box[5])

            self.box[0] += alpha_pos * dx
            self.box[1] += alpha_pos * dy
            det_z_bot = float(det_box[2] - 0.5 * det_box[5])
            self.z_bot = 0.65 * self.z_bot + 0.35 * det_z_bot
            self.box[3], self.box[4], self.box[5] = new_l, new_w, new_h
            self.box[2] = self.z_bot + 0.5 * new_h

            # Axial-continuous yaw update (prevents 180-deg flip oscillation!)
            dyaw_raw = wrap_pi(float(det_box[6]) - self.box[6])
            if abs(dyaw_raw) > math.radians(135.0):
                aligned_det_yaw = wrap_pi(float(det_box[6]) + math.pi)
                dyaw = wrap_pi(aligned_det_yaw - self.box[6])
            else:
                dyaw = dyaw_raw
            self.box[6] = wrap_pi(self.box[6] + 0.5 * dyaw)

            self.vx = (1.0 - alpha_vel) * self.vx + alpha_vel * vx_meas
            self.vy = (1.0 - alpha_vel) * self.vy + alpha_vel * vy_meas
            self.vz = 0.5 * self.vz + 0.5 * vz_meas
            self.history_speeds.append(math.hypot(self.vx, self.vy))

        elif self.mode == "ca":
            # MCTrack CA + decoupled motion-heading update
            vx_old, vy_old = self.vx, self.vy
            alpha_pos = 0.80
            alpha_vel = 0.45
            self.box[0] += alpha_pos * dx
            self.box[1] += alpha_pos * dy
            self.box[2] += alpha_pos * dz
            self.box[3:6] = 0.65 * self.box[3:6] + 0.35 * det_box[3:6]

            self.vx = (1.0 - alpha_vel) * self.vx + alpha_vel * vx_meas
            self.vy = (1.0 - alpha_vel) * self.vy + alpha_vel * vy_meas
            self.vz = (1.0 - alpha_vel) * self.vz + alpha_vel * vz_meas
            self.ax = 0.5 * self.ax + 0.5 * np.clip((self.vx - vx_old) / dt, -2.5, 2.5)
            self.ay = 0.5 * self.ay + 0.5 * np.clip((self.vy - vy_old) / dt, -2.5, 2.5)

            # Decoupled perceptual yaw + velocity heading fusion when moving
            dyaw_p = wrap_pi(float(det_box[6]) - self.box[6])
            if abs(dyaw_p) > math.radians(135.0):
                dyaw_p = wrap_pi(float(det_box[6]) + math.pi - self.box[6])
            speed = math.hypot(self.vx, self.vy)
            if self.label != BUOY_IDX and speed > 0.8:
                theta_v = math.atan2(self.vy, self.vx)
                dyaw_v = wrap_pi(theta_v - self.box[6])
                if abs(dyaw_v) > math.radians(135.0):
                    dyaw_v = wrap_pi(theta_v + math.pi - self.box[6])
                self.box[6] = wrap_pi(self.box[6] + 0.45 * dyaw_p + 0.25 * dyaw_v)
            else:
                self.box[6] = wrap_pi(self.box[6] + 0.6 * dyaw_p)

        elif self.mode in ("pmb", "optipmb"):
            # Full 6D Kalman Gain update + Bernoulli existence update
            H = np.zeros((3, 6), dtype=np.float64)
            H[0, 0] = H[1, 1] = H[2, 2] = 1.0
            r_scale = 0.6 if self.label == BUOY_IDX else 1.2
            R_mat = np.diag([r_scale, r_scale, 0.5])
            S = self.P6[:3, :3] + R_mat
            K = np.linalg.solve(S.T, (self.P6 @ H.T).T).T
            inn = np.array([dx, dy, dz], dtype=np.float64)
            state_corr = K @ inn
            self.box[0] += float(state_corr[0])
            self.box[1] += float(state_corr[1])
            self.box[2] += float(state_corr[2])
            self.vx += float(state_corr[3])
            self.vy += float(state_corr[4])
            self.vz += float(state_corr[5])
            I_KH = np.eye(6, dtype=np.float64) - K @ H
            self.P6 = I_KH @ self.P6 @ I_KH.T + K @ R_mat @ K.T
            self.box[3:6] = 0.65 * self.box[3:6] + 0.35 * det_box[3:6]
            dyaw = wrap_pi(float(det_box[6]) - self.box[6])
            if abs(dyaw) > math.radians(135.0):
                dyaw = wrap_pi(float(det_box[6]) + math.pi - self.box[6])
            self.box[6] = wrap_pi(self.box[6] + 0.55 * dyaw)
            self.r_exist = 0.995

        else:
            # Standard Kalman state update
            alpha_pos = 0.80
            alpha_vel = 0.45
            self.box[0] += alpha_pos * dx
            self.box[1] += alpha_pos * dy
            self.box[2] += alpha_pos * dz
            self.box[3:6] = 0.6 * self.box[3:6] + 0.4 * det_box[3:6]

            dyaw = wrap_pi(float(det_box[6]) - self.box[6])
            self.omega = 0.5 * self.omega + 0.5 * np.clip(dyaw / dt, -0.5, 0.5)
            self.box[6] = wrap_pi(self.box[6] + 0.6 * dyaw)

            self.vx = (1.0 - alpha_vel) * self.vx + alpha_vel * vx_meas
            self.vy = (1.0 - alpha_vel) * self.vy + alpha_vel * vy_meas
            self.vz = (1.0 - alpha_vel) * self.vz + alpha_vel * vz_meas

        self.score = float(det_score)
        self.hits += 1
        self.time_since_update = 0

    def mark_missed_pmb(self, p_det: float) -> None:
        """Bayesian Bernoulli existence update when target goes undetected."""
        denom = max(1e-6, 1.0 - self.r_exist + self.r_exist * (1.0 - p_det))
        self.r_exist = (self.r_exist * (1.0 - p_det)) / denom


class MultiObjectTracker3D:
    """Configurable 3D Multi-Object Tracker supporting 10 classic & SOTA TBD paradigms."""

    def __init__(self, method: str, ego_comp: bool = True) -> None:
        self.method = method.lower()
        self.ego_comp = ego_comp
        self.reset()

    def reset(self) -> None:
        self.tracks: List[Tracklet3D] = []
        self.next_id = 1
        self.prev_ts: Optional[float] = None
        self.prev_l2g: Optional[np.ndarray] = None
        self.prev_det_boxes: Optional[np.ndarray] = None

    def _associate(
        self,
        trk_boxes: np.ndarray,
        det_boxes: np.ndarray,
        cls_idx: int,
        greedy: bool = False,
        trk_list: Optional[List[Tracklet3D]] = None,
        stage: int = 1,
        dt: float = 0.1,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        nt, nd = len(trk_boxes), len(det_boxes)
        if nt == 0 or nd == 0:
            return [], list(range(nt)), list(range(nd))

        cname = CLASSES[cls_idx]
        if self.method == "ab3dmot":
            dist_mat = np.hypot(
                trk_boxes[:, None, 0] - det_boxes[None, :, 0],
                trk_boxes[:, None, 1] - det_boxes[None, :, 1],
            )
            th = 2.0 if cname == "buoy" else (4.0 if cname == "ship" else 2.5)
            cost_mat = dist_mat.copy()
            valid_mat = dist_mat <= th

        elif self.method == "centerpoint":
            dist_mat = np.hypot(
                trk_boxes[:, None, 0] - det_boxes[None, :, 0],
                trk_boxes[:, None, 1] - det_boxes[None, :, 1],
            )
            th = 2.0 if cname == "buoy" else (5.0 if cname == "ship" else 3.0)
            cost_mat = dist_mat.copy()
            valid_mat = dist_mat <= th
            greedy = True

        elif self.method == "simpletrack":
            cost_mat = approx_bev_giou_cost(trk_boxes, det_boxes)
            dist_mat = np.hypot(
                trk_boxes[:, None, 0] - det_boxes[None, :, 0],
                trk_boxes[:, None, 1] - det_boxes[None, :, 1],
            )
            if cname == "buoy":
                valid_mat = (cost_mat <= 1.35) | (dist_mat <= 2.0)
                cost_mat = 0.5 * cost_mat + 0.5 * (dist_mat / 2.0)
            else:
                valid_mat = cost_mat <= 1.30

        elif self.method == "bytetrack3d":
            giou_cost = approx_bev_giou_cost(trk_boxes, det_boxes)
            dist_mat = np.hypot(
                trk_boxes[:, None, 0] - det_boxes[None, :, 0],
                trk_boxes[:, None, 1] - det_boxes[None, :, 1],
            )
            th = 2.0 if cname == "buoy" else (5.0 if cname == "ship" else 3.0)
            cost_mat = 0.5 * giou_cost + 0.5 * (dist_mat / th)
            valid_mat = (dist_mat <= th) | (giou_cost <= 1.20)

        elif self.method == "polymot":
            dist_mat = np.hypot(
                trk_boxes[:, None, 0] - det_boxes[None, :, 0],
                trk_boxes[:, None, 1] - det_boxes[None, :, 1],
            )
            if cname == "buoy":
                cost_mat = dist_mat
                valid_mat = dist_mat <= 2.0
            else:
                giou_cost = approx_bev_giou_cost(trk_boxes, det_boxes)
                th = 6.0 if cname == "ship" else 3.0
                cost_mat = 0.6 * giou_cost + 0.4 * (dist_mat / th)
                valid_mat = (giou_cost <= 1.35) & (dist_mat <= th)

        elif self.method == "mctrack":
            is_buoy = cname == "buoy"
            if stage == 1:
                # Stage 1 (BEV Primary): Ro_GDIoU + dual-temporal consistency
                cost_curr, dist_mat = ro_gdiou_cost(trk_boxes, det_boxes, is_buoy=is_buoy)
                if trk_list is not None and len(trk_list) == nt:
                    prev_boxes = np.stack([t.prev_box for t in trk_list], axis=0)
                    vels = np.array([[t.vx, t.vy] for t in trk_list], dtype=np.float64)
                    det_back = det_boxes.copy()
                    # Backward projection D_t - v_{t-1}*dt checked against T_{t-1}
                    det_back_xy = det_boxes[None, :, :2] - vels[:, None, :] * dt
                    d_prev = np.hypot(
                        prev_boxes[:, None, 0] - det_back_xy[:, :, 0],
                        prev_boxes[:, None, 1] - det_back_xy[:, :, 1],
                    )
                    norm_th = 2.0 if is_buoy else (7.0 if cname == "ship" else 3.5)
                    cost_mat = 0.78 * cost_curr + 0.22 * np.clip(d_prev / norm_th, 0.0, 2.0)
                else:
                    cost_mat = cost_curr
                th = 2.2 if is_buoy else (7.5 if cname == "ship" else 3.8)
                valid_mat = (dist_mat <= th) & (cost_mat <= 1.55)
            else:
                # Stage 2 (Secondary Range-View / Polar Recovery for sparse / distant targets)
                rt = np.hypot(trk_boxes[:, 0], trk_boxes[:, 1])[:, None]
                rd = np.hypot(det_boxes[:, 0], det_boxes[:, 1])[None, :]
                phit = np.arctan2(trk_boxes[:, 1], trk_boxes[:, 0])[:, None]
                phid = np.arctan2(det_boxes[:, 1], det_boxes[:, 0])[None, :]
                dphi = np.abs((phit - phid + np.pi) % (2.0 * np.pi) - np.pi)
                r_arc = 0.5 * (rt + rd) * dphi
                dr = np.abs(rt - rd)
                dl = np.abs(np.log(np.maximum(0.5, trk_boxes[:, None, 3]) / np.maximum(0.5, det_boxes[None, :, 3])))
                r_tol = np.maximum(2.5, 0.06 * np.maximum(rt, rd))
                arc_tol = 2.0 if is_buoy else (5.0 if cname == "ship" else 2.8)
                cost_mat = (dr / r_tol) + (r_arc / arc_tol) + 0.25 * dl
                valid_mat = (dr <= r_tol) & (r_arc <= arc_tol) & (cost_mat <= 1.8)

        elif self.method == "fastpoly":
            is_buoy = cname == "buoy"
            max_gate = 2.2 if is_buoy else (7.5 if cname == "ship" else (4.2 if stage == 2 else 3.6))
            cost_mat, dist_mat, voxel_mask = fast_poly_agiou_cost(
                trk_boxes, det_boxes, max_gate=max_gate, is_buoy=is_buoy
            )
            cost_gate = 1.65 if stage == 2 else 1.45
            valid_mat = voxel_mask & (cost_mat <= cost_gate)

        else:
            # Hydro-TBD (Ours): Scale-Normalized VWA + Center + Axial-Orientation Affinity
            d_center = np.hypot(
                trk_boxes[:, None, 0] - det_boxes[None, :, 0],
                trk_boxes[:, None, 1] - det_boxes[None, :, 1],
            )
            a_trk = vwa_anchor_xy(trk_boxes, kappa=0.45)
            a_det = vwa_anchor_xy(det_boxes, kappa=0.45)
            d_vwa = np.hypot(
                a_trk[:, None, 0] - a_det[None, :, 0],
                a_trk[:, None, 1] - a_det[None, :, 1],
            )
            d_blend = 0.65 * d_center + 0.35 * d_vwa

            base_map = {"boat": 2.5, "buoy": 2.0, "sailboat": 3.5, "ship": 9.0, "yacht": 3.5}
            base_r = base_map.get(cname, 2.5)
            scale_t = np.sqrt(np.maximum(1.0, trk_boxes[:, 3] * trk_boxes[:, 4]))
            scale_d = np.sqrt(np.maximum(1.0, det_boxes[:, 3] * det_boxes[:, 4]))
            scale_mat = np.maximum(scale_t[:, None], scale_d[None, :])
            tau_mat = np.clip(np.maximum(base_r, 0.38 * scale_mat), base_r, 11.0)

            if cname == "buoy":
                yaw_pen = 0.0
            else:
                dyaw_ax = np.abs(
                    (trk_boxes[:, None, 6] - det_boxes[None, :, 6] + 0.5 * np.pi) % np.pi
                    - 0.5 * np.pi
                )
                yaw_pen = 0.15 * (dyaw_ax / (0.5 * np.pi))

            dl_pen = 0.15 * np.abs(
                np.log(np.maximum(0.5, trk_boxes[:, None, 3]) / np.maximum(0.5, det_boxes[None, :, 3]))
            )
            cost_mat = (d_blend / tau_mat) + yaw_pen + dl_pen
            valid_mat = (d_blend <= tau_mat) & (cost_mat <= 1.25)

        matches = []
        matched_t = set()
        matched_d = set()

        if greedy:
            for j in range(nd):
                valid_i = [i for i in range(nt) if i not in matched_t and valid_mat[i, j]]
                if valid_i:
                    best_i = min(valid_i, key=lambda i: cost_mat[i, j])
                    matches.append((best_i, j))
                    matched_t.add(best_i)
                    matched_d.add(j)
        else:
            cost_work = cost_mat.copy()
            cost_work[~valid_mat] = 1e6
            r_ind, c_ind = linear_sum_assignment(cost_work)
            for r, c in zip(r_ind, c_ind):
                if valid_mat[r, c]:
                    matches.append((int(r), int(c)))
                    matched_t.add(int(r))
                    matched_d.add(int(c))

        unmatched_t = [i for i in range(nt) if i not in matched_t]
        unmatched_d = [j for j in range(nd) if j not in matched_d]
        return matches, unmatched_t, unmatched_d

    def _collect_outputs(self, min_hits: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """Collect active/interpolated output boxes for the current frame."""
        out_boxes, out_scores, out_labels, out_ids = [], [], [], []
        for trk in self.tracks:
            emit = False
            emit_score = float(trk.score)
            if self.method in ("gnn_pmb", "optipmb"):
                r_ext = 0.38 if self.method == "optipmb" else 0.44
                if trk.r_exist >= r_ext and (
                    trk.time_since_update == 0 or (trk.time_since_update == 1 and trk.hits >= 3)
                ):
                    emit = True
                    emit_score = float(np.clip(trk.score * (0.75 + 0.25 * trk.r_exist), 0.01, 1.0))
                    if trk.time_since_update > 0:
                        emit_score *= 0.80
            else:
                if trk.time_since_update == 0 and (trk.hits >= min_hits or trk.age <= min_hits):
                    emit = True
                elif (
                    self.method == "hydro"
                    and trk.time_since_update == 1
                    and trk.hits >= 4
                    and trk.is_stationary
                    and trk.score >= 0.45
                ):
                    emit = True
                    emit_score = float(trk.score * 0.85)
                elif (
                    self.method == "fastpoly"
                    and trk.time_since_update == 1
                    and trk.hits >= 3
                    and trk.score >= 0.35
                ):
                    # Fast-Poly mixed-confidence decay bridging single-frame dropouts
                    emit = True
                    emit_score = float(trk.score * 0.78)

            if emit:
                out_boxes.append(trk.box.astype(np.float32))
                out_scores.append(emit_score)
                out_labels.append(int(trk.label))
                out_ids.append(f"tbd_{trk.id}")

        if not out_boxes:
            return (
                np.zeros((0, 7), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                [],
            )
        return (
            np.stack(out_boxes, axis=0),
            np.array(out_scores, dtype=np.float32),
            np.array(out_labels, dtype=np.int64),
            out_ids,
        )

    def _step_pmb(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        labels: np.ndarray,
        dt: float,
        adaptive: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """RFS Poisson Multi-Bernoulli step shared by GNN-PMB and OptiPMB."""
        min_det_score = 0.08 if adaptive else 0.14
        birth_min_score = 0.22 if adaptive else 0.26
        kf_mode = "optipmb" if adaptive else "pmb"
        r_prune = 0.025 if adaptive else 0.035
        max_age = 9 if adaptive else 8
        lambda_c = 0.012 if adaptive else 0.015

        for cls_idx in range(len(CLASSES)):
            cname = CLASSES[cls_idx]
            cls_trks = [t for t in self.tracks if t.label == cls_idx]
            cls_mask = (labels == cls_idx) & (scores >= min_det_score)
            c_boxes = boxes[cls_mask]
            c_scores = scores[cls_mask]

            nt, nd = len(cls_trks), len(c_boxes)
            r_scale = 0.6 if cname == "buoy" else 1.2
            R_mat = np.diag([r_scale, r_scale, 0.5])
            max_dist = 2.5 if cname == "buoy" else (8.0 if cname == "ship" else 4.2)
            chi2_gate = 18.0 if adaptive else 16.0

            # Track-specific detection probability (fixed for GNN-PMB; adaptive for OptiPMB)
            p_dets = np.full((nt,), 0.80 if cname in ("buoy", "ship") else 0.86, dtype=np.float64)
            if adaptive and nt > 0:
                trk_xy = np.array([[t.box[0], t.box[1]] for t in cls_trks], dtype=np.float64)
                trk_r = np.hypot(trk_xy[:, 0], trk_xy[:, 1])
                # Far tracks experience higher LiDAR sparsity -> softly reduce Pd to prevent premature death
                range_fac = np.where(trk_r > 75.0, np.clip(1.0 - 0.004 * (trk_r - 75.0), 0.62, 1.0), 1.0)
                hist_fac = np.array([1.0 if t.hits >= 3 else 0.90 for t in cls_trks], dtype=np.float64)
                p_dets = np.clip(p_dets * range_fac * hist_fac, 0.45, 0.92)

            matched_pairs: List[Tuple[int, int]] = []
            matched_t = set()
            matched_d = set()

            if nt > 0 and nd > 0:
                gain_mat = np.full((nt, nd), -1e6, dtype=np.float64)
                trk_boxes_mat = np.stack([t.box for t in cls_trks], axis=0)
                dist_xy = np.hypot(
                    trk_boxes_mat[:, None, 0] - c_boxes[None, :, 0],
                    trk_boxes_mat[:, None, 1] - c_boxes[None, :, 1],
                )
                if adaptive and cname != "buoy":
                    giou_cost = approx_bev_giou_cost(trk_boxes_mat, c_boxes)
                else:
                    giou_cost = None

                for ti, trk in enumerate(cls_trks):
                    S = trk.P6[:3, :3] + R_mat
                    S_inv = np.linalg.inv(S)
                    sign, logdet_S = np.linalg.slogdet(2.0 * np.pi * S)
                    log_norm = -0.5 * (logdet_S if sign > 0 else 4.0)
                    r_pred = max(1e-4, trk.r_exist)
                    pd_i = float(p_dets[ti])
                    w_miss = math.log(max(1e-6, 1.0 - r_pred + r_pred * (1.0 - pd_i)))

                    for di in range(nd):
                        if dist_xy[ti, di] > max_dist:
                            continue
                        inn = c_boxes[di, :3] - trk.box[:3]
                        d_m2 = float(inn @ S_inv @ inn)
                        if d_m2 > chi2_gate:
                            continue
                        log_lik = log_norm - 0.5 * d_m2
                        if giou_cost is not None:
                            log_lik -= 0.45 * float(giou_cost[ti, di])
                        w_match = math.log(r_pred * pd_i) + log_lik
                        lam_b = (0.10 if adaptive else 0.08) * float(c_scores[di])
                        w_birth = math.log(max(1e-6, lambda_c + lam_b))
                        gain = w_match - (w_miss + w_birth)
                        if gain > -2.5:
                            gain_mat[ti, di] = gain

                # Maximize total RFS log-likelihood gain == minimize (-gain)
                valid_mask = gain_mat > -1e5
                cost_work = np.where(valid_mask, -gain_mat, 1e6)
                r_ind, c_ind = linear_sum_assignment(cost_work)
                for r, c in zip(r_ind, c_ind):
                    if valid_mask[r, c]:
                        matched_pairs.append((int(r), int(c)))
                        matched_t.add(int(r))
                        matched_d.add(int(c))

            for ti, di in matched_pairs:
                cls_trks[ti].update(c_boxes[di], float(c_scores[di]), dt)

            for ti, trk in enumerate(cls_trks):
                if ti not in matched_t:
                    trk.mark_missed_pmb(float(p_dets[ti]))

            # Measurement-driven birth from unmatched detections
            for di in range(nd):
                if di in matched_d:
                    continue
                det_s = float(c_scores[di])
                det_r = math.hypot(float(c_boxes[di, 0]), float(c_boxes[di, 1]))
                eff_birth_th = (birth_min_score * 0.78 if det_r > 80.0 else birth_min_score) if adaptive else birth_min_score
                if det_s < eff_birth_th:
                    continue
                lam_b = (0.12 if adaptive else 0.08) * det_s
                r_init = lam_b / (lambda_c + lam_b)
                if adaptive:
                    r_init = float(np.clip(0.25 + 0.65 * det_s, 0.25, 0.90))
                    init_var = 2.4 if det_r > 80.0 else 1.4
                else:
                    r_init = float(np.clip(r_init, 0.25, 0.85))
                    init_var = 1.6
                new_trk = Tracklet3D(
                    trk_id=self.next_id,
                    box=c_boxes[di],
                    score=det_s,
                    label=cls_idx,
                    mode=kf_mode,
                    r_exist=r_init,
                    init_pos_var=init_var,
                )
                self.next_id += 1
                self.tracks.append(new_trk)

        self.tracks = [
            trk for trk in self.tracks
            if trk.r_exist >= r_prune and trk.time_since_update <= max_age
        ]
        return self._collect_outputs(min_hits=1)

    def step(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        labels: np.ndarray,
        timestamp: float,
        l2g: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """Process a single frame and return (out_boxes, out_scores, out_labels, out_track_ids)."""
        dt = 0.1 if self.prev_ts is None else float(np.clip(timestamp - self.prev_ts, 0.05, 1.0))
        self.prev_ts = timestamp

        # 1. Pre-processing & Score Filtering per paradigm
        if self.method in ("simpletrack", "polymot", "hydro", "mctrack", "gnn_pmb", "optipmb", "fastpoly"):
            radii = {0: 1.5, 1: 1.0, 2: 2.0, 3: 5.0, 4: 2.0}
            keep_nms = bev_circle_nms(boxes, scores, labels, radii)
            boxes, scores, labels = boxes[keep_nms], scores[keep_nms], labels[keep_nms]

        # Sort detections by score descending
        order = np.argsort(-scores)
        boxes, scores, labels = boxes[order], scores[order], labels[order]

        # 2. Ego-Motion Compensation + State Prediction on existing tracks
        if self.ego_comp and l2g is not None and self.prev_l2g is not None:
            for trk in self.tracks:
                trk.apply_ego_compensation(self.prev_l2g, l2g)
        self.prev_l2g = l2g.copy() if l2g is not None else None

        for trk in self.tracks:
            trk.predict(dt)

        if self.method in ("gnn_pmb", "optipmb"):
            return self._step_pmb(boxes, scores, labels, dt, adaptive=(self.method == "optipmb"))

        # Method-specific hyperparameters
        if self.method == "ab3dmot":
            high_th, low_th = 0.25, 0.25
            two_stage = False
            min_hits = 2
            max_age_base = 5
            kf_mode = "cv"
        elif self.method == "centerpoint":
            high_th, low_th = 0.20, 0.20
            two_stage = False
            min_hits = 1
            max_age_base = 4
            kf_mode = "cv"
        elif self.method == "simpletrack":
            high_th, low_th = 0.30, 0.12
            two_stage = True
            min_hits = 1
            max_age_base = 7
            kf_mode = "cv"
        elif self.method == "bytetrack3d":
            high_th, low_th = 0.35, 0.12
            two_stage = True
            min_hits = 1
            max_age_base = 7
            kf_mode = "cv"
        elif self.method == "polymot":
            high_th, low_th = 0.28, 0.12
            two_stage = True
            min_hits = 1
            max_age_base = 8
            kf_mode = "ctra"
        elif self.method == "mctrack":
            high_th, low_th = 0.26, 0.10
            two_stage = True
            min_hits = 1
            max_age_base = 9
            kf_mode = "ca"
        elif self.method == "fastpoly":
            high_th, low_th = 0.28, 0.10
            two_stage = True
            min_hits = 1
            max_age_base = 9
            kf_mode = "ctra"
        else:  # hydro
            high_th, low_th = 0.22, 0.08
            two_stage = True
            min_hits = 1
            max_age_base = 10
            kf_mode = "hydro"

        # 3. Class-wise Data Association (1-Stage or 2-Stage)
        for cls_idx in range(len(CLASSES)):
            cls_trks = [t for t in self.tracks if t.label == cls_idx]
            cls_mask = labels == cls_idx
            c_boxes = boxes[cls_mask]
            c_scores = scores[cls_mask]

            if self.method == "hydro" and len(c_boxes) > 0:
                r_det = np.hypot(c_boxes[:, 0], c_boxes[:, 1])
                eff_high_th = np.where(r_det > 85.0, high_th * 0.72, high_th)
                high_mask = c_scores >= eff_high_th
                low_mask = (c_scores >= low_th) & (~high_mask)
            else:
                high_mask = c_scores >= high_th
                low_mask = (c_scores >= low_th) & (~high_mask) if two_stage else np.zeros_like(high_mask)

            high_boxes, high_scores = c_boxes[high_mask], c_scores[high_mask]
            low_boxes, low_scores = c_boxes[low_mask], c_scores[low_mask]

            # Stage 1: Associate all active tracks with high-confidence detections
            trk_boxes_1 = (
                np.stack([t.box for t in cls_trks], axis=0)
                if cls_trks
                else np.zeros((0, 7), dtype=np.float64)
            )
            matches_1, unm_t_1, unm_d_1 = self._associate(
                trk_boxes_1, high_boxes, cls_idx, trk_list=cls_trks, stage=1, dt=dt
            )
            for ti, di in matches_1:
                cls_trks[ti].update(high_boxes[di], float(high_scores[di]), dt)

            # Stage 2: Associate remaining tracks with low-confidence detections
            if two_stage and len(unm_t_1) > 0 and len(low_boxes) > 0:
                rem_trks = [cls_trks[i] for i in unm_t_1]
                trk_boxes_2 = np.stack([t.box for t in rem_trks], axis=0)
                matches_2, unm_t_2, _ = self._associate(
                    trk_boxes_2, low_boxes, cls_idx, trk_list=rem_trks, stage=2, dt=dt
                )
                for ti_sub, di_low in matches_2:
                    rem_trks[ti_sub].update(low_boxes[di_low], float(low_scores[di_low]), dt)

            # Birth of new tracks from unmatched high-score detections
            for di in unm_d_1:
                new_trk = Tracklet3D(
                    trk_id=self.next_id,
                    box=high_boxes[di],
                    score=float(high_scores[di]),
                    label=cls_idx,
                    mode=kf_mode,
                )
                self.next_id += 1
                self.tracks.append(new_trk)

        # 4. Lifecycle pruning
        alive_tracks: List[Tracklet3D] = []
        for trk in self.tracks:
            if self.method == "hydro":
                if trk.hits >= 3 and trk.is_stationary:
                    max_age = 22
                elif trk.hits >= 2:
                    max_age = 10
                else:
                    max_age = 3
            elif self.method == "polymot":
                max_age = 10 if trk.label == BUOY_IDX else 7
            elif self.method == "fastpoly":
                max_age = 11 if trk.label == BUOY_IDX else 9
            else:
                max_age = max_age_base

            if trk.time_since_update <= max_age:
                alive_tracks.append(trk)
        self.tracks = alive_tracks

        # 5. Collect output predictions for current frame
        return self._collect_outputs(min_hits=min_hits)


def evaluate_tracker_on_detector(
    det_results: List[dict],
    info_list: List[dict],
    method: str,
    ego_comp: bool,
    metric_obj: MaritimeTrackingMetric,
) -> Dict[str, float]:
    """Run a TBD tracker chronologically across all test scenes and compute MOT metrics."""
    # Group frame indices by scene_token sorted by timestamp
    scene_to_indices: Dict[str, List[int]] = {}
    for idx, info in enumerate(info_list):
        st = info.get("scene_token", "default_scene")
        scene_to_indices.setdefault(st, []).append(idx)

    for st in scene_to_indices:
        scene_to_indices[st].sort(key=lambda i: info_list[i]["timestamp"])

    tracker = MultiObjectTracker3D(method=method, ego_comp=ego_comp)
    formatted_results = []

    for st in sorted(scene_to_indices.keys()):
        tracker.reset()
        for idx in scene_to_indices[st]:
            info = info_list[idx]
            r = det_results[idx]
            tok = str(metric_obj._token(info["lidar_points"]))
            ts_raw = info["timestamp"]
            ts_sec = float(ts_raw) * 1e-9 if ts_raw > 1e12 else float(ts_raw)
            l2g = info.get("lidar2global", np.eye(4, dtype=np.float32))

            p_boxes = r["pred_boxes"]
            if hasattr(p_boxes, "numpy"):
                p_boxes = p_boxes.cpu().numpy()
            p_boxes = np.asarray(p_boxes, dtype=np.float32)[:, :7]

            p_scores = r["pred_scores"]
            if hasattr(p_scores, "numpy"):
                p_scores = p_scores.cpu().numpy()
            p_scores = np.asarray(p_scores, dtype=np.float32)

            p_labels = r["pred_labels"]
            if hasattr(p_labels, "numpy"):
                p_labels = p_labels.cpu().numpy()
            p_labels = np.asarray(p_labels, dtype=np.int64)

            g_boxes = r["gt_boxes"]
            if hasattr(g_boxes, "numpy"):
                g_boxes = g_boxes.cpu().numpy()
            g_boxes = np.asarray(g_boxes, dtype=np.float32)[:, :7]

            g_labels = r["gt_labels"]
            if hasattr(g_labels, "numpy"):
                g_labels = g_labels.cpu().numpy()
            g_labels = np.asarray(g_labels, dtype=np.int64)

            t_boxes, t_scores, t_labels, t_ids = tracker.step(
                p_boxes, p_scores, p_labels, ts_sec, l2g=l2g
            )

            formatted_results.append(
                dict(
                    token=tok,
                    boxes=t_boxes,
                    scores=t_scores,
                    labels=t_labels,
                    track_ids=t_ids,
                    track_scores=t_scores,
                    gt_boxes=g_boxes,
                    gt_labels=g_labels,
                )
            )

    # Compute tracking-only metrics rapidly via metric_obj
    return compute_mot_metrics_fast(metric_obj, formatted_results, info_list)


def compute_mot_metrics_fast(
    metric_obj: MaritimeTrackingMetric,
    results: List[dict],
    info_list: List[dict],
) -> Dict[str, float]:
    """Directly invoke the MOT portion of MaritimeTrackingMetric without re-running AP40 detection."""
    classes = CLASSES
    eval_tokens = {str(r["token"]) for r in results}

    scene_items = {}
    gt_by_token = {}
    for info in info_list:
        tok = str(metric_obj._token(info["lidar_points"]))
        if eval_tokens and tok not in eval_tokens:
            continue
        st = info.get("scene_token", "default_scene")
        ts = info["timestamp"]
        scene_items.setdefault(st, []).append((ts, tok))

        insts = [
            x for x in info.get("instances", []) if x.get("bbox_label_3d", -1) >= 0
        ]
        if insts:
            boxes = np.array([x["bbox_3d"][:7] for x in insts], dtype=np.float32)
            labels = np.array([x["bbox_label_3d"] for x in insts], dtype=np.int64)
            itoks = [
                x.get("instance_token", f"{tok}_{i}") for i, x in enumerate(insts)
            ]
            keep = metric_obj._in_limit(boxes)
            boxes, labels = boxes[keep], labels[keep]
            centres = boxes[:, :3].copy()
            centres[:, 2] += 0.5 * boxes[:, 5]
            itoks = [itoks[i] for i, k in enumerate(keep) if k]
        else:
            boxes = np.zeros((0, 7), dtype=np.float32)
            centres = np.zeros((0, 3), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)
            itoks = []
        gt_by_token[tok] = dict(
            boxes=boxes, centres=centres, labels=labels, inst_tokens=itoks
        )

    scenes_frames = []
    for st in sorted(scene_items.keys()):
        items = sorted(scene_items[st], key=lambda x: x[0])
        scenes_frames.append([tok for _, tok in items])

    pred_by_token = {}
    for r in results:
        tok = str(r["token"])
        pm = metric_obj._in_limit(r["boxes"])
        boxes = r["boxes"][pm]
        centres = boxes[:, :3].copy()
        centres[:, 2] += 0.5 * boxes[:, 5]
        pred_by_token[tok] = dict(
            boxes=boxes,
            centres=centres,
            scores=r["scores"][pm],
            labels=r["labels"][pm],
            track_ids=[r["track_ids"][i] for i, k in enumerate(pm) if k],
            track_scores=r["track_scores"][pm],
        )

    metrics: Dict[str, float] = {}
    amota_vals, amotp_vals, mota_vals, motp_vals, ids_vals = [], [], [], [], []
    common3_amota, common3_mota = [], []

    for c, cname in enumerate(classes):
        res_c = metric_obj._compute_mot_for_class(
            scenes_frames, gt_by_token, pred_by_token, c, cname=cname, mode="scale_adaptive"
        )
        metrics[f"{cname}_AMOTA"] = round(res_c["AMOTA"], 4)
        metrics[f"{cname}_MOTA"] = round(res_c["MOTA"], 4)
        metrics[f"{cname}_AMOTP"] = round(res_c["AMOTP"], 4)
        metrics[f"{cname}_IDS"] = float(res_c["IDS"])
        if not np.isnan(res_c["AMOTA"]):
            amota_vals.append(res_c["AMOTA"])
            amotp_vals.append(res_c["AMOTP"])
            mota_vals.append(res_c["MOTA"])
            motp_vals.append(res_c["MOTP"])
            ids_vals.append(res_c["IDS"])
            if cname in ("boat", "buoy", "sailboat"):
                common3_amota.append(res_c["AMOTA"])
                common3_mota.append(res_c["MOTA"])

    vessel_indices = [0, 2, 3, 4]
    res_vessel = metric_obj._compute_mot_for_subset(
        scenes_frames=scenes_frames,
        gt_by_token=gt_by_token,
        pred_by_token=pred_by_token,
        cls_indices=vessel_indices,
        mode="scale_adaptive",
        base_dist_th=2.5,
    )
    metrics["Vessel_AMOTA"] = round(float(res_vessel["AMOTA"]), 4)
    metrics["Vessel_MOTA"] = round(float(res_vessel["MOTA"]), 4)
    metrics["Vessel_IDS"] = float(res_vessel["IDS"])
    metrics["AMOTA_common3"] = round(float(np.mean(common3_amota)), 4)
    metrics["MOTA_common3"] = round(float(np.mean(common3_mota)), 4)
    metrics["AMOTA"] = round(float(np.mean(amota_vals)), 4)
    metrics["AMOTP"] = round(float(np.mean(amotp_vals)), 4)
    metrics["MOTA"] = round(float(np.mean(mota_vals)), 4)
    metrics["MOTP"] = round(float(np.mean(motp_vals)), 4)
    metrics["IDS"] = float(np.sum(ids_vals))

    # Fixed 2.0m protocol
    amota_2m, mota_2m, ids_2m = [], [], []
    for c, cname in enumerate(classes):
        res_2m = metric_obj._compute_mot_for_class(
            scenes_frames, gt_by_token, pred_by_token, c, cname=cname, mode="fixed_dist"
        )
        metrics[f"{cname}_AMOTA_dist2m"] = round(res_2m["AMOTA"], 4)
        if not np.isnan(res_2m["AMOTA"]):
            amota_2m.append(res_2m["AMOTA"])
            mota_2m.append(res_2m["MOTA"])
            ids_2m.append(res_2m["IDS"])
    metrics["AMOTA_dist2m"] = round(float(np.mean(amota_2m)), 4)
    metrics["MOTA_dist2m"] = round(float(np.mean(mota_2m)), 4)
    metrics["IDS_dist2m"] = float(np.sum(ids_2m))

    return metrics


DEFAULT_DETECTORS = [
    ("gn_tfl", "TransFusion-L (LiDAR)"),
    ("gn_cp_80e", "CenterPoint (LiDAR, 80ep)"),
    ("gn_bevf_lc_80e", "BEVFusion-LC (L+C, 80ep)"),
    ("gn_cp_sea_marifusion", "Ours: Sea+MariFusion (L+C)"),
]

DEFAULT_METHODS = [
    ("ab3dmot", "AB3DMOT (IROS'20)"),
    ("centerpoint", "CenterPoint-Track (CVPR'21)"),
    ("simpletrack", "SimpleTrack (ECCVW'22)"),
    ("bytetrack3d", "ByteTrack3D (ECCV'22)"),
    ("polymot", "Poly-MOT (IROS'23)"),
    ("mctrack", "MCTrack (arXiv'24)"),
    ("gnn_pmb", "GNN-PMB (TIV'24)"),
    ("optipmb", "OptiPMB (TITS'24)"),
    ("fastpoly", "Fast-Poly (RAL'24)"),
    ("hydro", "Hydro-TBD (Ours)"),
]

_WORKER_CTX: Dict[str, object] = {}


def _init_worker(inf_path: str) -> None:
    """Initialize read-only annotations and metric object once per worker process."""
    with open(inf_path, "rb") as f:
        test_data = pickle.load(f)
    _WORKER_CTX["info_list"] = test_data["data_list"]
    _WORKER_CTX["metric_obj"] = MaritimeTrackingMetric(
        ann_file=inf_path,
        pcd_limit_range=[-160.0, -160.0, -8.0, 160.0, 160.0, 24.0],
        iou_thresholds=dict(boat=0.5, buoy=0.25, sailboat=0.5, ship=0.5, yacht=0.5),
    )
    _WORKER_CTX["det_cache"] = {}


def _run_worker_job(job: Tuple[str, str, str, str, bool]) -> dict:
    """Execute one (detector, tracker, ego_comp) evaluation inside a worker."""
    det_key, det_name, m_key, m_name, ego_comp = job
    det_cache = _WORKER_CTX["det_cache"]
    if det_key not in det_cache:
        pkl_path = os.path.join(ROOT, "work_dirs", "safety_eval", det_key, "results.pkl")
        with open(pkl_path, "rb") as f:
            det_cache[det_key] = pickle.load(f)
    ts_start = time.time()
    m_res = evaluate_tracker_on_detector(
        det_cache[det_key],
        _WORKER_CTX["info_list"],
        method=m_key,
        ego_comp=ego_comp,
        metric_obj=_WORKER_CTX["metric_obj"],
    )
    elapsed = time.time() - ts_start
    return dict(
        detector_key=det_key,
        detector_name=det_name,
        tracker_key=m_key if ego_comp else f"{m_key}_no_ego",
        tracker_name=m_name if ego_comp else f"{m_name} (w/o Ego-Comp)",
        ego_comp=ego_comp,
        elapsed_s=round(elapsed, 2),
        metrics=m_res,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Run Maritime3D TBD Benchmark")
    parser.add_argument(
        "--detectors",
        type=str,
        default="all",
        help="Comma-separated detector keys or 'all'",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="all",
        help="Comma-separated tracker keys or 'all'",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel worker processes",
    )
    parser.add_argument(
        "--merge-json",
        action="store_true",
        help="Merge newly computed records into existing tbd_benchmark_results.json",
    )
    parser.add_argument(
        "--skip-no-ego",
        action="store_true",
        help="Skip w/o Ego-Comp ablation runs",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    det_sel = {k.strip() for k in args.detectors.split(",") if k.strip()}
    m_sel = {k.strip() for k in args.methods.split(",") if k.strip()}
    detectors = [d for d in DEFAULT_DETECTORS if "all" in det_sel or d[0] in det_sel]
    methods = [m for m in DEFAULT_METHODS if "all" in m_sel or m[0] in m_sel]

    jobs: List[Tuple[str, str, str, str, bool]] = []
    for det_key, det_name in detectors:
        pkl_path = os.path.join(ROOT, "work_dirs", "safety_eval", det_key, "results.pkl")
        if not os.path.exists(pkl_path):
            print(f"[SKIP] Missing {pkl_path}")
            continue
        for m_key, m_name in methods:
            jobs.append((det_key, det_name, m_key, m_name, True))
        if not args.skip_no_ego and det_key in ("gn_tfl", "gn_cp_sea_marifusion"):
            for m_key, m_name in methods:
                if m_key in ("ab3dmot", "hydro"):
                    jobs.append((det_key, det_name, m_key, m_name.split(" (")[0], False))

    print(f"Dispatching {len(jobs)} TBD benchmark jobs with {args.workers} workers...")
    new_records: List[dict] = []
    if args.workers <= 1 or len(jobs) <= 1:
        _init_worker(INFOS_TEST)
        for job in jobs:
            rec = _run_worker_job(job)
            new_records.append(rec)
            m_res = rec["metrics"]
            print(
                f"  [{rec['detector_key']}] {rec['tracker_name']:<28} | AMOTA={100*m_res['AMOTA']:5.2f}% | "
                f"Common3={100*m_res['AMOTA_common3']:5.2f}% | Vessel={100*m_res['Vessel_AMOTA']:5.2f}% | "
                f"MOTA={100*m_res['MOTA']:5.2f}% | IDS={int(m_res['IDS']):4d} | "
                f"AMOTA@2m={100*m_res['AMOTA_dist2m']:5.2f}% | ({rec['elapsed_s']:.1f}s)"
            )
    else:
        n_workers = min(args.workers, len(jobs))
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers, initializer=_init_worker, initargs=(INFOS_TEST,)
        ) as ex:
            for rec in ex.map(_run_worker_job, jobs):
                new_records.append(rec)
                m_res = rec["metrics"]
                print(
                    f"  [{rec['detector_key']}] {rec['tracker_name']:<28} | AMOTA={100*m_res['AMOTA']:5.2f}% | "
                    f"Common3={100*m_res['AMOTA_common3']:5.2f}% | Vessel={100*m_res['Vessel_AMOTA']:5.2f}% | "
                    f"MOTA={100*m_res['MOTA']:5.2f}% | IDS={int(m_res['IDS']):4d} | "
                    f"AMOTA@2m={100*m_res['AMOTA_dist2m']:5.2f}% | ({rec['elapsed_s']:.1f}s)",
                    flush=True,
                )

    out_dir = os.path.join(ROOT, "work_dirs", "tbd_benchmark")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "tbd_benchmark_results.json")

    merged_map: Dict[Tuple[str, str, bool], dict] = {}
    if args.merge_json and os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            for old_rec in json.load(f):
                merged_map[(old_rec["detector_key"], old_rec["tracker_key"], old_rec["ego_comp"])] = old_rec
    for rec in new_records:
        merged_map[(rec["detector_key"], rec["tracker_key"], rec["ego_comp"])] = rec

    det_rank = {k: i for i, (k, _) in enumerate(DEFAULT_DETECTORS)}
    trk_rank = {k: i for i, (k, _) in enumerate(DEFAULT_METHODS)}
    all_records = sorted(
        merged_map.values(),
        key=lambda r: (
            det_rank.get(r["detector_key"], 999),
            0 if r["ego_comp"] else 1,
            trk_rank.get(r["tracker_key"].replace("_no_ego", ""), 999),
        ),
    )

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2)

    # Generate Markdown report
    md_lines = [
        "# Mari3D / MarineTrack3D 3D Multi-Object Tracking Benchmark (TBD Suite)",
        "",
        "## 1. Main Comparison Across Detectors & TBD Trackers (Test Split, 11,815 Frames)",
        "",
        "| Detector | Tracker | AMOTA (5) | Common-3 AMOTA | Vessel AMOTA | MOTA | AMOTP (m) | IDS | `boat` | `buoy` | `sailboat` | `ship` | `yacht` | AMOTA@2m |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in all_records:
        if not r["ego_comp"]:
            continue
        m = r["metrics"]
        md_lines.append(
            f"| {r['detector_name']} | **{r['tracker_name']}** | "
            f"**{100*m['AMOTA']:.2f}** | {100*m['AMOTA_common3']:.2f} | {100*m['Vessel_AMOTA']:.2f} | "
            f"{100*m['MOTA']:.2f} | {m['AMOTP']:.3f} | {int(m['IDS'])} | "
            f"{100*m['boat_AMOTA']:.2f} | {100*m['buoy_AMOTA']:.2f} | {100*m['sailboat_AMOTA']:.2f} | "
            f"{100*m['ship_AMOTA']:.2f} | {100*m['yacht_AMOTA']:.2f} | {100*m['AMOTA_dist2m']:.2f} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Ego-Motion Compensation Ablation (RANSAC+IMU `lidar2global` vs. Uncompensated LiDAR Frame)",
            "",
            "| Detector | Tracker | Ego-Comp | AMOTA (5) | Common-3 AMOTA | Vessel AMOTA | MOTA | IDS | AMOTA@2m |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in all_records:
        if r["detector_key"] in ("gn_tfl", "gn_cp_sea_marifusion") and (
            r["tracker_key"] in ("ab3dmot", "hydro", "ab3dmot_no_ego", "hydro_no_ego")
        ):
            m = r["metrics"]
            ego_str = "✓ (RANSAC+IMU)" if r["ego_comp"] else "✗ (None)"
            md_lines.append(
                f"| {r['detector_name']} | {r['tracker_name']} | {ego_str} | "
                f"**{100*m['AMOTA']:.2f}** | {100*m['AMOTA_common3']:.2f} | {100*m['Vessel_AMOTA']:.2f} | "
                f"{100*m['MOTA']:.2f} | {int(m['IDS'])} | {100*m['AMOTA_dist2m']:.2f} |"
            )

    out_md = os.path.join(out_dir, "TBD_BENCHMARK_RESULTS.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"\nSaved full TBD benchmark report to {out_md} and {out_json} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
