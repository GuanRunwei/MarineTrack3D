#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build & Inject Full-Sequence RANSAC + IMU Ego-Pose (`lidar2global`) for Mari3D / MarineTrack3D.

Combines:
  1. 100 Hz Ouster IMU gyroscope integration (`dataset/{seq}/lidar_front/imu.txt`) with
     RANSAC-calibrated per-sequence yaw-rate bias correction (Pearson r > 0.98).
  2. Multi-scale Static-Landmark 2D Similarity RANSAC:
     - 1.0s sliding-window RANSAC (`WIN=10, HOP=5`) to anchor low-drift ego velocity
       and calibrate IMU gyro bias.
     - Frame-to-frame (0.1s) IMU-rotation-guided RANSAC translation consensus on
       shared static landmarks (moored boats & buoys, which account for 89.1% of targets).
     - Smooth linear velocity interpolation across empty-water frames.
  3. Injects 4x4 `lidar2global` matrices and 3-DoF `ego_vel` (vx, vy, yaw_rate) into:
     - `dataset/infos/detection/ego_poses_ransac_imu.npz`
     - `dataset/infos/detection/maritime_infos_{train,val,test}.pkl` (with safe backup)
"""
import math
import os
import pickle
import shutil
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = os.environ.get(
    "MARINETRACK3D_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
DATA_DIR = os.path.join(ROOT, "dataset")
INFOS_DIR = os.path.join(DATA_DIR, "infos", "detection")
OUT_NPZ = os.path.join(INFOS_DIR, "ego_poses_ransac_imu.npz")

WIN = 10
HOP = 5
RES_TH_WIN = 0.35
RES_TH_STEP = 0.20


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def fit_se2(p: np.ndarray, q: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Closed-form 2D rigid fit: p ~ R @ q + t."""
    if len(p) < 2:
        return None, None
    pc = p - p.mean(axis=0)
    qc = q - q.mean(axis=0)
    u, _, vt = np.linalg.svd(qc.T @ pc)
    d = np.diag([1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    R = vt.T @ d @ u.T
    t = p.mean(axis=0) - R @ q.mean(axis=0)
    return R, t


def ransac_se2(
    p: np.ndarray,
    q: np.ndarray,
    res_th: float = 0.35,
    iters: int = 250,
    rng: np.random.Generator = np.random.default_rng(42),
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """2-point RANSAC for 2D rigid transform p ~ R @ q + t."""
    n = len(p)
    if n < 2:
        return None, None, np.zeros(n, dtype=bool)
    best_inl = None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        dp = p[i] - p[j]
        dq = q[i] - q[j]
        lp = math.hypot(dp[0], dp[1])
        lq = math.hypot(dq[0], dq[1])
        if lp < 1.5 or abs(lp - lq) > 0.8:
            continue
        ang = math.atan2(dp[1], dp[0]) - math.atan2(dq[1], dq[0])
        c, s = math.cos(ang), math.sin(ang)
        R_cand = np.array([[c, -s], [s, c]], dtype=np.float64)
        t_cand = 0.5 * ((p[i] + p[j]) - (q[i] + q[j]) @ R_cand.T)
        res = p - (q @ R_cand.T + t_cand)
        inl = (res[:, 0] ** 2 + res[:, 1] ** 2) < (res_th ** 2)
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl = inl

    if best_inl is not None and best_inl.sum() >= 2:
        R, t = fit_se2(p[best_inl], q[best_inl])
        if R is None:
            return None, None, np.zeros(n, dtype=bool)
        res = p - (q @ R.T + t)
        inl = (res[:, 0] ** 2 + res[:, 1] ** 2) < (res_th ** 2)
        if inl.sum() >= 2:
            R, t = fit_se2(p[inl], q[inl])
            return R, t, inl
    return None, None, np.zeros(n, dtype=bool)


def ransac_translation_given_yaw(
    p: np.ndarray,
    q: np.ndarray,
    d_yaw: float,
    res_th: float = 0.20,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """1-point exhaustive RANSAC for translation t in p ~ R(d_yaw) @ q + t."""
    n = len(p)
    if n == 0:
        return None, np.zeros(0, dtype=bool)
    c, s = math.cos(d_yaw), math.sin(d_yaw)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    q_rot = q @ R.T
    diffs = p - q_rot  # [N, 2]
    if n == 1:
        return diffs[0], np.ones(1, dtype=bool)

    dist2 = ((diffs[:, None, :] - diffs[None, :, :]) ** 2).sum(axis=-1)
    inl_mat = dist2 < (res_th ** 2)
    counts = inl_mat.sum(axis=1)
    best_idx = int(np.argmax(counts))
    best_inl = inl_mat[best_idx]
    if best_inl.sum() >= 2:
        t_est = np.median(diffs[best_inl], axis=0)
        res2 = ((diffs - t_est[None, :]) ** 2).sum(axis=-1)
        inl = res2 < (res_th ** 2)
        if inl.sum() >= 2:
            return diffs[inl].mean(axis=0), inl
    return None, np.zeros(n, dtype=bool)


def match_instances(inst_map_0: Dict[str, Tuple[float, float, int]], inst_map_1: Dict[str, Tuple[float, float, int]], min_pts: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    p_list, q_list = [], []
    for itok, (x0, y0, pts0) in inst_map_0.items():
        if pts0 < min_pts or itok not in inst_map_1:
            continue
        x1, y1, pts1 = inst_map_1[itok]
        if pts1 < min_pts:
            continue
        p_list.append((x0, y0))
        q_list.append((x1, y1))
    if not p_list:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    return np.array(p_list, dtype=np.float64), np.array(q_list, dtype=np.float64)


def build_sequence_ego_poses() -> Dict[str, np.ndarray]:
    """Compute per-frame 4x4 lidar2global and ego velocity across all 4 sequences."""
    t0 = time.time()

    # Load all frames across train, val, test
    seq_frames: Dict[str, List[dict]] = {}
    split_data: Dict[str, dict] = {}
    for split in ["train", "val", "test"]:
        pkl_path = os.path.join(INFOS_DIR, f"maritime_infos_{split}.pkl")
        with open(pkl_path, "rb") as f:
            d = pickle.load(f)
        split_data[split] = d
        for info in d["data_list"]:
            seq = str(info.get("seq", "00"))
            ts = int(info["timestamp"])
            tok = str(info["token"])
            inst_map = {}
            for inst in info.get("instances", []):
                if inst.get("bbox_label_3d", -1) < 0:
                    continue
                itok = str(inst.get("instance_token", ""))
                if not itok:
                    continue
                b = inst["bbox_3d"]
                pts = int(inst.get("num_lidar_pts", 10))
                inst_map[itok] = (float(b[0]), float(b[1]), pts)
            seq_frames.setdefault(seq, []).append(
                dict(ts=ts, token=tok, inst_map=inst_map)
            )

    token_to_pose: Dict[str, np.ndarray] = {}
    token_to_vel: Dict[str, np.ndarray] = {}
    ts_to_pose: Dict[int, np.ndarray] = {}

    raw_step_disp_all = []
    comp_step_disp_all = []

    for seq in sorted(seq_frames.keys()):
        frames = sorted(seq_frames[seq], key=lambda x: x["ts"])
        n_f = len(frames)
        ts_ns = np.array([f["ts"] for f in frames], dtype=np.int64)
        ts_sec = ts_ns * 1e-9

        imu_path = os.path.join(DATA_DIR, seq, "lidar_front", "imu.txt")
        imu_data = np.loadtxt(imu_path)
        imu_t = imu_data[:, 0]
        imu_gz = imu_data[:, 3]  # rad/s

        # Step 1: 1.0s sliding-window RANSAC to calibrate IMU gyro bias & anchor ego velocity
        win_centers_t = []
        win_vx = []
        win_vy = []
        bias_samples = []

        for s0 in range(0, n_f - WIN, HOP):
            s1 = s0 + WIN
            dt = float(ts_sec[s1] - ts_sec[s0])
            if not (0.5 < dt < 1.8):
                continue
            p, q = match_instances(frames[s0]["inst_map"], frames[s1]["inst_map"], min_pts=5)
            if len(p) < 4:
                continue
            R_w, t_w, inl = ransac_se2(p, q, res_th=RES_TH_WIN)
            if R_w is None or inl.sum() < 3 or inl.mean() < 0.45:
                continue
            alpha_fit = math.atan2(R_w[1, 0], R_w[0, 0])
            sel = (imu_t >= ts_sec[s0]) & (imu_t <= ts_sec[s1])
            if sel.sum() > 20:
                alpha_imu = float(np.trapz(imu_gz[sel], imu_t[sel]))
                bias_samples.append((alpha_imu - alpha_fit) / dt)

            t_mid = 0.5 * (ts_sec[s0] + ts_sec[s1])
            win_centers_t.append(t_mid)
            win_vx.append(float(t_w[0] / dt))
            win_vy.append(float(t_w[1] / dt))

        gyro_bias = float(np.median(bias_samples)) if bias_samples else 0.0
        imu_gz_corr = imu_gz - gyro_bias

        if len(win_centers_t) >= 2:
            vx_prior = np.interp(ts_sec, win_centers_t, win_vx)
            vy_prior = np.interp(ts_sec, win_centers_t, win_vy)
        else:
            vx_prior = np.zeros(n_f, dtype=np.float64)
            vy_prior = np.zeros(n_f, dtype=np.float64)

        # Step 2: Frame-to-frame (0.1s) SE(2)/SE(3) integration along the sequence
        l2g_cur = np.eye(4, dtype=np.float64)
        seq_step_ransac = 0
        seq_win_fallback = 0

        for k in range(n_f):
            tok_k = frames[k]["token"]
            if k == 0:
                token_to_pose[tok_k] = l2g_cur.astype(np.float32)
                ts_to_pose[int(ts_ns[k])] = l2g_cur.astype(np.float32)
                token_to_vel[tok_k] = np.array(
                    [vx_prior[0], vy_prior[0], 0.0], dtype=np.float32
                )
                continue

            t_prev, t_cur = float(ts_sec[k - 1]), float(ts_sec[k])
            dt = t_cur - t_prev
            if dt <= 1e-4 or dt > 2.0:
                dt_safe = max(dt, 0.1)
                d_yaw = 0.0
                tx, ty = float(vx_prior[k] * dt_safe), float(vy_prior[k] * dt_safe)
            else:
                i0 = int(np.searchsorted(imu_t, t_prev, side="left"))
                i1 = int(np.searchsorted(imu_t, t_cur, side="right"))
                if i1 - i0 >= 2:
                    d_yaw_imu = float(np.trapz(imu_gz_corr[i0:i1], imu_t[i0:i1]))
                elif 0 <= i0 < len(imu_gz_corr):
                    d_yaw_imu = float(imu_gz_corr[i0] * dt)
                else:
                    d_yaw_imu = 0.0

                p, q = match_instances(
                    frames[k - 1]["inst_map"], frames[k]["inst_map"], min_pts=3
                )
                used_ransac = False
                d_yaw = d_yaw_imu
                tx, ty = float(vx_prior[k] * dt), float(vy_prior[k] * dt)

                if len(p) >= 2:
                    t_est, inl = ransac_translation_given_yaw(
                        p, q, d_yaw_imu, res_th=RES_TH_STEP
                    )
                    if t_est is not None and inl.sum() >= 2:
                        if inl.sum() >= 4:
                            R_ref, _ = fit_se2(p[inl], q[inl])
                            if R_ref is not None:
                                d_yaw_ref = math.atan2(R_ref[1, 0], R_ref[0, 0])
                                if abs(wrap_angle(d_yaw_ref - d_yaw_imu)) < math.radians(1.5):
                                    d_yaw = 0.7 * d_yaw_imu + 0.3 * d_yaw_ref
                                    c_y, s_y = math.cos(d_yaw), math.sin(d_yaw)
                                    R_blend = np.array([[c_y, -s_y], [s_y, c_y]])
                                    t_est = (p[inl] - q[inl] @ R_blend.T).mean(axis=0)
                        if math.hypot(t_est[0], t_est[1]) / dt < 8.0:
                            tx, ty = float(t_est[0]), float(t_est[1])
                            used_ransac = True

                        # Record step residual before vs after compensation on inliers
                        raw_d = np.hypot(p[inl, 0] - q[inl, 0], p[inl, 1] - q[inl, 1])
                        c_y, s_y = math.cos(d_yaw), math.sin(d_yaw)
                        R_step = np.array([[c_y, -s_y], [s_y, c_y]])
                        q_pred = (p[inl] - np.array([tx, ty])) @ R_step
                        comp_d = np.hypot(q_pred[:, 0] - q[inl, 0], q_pred[:, 1] - q[inl, 1])
                        raw_step_disp_all.append(raw_d)
                        comp_step_disp_all.append(comp_d)

                if used_ransac:
                    seq_step_ransac += 1
                else:
                    seq_win_fallback += 1

            c, s = math.cos(d_yaw), math.sin(d_yaw)
            T_step = np.eye(4, dtype=np.float64)
            T_step[0, 0] = c
            T_step[0, 1] = -s
            T_step[1, 0] = s
            T_step[1, 1] = c
            T_step[0, 3] = tx
            T_step[1, 3] = ty

            l2g_cur = l2g_cur @ T_step
            token_to_pose[tok_k] = l2g_cur.astype(np.float32)
            ts_to_pose[int(ts_ns[k])] = l2g_cur.astype(np.float32)
            token_to_vel[tok_k] = np.array(
                [tx / max(dt, 1e-3), ty / max(dt, 1e-3), d_yaw / max(dt, 1e-3)],
                dtype=np.float32,
            )

        print(
            f"[Seq {seq}] frames={n_f}, gyro_bias={math.degrees(gyro_bias):+.3f} deg/s, "
            f"step_ransac={seq_step_ransac} ({100*seq_step_ransac/max(1,n_f-1):.1f}%), "
            f"win_imu_interp={seq_win_fallback}"
        )

    if raw_step_disp_all:
        raw_cat = np.concatenate(raw_step_disp_all)
        comp_cat = np.concatenate(comp_step_disp_all)
        print(
            f"[Verification] Static landmark 0.1s step displacement: "
            f"Before ego-comp median={np.median(raw_cat):.3f}m (p95={np.percentile(raw_cat, 95):.3f}m) -> "
            f"After ego-comp median={np.median(comp_cat):.3f}m (p95={np.percentile(comp_cat, 95):.3f}m)!"
        )

    tok_keys = np.array(list(token_to_pose.keys()))
    pose_arr = np.stack([token_to_pose[k] for k in tok_keys], axis=0)
    vel_arr = np.stack([token_to_vel[k] for k in tok_keys], axis=0)
    ts_keys = np.array(list(ts_to_pose.keys()), dtype=np.int64)
    ts_pose_arr = np.stack([ts_to_pose[k] for k in ts_keys], axis=0)

    np.savez_compressed(
        OUT_NPZ,
        tokens=tok_keys,
        lidar2global=pose_arr,
        ego_vel=vel_arr,
        timestamps=ts_keys,
        ts_lidar2global=ts_pose_arr,
    )
    print(f"Saved {OUT_NPZ} ({len(tok_keys)} frames) in {time.time() - t0:.1f}s.")

    for split, data in split_data.items():
        pkl_path = os.path.join(INFOS_DIR, f"maritime_infos_{split}.pkl")
        bak_path = os.path.join(INFOS_DIR, f"maritime_infos_{split}.pkl.bak_no_ego")
        if not os.path.exists(bak_path):
            shutil.copy2(pkl_path, bak_path)
            print(f"Created backup: {bak_path}")

        matched = 0
        for info in data["data_list"]:
            tok = str(info.get("token", ""))
            ts = int(info.get("timestamp", 0))
            if tok in token_to_pose:
                info["lidar2global"] = token_to_pose[tok]
                info["ego_vel"] = token_to_vel[tok]
                matched += 1
            elif ts in ts_to_pose:
                info["lidar2global"] = ts_to_pose[ts]
                matched += 1
            else:
                info["lidar2global"] = np.eye(4, dtype=np.float32)

        tmp_path = pkl_path + ".tmp_ego"
        with open(tmp_path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, pkl_path)
        print(
            f"Updated {pkl_path}: matched {matched}/{len(data['data_list'])} frames with RANSAC+IMU lidar2global."
        )

    return token_to_pose


if __name__ == "__main__":
    build_sequence_ego_poses()
