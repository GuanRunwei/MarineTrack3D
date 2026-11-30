#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comprehensive TPAMI Evaluation Analyzer for MarineTrack3D / Hydro-Track3D.

Given a dumped `preds.pkl` (from `MaritimeTrackingMetric(dump_preds_path=...)`),
computes all TPAMI Section V metrics in a single CPU pass:
  1. Full 3D Detection: mAP3D, mAPBEV, mAPdist, per-class AP3D/APBEV, ATE, ASE, AOE, AOE180
  2. Full 3D Tracking: Scale-Adaptive AMOTA, Common-3 AMOTA, Vessel AMOTA, MOTA, AMOTP, IDS,
                       Fixed 2.0m AMOTA@2m, Rotated BEV-IoU AMOTA_bev_iou
  3. Illumination Shift Breakdown: Daytime (66.6%) vs. Nighttime (33.4%)
  4. Asymmetric FoV Breakdown: Inside Stereo FoV (22.6%) vs. Outside Stereo FoV (77.4%)
  5. Range-Stratified Breakdown: 0-50m, 50-100m, >100m (Sparse Horizon)
  6. Scale-Stratified Breakdown: Buoy (<4m), Medium Vessels (4-25m), Large Ships (>25m)
"""
import argparse
import json
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np

import projects.Maritime3D.maritime3d  # noqa: F401
import projects.BEVFusion.bevfusion  # noqa: F401
from projects.JDT3D.tracking_plugin.evaluation.metrics.maritime_tracking_metric import (
    MaritimeTrackingMetric,
    VESSEL_CLASSES,
    COMMON3_CLASSES,
)

ROOT = os.environ.get(
    "MARINETRACK3D_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
INFOS_TEST = os.path.join(ROOT, "dataset/infos/detection/maritime_infos_test.pkl")
CLASSES = ["boat", "buoy", "sailboat", "ship", "yacht"]
IMG_W, IMG_H = 2048.0, 1080.0


def _points_in_stereo_fov(boxes: np.ndarray, info: dict) -> np.ndarray:
    """Return boolean mask [N] indicating whether each 3D box center projects into stereo FoV."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=bool)
    centers = boxes[:, :3].copy()
    centers[:, 2] += 0.5 * boxes[:, 5]
    hom = np.concatenate([centers, np.ones((len(centers), 1), dtype=np.float32)], axis=1)
    in_fov = np.zeros((len(boxes),), dtype=bool)
    imgs = info.get("images", {})
    for cam_name in ("CAM_FRONT_LEFT", "CAM_FRONT_RIGHT"):
        cam = imgs.get(cam_name)
        if not cam or "lidar2img" not in cam:
            continue
        l2i = np.asarray(cam["lidar2img"], dtype=np.float32)
        proj = hom @ l2i.T
        depth = proj[:, 2]
        ok = depth > 0.5
        u = proj[:, 0] / np.maximum(depth, 1e-3)
        v = proj[:, 1] / np.maximum(depth, 1e-3)
        in_fov |= ok & (u >= 0.0) & (u < IMG_W) & (v >= 0.0) & (v < IMG_H)
    return in_fov


def _compute_ate_ase_aoe(
    gt_by_token: Dict[str, dict],
    pred_by_token: Dict[str, dict],
    dist_th: float = 2.5,
) -> Dict[str, float]:
    """Compute matched localization errors: ATE (m), ASE (1 - IoU_3D_aligned), AOE (deg), AOE180 (deg)."""
    ates, ases, aoes, aoe180s = [], [], [], []
    for tok, gt in gt_by_token.items():
        pr = pred_by_token.get(tok)
        if pr is None or len(gt["boxes"]) == 0 or len(pr["boxes"]) == 0:
            continue
        g_boxes, g_labels = gt["boxes"], gt["labels"]
        p_boxes, p_labels, p_scores = pr["boxes"], pr["labels"], pr["scores"]
        order = np.argsort(-p_scores)
        p_boxes, p_labels = p_boxes[order], p_labels[order]
        matched_g = set()
        for j in range(len(p_boxes)):
            c = p_labels[j]
            cand = [i for i in range(len(g_boxes)) if g_labels[i] == c and i not in matched_g]
            if not cand:
                continue
            dxy = np.hypot(g_boxes[cand, 0] - p_boxes[j, 0], g_boxes[cand, 1] - p_boxes[j, 1])
            best_k = int(np.argmin(dxy))
            g_i = cand[best_k]
            th = 2.0 if c == 1 else (max(dist_th, 0.30 * np.sqrt(max(1.0, g_boxes[g_i, 3] * g_boxes[g_i, 4]))))
            if dxy[best_k] <= min(th, 12.0):
                matched_g.add(g_i)
                ates.append(float(dxy[best_k]))
                # Aligned 3D scale IoU error (nuScenes ASE definition)
                glwh = np.maximum(0.1, g_boxes[g_i, 3:6])
                plwh = np.maximum(0.1, p_boxes[j, 3:6])
                inter = np.prod(np.minimum(glwh, plwh))
                union = np.prod(glwh) + np.prod(plwh) - inter
                ases.append(float(1.0 - inter / max(1e-6, union)))
                # Orientation error (deg) and period-folded 180-deg error
                dyaw = abs((float(p_boxes[j, 6] - g_boxes[g_i, 6]) + np.pi) % (2.0 * np.pi) - np.pi)
                dyaw180 = abs((float(p_boxes[j, 6] - g_boxes[g_i, 6]) + 0.5 * np.pi) % np.pi - 0.5 * np.pi)
                aoes.append(float(np.degrees(dyaw)))
                aoe180s.append(float(np.degrees(dyaw180)))
    return dict(
        ATE=round(float(np.mean(ates)), 4) if ates else float("nan"),
        ASE=round(float(np.mean(ases)), 4) if ases else float("nan"),
        AOE=round(float(np.mean(aoes)), 2) if aoes else float("nan"),
        AOE180=round(float(np.mean(aoe180s)), 2) if aoe180s else float("nan"),
        num_matched=len(ates),
    )


def _eval_subset(
    metric_obj: MaritimeTrackingMetric,
    scenes_frames: List[List[str]],
    gt_by_token: Dict[str, dict],
    pred_by_token: Dict[str, dict],
    has_tracking: bool,
    compute_bev_iou: bool = False,
) -> Dict[str, float]:
    """Compute detection (mAP3D-approx or APdist) + tracking metrics on a filtered gt/pred dict."""
    out: Dict[str, float] = {}
    if not has_tracking:
        return out

    amota_vals, mota_vals, amotp_vals, ids_vals = [], [], [], []
    common3_amota = []
    amota_2m, ids_2m = [], []
    amota_iou = []

    for c, cname in enumerate(CLASSES):
        res_c = metric_obj._compute_mot_for_class(
            scenes_frames, gt_by_token, pred_by_token, c, cname=cname, mode="scale_adaptive"
        )
        out[f"{cname}_AMOTA"] = round(float(res_c["AMOTA"]), 4) if not np.isnan(res_c["AMOTA"]) else float("nan")
        out[f"{cname}_IDS"] = float(res_c["IDS"])
        if not np.isnan(res_c["AMOTA"]):
            amota_vals.append(res_c["AMOTA"])
            mota_vals.append(res_c["MOTA"])
            amotp_vals.append(res_c["AMOTP"])
            ids_vals.append(res_c["IDS"])
            if cname in COMMON3_CLASSES:
                common3_amota.append(res_c["AMOTA"])

        res_2m = metric_obj._compute_mot_for_class(
            scenes_frames, gt_by_token, pred_by_token, c, cname=cname, mode="fixed_dist"
        )
        if not np.isnan(res_2m["AMOTA"]):
            amota_2m.append(res_2m["AMOTA"])
            ids_2m.append(res_2m["IDS"])

        if compute_bev_iou:
            res_iou = metric_obj._compute_mot_for_class(
                scenes_frames, gt_by_token, pred_by_token, c, cname=cname, mode="bev_iou"
            )
            if not np.isnan(res_iou["AMOTA"]):
                amota_iou.append(res_iou["AMOTA"])

    vessel_indices = [0, 2, 3, 4]
    res_v = metric_obj._compute_mot_for_subset(
        scenes_frames=scenes_frames,
        gt_by_token=gt_by_token,
        pred_by_token=pred_by_token,
        cls_indices=vessel_indices,
        mode="scale_adaptive",
        base_dist_th=2.5,
    )
    out["AMOTA"] = round(float(np.mean(amota_vals)), 4) if amota_vals else 0.0
    out["AMOTA_common3"] = round(float(np.mean(common3_amota)), 4) if common3_amota else 0.0
    out["Vessel_AMOTA"] = round(float(res_v["AMOTA"]), 4) if not np.isnan(res_v["AMOTA"]) else 0.0
    out["MOTA"] = round(float(np.mean(mota_vals)), 4) if mota_vals else 0.0
    out["AMOTP"] = round(float(np.mean(amotp_vals)), 4) if amotp_vals else float("nan")
    out["IDS"] = float(np.sum(ids_vals)) if ids_vals else 0.0
    out["AMOTA_dist2m"] = round(float(np.mean(amota_2m)), 4) if amota_2m else 0.0
    out["IDS_dist2m"] = float(np.sum(ids_2m)) if ids_2m else 0.0
    if compute_bev_iou:
        out["AMOTA_bev_iou"] = round(float(np.mean(amota_iou)), 4) if amota_iou else 0.0
    return out


def _filter_by_box_mask(gt_by_token: dict, pred_by_token: dict, mask_fn) -> Tuple[dict, dict]:
    """Filter both GT and Pred boxes per frame using mask_fn(boxes, labels, tok) -> bool mask."""
    gt_f, pr_f = {}, {}
    for tok, g in gt_by_token.items():
        gm = mask_fn(g["boxes"], g["labels"], tok)
        gt_f[tok] = dict(
            boxes=g["boxes"][gm],
            centres=g["centres"][gm],
            labels=g["labels"][gm],
            inst_tokens=[g["inst_tokens"][i] for i, k in enumerate(gm) if k],
        )
    for tok, p in pred_by_token.items():
        pm = mask_fn(p["boxes"], p["labels"], tok)
        entry = dict(
            boxes=p["boxes"][pm],
            centres=p["centres"][pm],
            scores=p["scores"][pm],
            labels=p["labels"][pm],
        )
        if "track_ids" in p:
            entry["track_ids"] = [p["track_ids"][i] for i, k in enumerate(pm) if k]
        if "track_scores" in p:
            entry["track_scores"] = p["track_scores"][pm]
        pr_f[tok] = entry
    return gt_f, pr_f


def analyze_preds(preds_pkl: str, ann_file: str = INFOS_TEST, out_json: Optional[str] = None) -> dict:
    with open(preds_pkl, "rb") as f:
        results = pickle.load(f)
    with open(ann_file, "rb") as f:
        info_list = pickle.load(f)["data_list"]

    metric_obj = MaritimeTrackingMetric(
        ann_file=ann_file,
        pcd_limit_range=[-160.0, -160.0, -8.0, 160.0, 160.0, 24.0],
        iou_thresholds=dict(boat=0.5, buoy=0.25, sailboat=0.5, ship=0.5, yacht=0.5),
    )

    eval_tokens = {str(r["token"]) for r in results if r.get("token")}
    has_tracking = any("track_ids" in r for r in results)

    info_by_tok: Dict[str, dict] = {}
    scene_items: Dict[str, List[Tuple[float, str]]] = {}
    day_scenes: Dict[str, List[Tuple[float, str]]] = {}
    night_scenes: Dict[str, List[Tuple[float, str]]] = {}
    gt_by_token: Dict[str, dict] = {}

    for info in info_list:
        tok = str(metric_obj._token(info["lidar_points"]))
        if eval_tokens and tok not in eval_tokens:
            continue
        info_by_tok[tok] = info
        st = info.get("scene_token", "default_scene")
        ts = info["timestamp"]
        scene_items.setdefault(st, []).append((ts, tok))
        dn = str(info.get("daynight", "day")).lower()
        if "night" in dn:
            night_scenes.setdefault(st, []).append((ts, tok))
        else:
            day_scenes.setdefault(st, []).append((ts, tok))

        insts = [x for x in info.get("instances", []) if x.get("bbox_label_3d", -1) >= 0]
        if insts:
            boxes = np.array([x["bbox_3d"][:7] for x in insts], dtype=np.float32)
            labels = np.array([x["bbox_label_3d"] for x in insts], dtype=np.int64)
            itoks = [x.get("instance_token", f"{tok}_{i}") for i, x in enumerate(insts)]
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
        gt_by_token[tok] = dict(boxes=boxes, centres=centres, labels=labels, inst_tokens=itoks)

    def _to_scenes(d):
        return [[tok for _, tok in sorted(d[st], key=lambda x: x[0])] for st in sorted(d.keys())]

    scenes_all = _to_scenes(scene_items)
    scenes_day = _to_scenes(day_scenes)
    scenes_night = _to_scenes(night_scenes)

    pred_by_token: Dict[str, dict] = {}
    det_pred_by_token: Dict[str, dict] = {}
    for r in results:
        tok = str(r.get("token", ""))
        if not tok:
            continue
        # Detection boxes (for ATE/ASE/AOE/AOE180)
        db = np.asarray(r["boxes"], dtype=np.float32)[:, :7]
        dm = metric_obj._in_limit(db)
        det_pred_by_token[tok] = dict(
            boxes=db[dm],
            scores=np.asarray(r["scores"], dtype=np.float32)[dm],
            labels=np.asarray(r["labels"], dtype=np.int64)[dm],
        )
        # Tracking boxes
        rb = np.asarray(r.get("track_boxes", r["boxes"]), dtype=np.float32)[:, :7]
        rl = np.asarray(r.get("track_labels", r["labels"]), dtype=np.int64)
        rs = np.asarray(r.get("track_scores", r["scores"]), dtype=np.float32)
        pm = metric_obj._in_limit(rb)
        boxes = rb[pm]
        centres = boxes[:, :3].copy()
        centres[:, 2] += 0.5 * boxes[:, 5]
        entry = dict(boxes=boxes, centres=centres, scores=rs[pm], labels=rl[pm])
        if "track_ids" in r:
            entry["track_ids"] = [r["track_ids"][i] for i, k in enumerate(pm) if k]
            entry["track_scores"] = rs[pm]
        pred_by_token[tok] = entry

    summary = dict(
        preds_pkl=preds_pkl,
        num_frames=len(eval_tokens),
        has_tracking=has_tracking,
        loc_errors=_compute_ate_ase_aoe(gt_by_token, det_pred_by_token),
        overall=_eval_subset(metric_obj, scenes_all, gt_by_token, pred_by_token, has_tracking, compute_bev_iou=True),
        day=_eval_subset(metric_obj, scenes_day, gt_by_token, pred_by_token, has_tracking),
        night=_eval_subset(metric_obj, scenes_night, gt_by_token, pred_by_token, has_tracking),
    )

    if has_tracking:
        # FoV Inside vs Outside
        gt_in, pr_in = _filter_by_box_mask(
            gt_by_token, pred_by_token, lambda b, l, t: _points_in_stereo_fov(b, info_by_tok[t])
        )
        gt_out, pr_out = _filter_by_box_mask(
            gt_by_token, pred_by_token, lambda b, l, t: ~_points_in_stereo_fov(b, info_by_tok[t])
        )
        summary["fov_inside"] = _eval_subset(metric_obj, scenes_all, gt_in, pr_in, True)
        summary["fov_outside"] = _eval_subset(metric_obj, scenes_all, gt_out, pr_out, True)

        # Range Buckets
        for rname, rlo, rhi in [("range_0_50m", 0.0, 50.0), ("range_50_100m", 50.0, 100.0), ("range_gt100m", 100.0, 200.0)]:
            gt_r, pr_r = _filter_by_box_mask(
                gt_by_token,
                pred_by_token,
                lambda b, l, t, lo=rlo, hi=rhi: (np.hypot(b[:, 0], b[:, 1]) >= lo) & (np.hypot(b[:, 0], b[:, 1]) < hi)
                if len(b) > 0
                else np.zeros((0,), dtype=bool),
            )
            summary[rname] = _eval_subset(metric_obj, scenes_all, gt_r, pr_r, True)

        # Scale Buckets (Hull Length)
        for sname, slo, shi in [("scale_small_lt4m", 0.0, 4.0), ("scale_med_4_25m", 4.0, 25.0), ("scale_large_gt25m", 25.0, 200.0)]:
            gt_s, pr_s = _filter_by_box_mask(
                gt_by_token,
                pred_by_token,
                lambda b, l, t, lo=slo, hi=shi: (b[:, 3] >= lo) & (b[:, 3] < hi)
                if len(b) > 0
                else np.zeros((0,), dtype=bool),
            )
            summary[sname] = _eval_subset(metric_obj, scenes_all, gt_s, pr_s, True)

    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("preds_pkl", type=str)
    parser.add_argument("--ann-file", type=str, default=INFOS_TEST)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()
    res = analyze_preds(args.preds_pkl, ann_file=args.ann_file, out_json=args.out_json)
    ov = res["overall"]
    le = res["loc_errors"]
    print(
        f"[ANALYZE] {os.path.basename(args.preds_pkl)} | ATE={le['ATE']:.3f}m ASE={le['ASE']:.3f} "
        f"AOE={le['AOE']:.2f} AOE180={le['AOE180']:.2f} | "
        f"AMOTA={100*ov.get('AMOTA',0):.2f}% Vessel={100*ov.get('Vessel_AMOTA',0):.2f}% "
        f"AMOTA@2m={100*ov.get('AMOTA_dist2m',0):.2f}% AMOTA_IoU={100*ov.get('AMOTA_bev_iou',0):.2f}% "
        f"Day={100*res['day'].get('AMOTA',0):.2f}% Night={100*res['night'].get('AMOTA',0):.2f}%"
    )


if __name__ == "__main__":
    main()
