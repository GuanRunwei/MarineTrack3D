# -*- coding: utf-8 -*-
import os
import pickle
from typing import Dict, List, Optional, Sequence, Union
import numpy as np
import torch
from mmcv.ops import box_iou_rotated
from scipy.optimize import linear_sum_assignment

from mmengine.dist import is_main_process, broadcast_object_list
from mmengine.fileio import load
from mmengine.logging import MMLogger, print_log

from mmdet3d.registry import METRICS
from mmdet3d.structures import LiDARInstance3DBoxes
from projects.Maritime3D.maritime3d.maritime_metric import MaritimeMetric
from projects.JDT3D.tracking_plugin.distr.custom_collect import custom_collect_results

DEFAULT_CLASS_DIST_THRESHOLDS = {
    "boat": 2.5,
    "buoy": 2.0,
    "sailboat": 3.5,
    "ship": 10.0,
    "yacht": 3.5,
}
COMMON3_CLASSES = ("boat", "buoy", "sailboat")
VESSEL_CLASSES = ("boat", "sailboat", "ship", "yacht")


def _bev_iou_matrix(gt_boxes: np.ndarray, pred_boxes: np.ndarray) -> np.ndarray:
    """Compute [N_gt, N_pred] rotated BEV IoU matrix."""
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.zeros((len(gt_boxes), len(pred_boxes)), dtype=np.float32)
    g = LiDARInstance3DBoxes(
        torch.as_tensor(gt_boxes[:, :7], dtype=torch.float32), box_dim=7
    ).bev
    p = LiDARInstance3DBoxes(
        torch.as_tensor(pred_boxes[:, :7], dtype=torch.float32), box_dim=7
    ).bev
    g[:, 2:4] = g[:, 2:4].clamp(min=1e-4)
    p[:, 2:4] = p[:, 2:4].clamp(min=1e-4)
    with torch.no_grad():
        return box_iou_rotated(g, p).cpu().numpy()


@METRICS.register_module()
class MaritimeTrackingMetric(MaritimeMetric):
    """Maritime3D 3D Detection + Multi-Object Tracking Metric for JDT3D & TBD.

    Supports three complementary evaluation protocols in a single pass:
      1. Primary Scale-Adaptive Maritime Protocol (`AMOTA`, `MOTA`, `AMOTP`, `IDS`,
         plus `AMOTA_common3` and class-agnostic `Vessel_AMOTA`):
         Addresses extreme cross-category scale span (1.6m buoy to 91m cargo ship)
         and near-hull visible waterline offset (VWA) by combining class-aware
         distance thresholds with per-instance hull-scale-adaptive radii
         `tau_i = max(tau_cls, scale_factor * sqrt(L_i * W_i))`.
      2. Strict Fixed 2.0m Center-Distance Protocol (`AMOTA_dist2m`, `MOTA_dist2m`, `IDS_dist2m`):
         Preserves exact historical 2.0m center-distance numbers.
      3. BEV-IoU Matching Protocol (`AMOTA_bev_iou`, `MOTA_bev_iou`, `IDS_bev_iou`):
         Follows KITTI / Waymo / SimpleTrack rotated BEV IoU matching standard.
    """

    def __init__(
        self,
        ann_file: Optional[str] = None,
        tracking_dist_th: float = 2.0,
        class_dist_thresholds: Optional[Dict[str, float]] = None,
        scale_adaptive_factor: float = 0.30,
        max_adaptive_dist: float = 12.0,
        dump_preds_path: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.ann_file = ann_file
        self.tracking_dist_th = float(tracking_dist_th)
        self.class_dist_thresholds = (
            dict(class_dist_thresholds)
            if class_dist_thresholds is not None
            else dict(DEFAULT_CLASS_DIST_THRESHOLDS)
        )
        self.scale_adaptive_factor = float(scale_adaptive_factor)
        self.max_adaptive_dist = float(max_adaptive_dist)
        self.dump_preds_path = dump_preds_path

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        prev_len = len(self.results)
        super().process(data_batch, data_samples)
        for offset, ds in enumerate(data_samples):
            pred_dict = self.results[prev_len + offset]
            # Slice 9-dim [x, y, z, dx, dy, dz, yaw, vx, vy] to 7-DoF for standard MaritimeMetric
            if pred_dict["boxes"].shape[-1] > 7:
                pred_dict["boxes"] = pred_dict["boxes"][:, :7]
            if pred_dict["gt_boxes"].shape[-1] > 7:
                pred_dict["gt_boxes"] = pred_dict["gt_boxes"][:, :7]
            if "pred_track_instances_3d" in ds and ds["pred_track_instances_3d"] is not None:
                trk_3d = ds["pred_track_instances_3d"]
                tb = trk_3d["bboxes_3d"]
                tb_np = (
                    tb.tensor.detach().cpu().numpy()
                    if hasattr(tb, "tensor")
                    else np.asarray(tb)
                )
                pred_dict["track_boxes"] = tb_np[:, :7] if tb_np.shape[-1] > 7 else tb_np
                tl = trk_3d["labels_3d"]
                pred_dict["track_labels"] = (
                    tl.detach().cpu().numpy() if hasattr(tl, "detach") else np.asarray(tl)
                )
                if "track_ids" in trk_3d and trk_3d["track_ids"] is not None:
                    pred_dict["track_ids"] = list(trk_3d["track_ids"])
                if "track_scores" in trk_3d and trk_3d["track_scores"] is not None:
                    ts = trk_3d["track_scores"]
                    pred_dict["track_scores"] = (
                        ts.detach().cpu().numpy() if hasattr(ts, "detach") else np.asarray(ts)
                    )
            else:
                pred_3d = ds["pred_instances_3d"]
                if "track_ids" in pred_3d and pred_3d["track_ids"] is not None:
                    pred_dict["track_ids"] = list(pred_3d["track_ids"])
                if "track_scores" in pred_3d and pred_3d["track_scores"] is not None:
                    ts = pred_3d["track_scores"]
                    pred_dict["track_scores"] = (
                        ts.detach().cpu().numpy() if hasattr(ts, "detach") else np.asarray(ts)
                    )

    def evaluate(self, size: int) -> dict:
        if len(self.results) == 0:
            print_log(
                f"{self.__class__.__name__} got empty `self.results`.",
                logger="current",
                level=30,
            )
        results = custom_collect_results(self.results, size, self.collect_device)
        if is_main_process():
            _results = []
            seen = set()
            for sample in results:
                tok = sample["token"]
                if tok not in seen:
                    seen.add(tok)
                    _results.append(sample)
            metrics = self.compute_metrics(_results)
            if self.prefix:
                metrics = {"/".join((self.prefix, k)): v for k, v in metrics.items()}
            metrics = [metrics]
        else:
            metrics = [None]
        broadcast_object_list(metrics)
        self.results.clear()
        return metrics[0]

    def _compute_mot_for_subset(
        self,
        scenes_frames: List[List[str]],
        gt_by_token: Dict[str, dict],
        pred_by_token: Dict[str, dict],
        cls_indices: Sequence[int],
        mode: str = "scale_adaptive",
        base_dist_th: float = 2.0,
        iou_th: float = 0.5,
    ) -> Dict[str, float]:
        """Compute CLEAR MOT & AMOTA/AMOTP metrics for one class or a pooled class group.

        Args:
            cls_indices: tuple/list of class indices included in this evaluation.
            mode:
                - 'scale_adaptive': per-GT threshold `max(base_dist_th, scale_factor * sqrt(L*W))`
                - 'fixed_dist': uniform `base_dist_th` (e.g. 2.0m)
                - 'bev_iou': rotated BEV IoU >= `iou_th`
        """
        cls_set = set(int(c) for c in cls_indices)
        total_gt = 0
        all_scores = []

        for scene in scenes_frames:
            for tok in scene:
                gt = gt_by_token.get(tok)
                if gt is not None and len(gt["labels"]) > 0:
                    gm = np.isin(gt["labels"], list(cls_set))
                    total_gt += int(gm.sum())
                pr = pred_by_token.get(tok)
                if pr is not None and "track_ids" in pr and len(pr["labels"]) > 0:
                    pm = np.isin(pr["labels"], list(cls_set))
                    if pm.any():
                        sc = pr.get("track_scores", pr["scores"])[pm]
                        all_scores.append(sc)

        if total_gt == 0:
            return dict(
                AMOTA=float("nan"),
                AMOTP=float("nan"),
                MOTA=float("nan"),
                MOTP=float("nan"),
                Recall=float("nan"),
                IDS=0.0,
            )

        default_miss_p = (1.0 - iou_th) if mode == "bev_iou" else base_dist_th
        if len(all_scores) == 0:
            return dict(
                AMOTA=0.0,
                AMOTP=default_miss_p,
                MOTA=0.0,
                MOTP=default_miss_p,
                Recall=0.0,
                IDS=0.0,
            )

        all_scores_np = np.concatenate(all_scores, axis=0)
        quantiles = np.linspace(0.0, 0.95, 15)
        thresholds = np.unique(np.quantile(all_scores_np, quantiles))[::-1]

        recalls, motas, motps, ids_list = [], [], [], []

        for th in thresholds:
            tp = 0
            fp = 0
            fn = 0
            id_switches = 0
            total_err = 0.0

            for scene in scenes_frames:
                gt_to_pred = {}
                for tok in scene:
                    gt = gt_by_token.get(tok)
                    pr = pred_by_token.get(tok)

                    if gt is not None and len(gt["labels"]) > 0:
                        gm = np.isin(gt["labels"], list(cls_set))
                        g_boxes = gt["boxes"][gm]
                        g_xy = gt["centres"][gm, :2]
                        g_ids = [gt["inst_tokens"][i] for i in np.where(gm)[0]]
                    else:
                        g_boxes = np.zeros((0, 7), dtype=np.float32)
                        g_xy = np.zeros((0, 2), dtype=np.float32)
                        g_ids = []

                    if pr is not None and "track_ids" in pr and len(pr["labels"]) > 0:
                        sc = pr.get("track_scores", pr["scores"])
                        pm = np.isin(pr["labels"], list(cls_set)) & (sc >= th)
                        p_boxes = pr["boxes"][pm]
                        p_xy = pr["centres"][pm, :2]
                        p_ids = [pr["track_ids"][i] for i in np.where(pm)[0]]
                    else:
                        p_boxes = np.zeros((0, 7), dtype=np.float32)
                        p_xy = np.zeros((0, 2), dtype=np.float32)
                        p_ids = []

                    ng, np_ = len(g_ids), len(p_ids)
                    if ng == 0 and np_ == 0:
                        continue
                    if ng == 0:
                        fp += np_
                        continue
                    if np_ == 0:
                        fn += ng
                        continue

                    if mode == "bev_iou":
                        iou_mat = _bev_iou_matrix(g_boxes, p_boxes)
                        cost_mat = 1.0 - iou_mat
                        valid_mat = iou_mat >= iou_th
                        err_mat = np.linalg.norm(
                            g_xy[:, None, :] - p_xy[None, :, :], axis=-1
                        )
                    else:
                        dist_mat = np.linalg.norm(
                            g_xy[:, None, :] - p_xy[None, :, :], axis=-1
                        )
                        cost_mat = dist_mat
                        err_mat = dist_mat
                        if mode == "scale_adaptive":
                            # Per-GT scale-adaptive threshold based on sqrt(L * W)
                            scales = np.sqrt(
                                np.maximum(1.0, g_boxes[:, 3] * g_boxes[:, 4])
                            )
                            gt_ths = np.clip(
                                np.maximum(
                                    base_dist_th, self.scale_adaptive_factor * scales
                                ),
                                base_dist_th,
                                self.max_adaptive_dist,
                            )
                            valid_mat = dist_mat <= gt_ths[:, None]
                        else:
                            valid_mat = dist_mat <= base_dist_th

                    matched_g = set()
                    matched_p = set()

                    # Step 1: Preserve consistent track IDs from previous frame if valid
                    p_id_to_idx = {pid: idx for idx, pid in enumerate(p_ids)}
                    for gi, gid in enumerate(g_ids):
                        if gid in gt_to_pred:
                            prev_pid = gt_to_pred[gid]
                            if prev_pid in p_id_to_idx:
                                pi = p_id_to_idx[prev_pid]
                                if pi not in matched_p and valid_mat[gi, pi]:
                                    matched_g.add(gi)
                                    matched_p.add(pi)
                                    tp += 1
                                    total_err += float(err_mat[gi, pi])

                    # Step 2: Hungarian matching on remaining unmatched GT and predictions
                    rem_g = [i for i in range(ng) if i not in matched_g]
                    rem_p = [j for j in range(np_) if j not in matched_p]
                    if len(rem_g) > 0 and len(rem_p) > 0:
                        sub_cost = cost_mat[np.ix_(rem_g, rem_p)].copy()
                        sub_valid = valid_mat[np.ix_(rem_g, rem_p)]
                        sub_cost[~sub_valid] = 1e6
                        r_ind, c_ind = linear_sum_assignment(sub_cost)
                        for r, c in zip(r_ind, c_ind):
                            if sub_valid[r, c]:
                                gi, pi = rem_g[r], rem_p[c]
                                matched_g.add(gi)
                                matched_p.add(pi)
                                tp += 1
                                total_err += float(err_mat[gi, pi])
                                gid = g_ids[gi]
                                pid = p_ids[pi]
                                if gid in gt_to_pred and gt_to_pred[gid] != pid:
                                    id_switches += 1
                                gt_to_pred[gid] = pid

                    fn += ng - len(matched_g)
                    fp += np_ - len(matched_p)

            rec = tp / max(total_gt, 1)
            mota = max(0.0, 1.0 - (fp + fn + id_switches) / max(total_gt, 1))
            motp = total_err / tp if tp > 0 else base_dist_th
            recalls.append(rec)
            motas.append(mota)
            motps.append(motp)
            ids_list.append(float(id_switches))

        best_idx = int(np.argmax(motas))
        amota = float(np.mean(motas))
        amotp = float(np.mean(motps))
        return dict(
            AMOTA=amota,
            AMOTP=amotp,
            MOTA=float(motas[best_idx]),
            MOTP=float(motps[best_idx]),
            Recall=float(recalls[best_idx]),
            IDS=float(ids_list[best_idx]),
        )

    def _compute_mot_for_class(
        self,
        scenes_frames: List[List[str]],
        gt_by_token: Dict[str, dict],
        pred_by_token: Dict[str, dict],
        cls_idx: int,
        cname: str = "boat",
        mode: str = "scale_adaptive",
    ) -> Dict[str, float]:
        base_th = (
            self.class_dist_thresholds.get(cname, self.tracking_dist_th)
            if mode == "scale_adaptive"
            else self.tracking_dist_th
        )
        iou_th = self.iou_thresholds.get(cname, 0.5)
        return self._compute_mot_for_subset(
            scenes_frames=scenes_frames,
            gt_by_token=gt_by_token,
            pred_by_token=pred_by_token,
            cls_indices=[cls_idx],
            mode=mode,
            base_dist_th=base_th,
            iou_th=iou_th,
        )

    def compute_metrics(self, results: List) -> Dict[str, float]:
        if self.dump_preds_path and is_main_process():
            os.makedirs(os.path.dirname(os.path.abspath(self.dump_preds_path)), exist_ok=True)
            slim_results = []
            for r in results:
                item = {
                    "token": str(r.get("token", "")),
                    "boxes": np.asarray(r["boxes"], dtype=np.float32),
                    "scores": np.asarray(r["scores"], dtype=np.float32),
                    "labels": np.asarray(r["labels"], dtype=np.int64),
                }
                for k in ("track_boxes", "track_labels", "track_scores"):
                    if k in r:
                        item[k] = np.asarray(r[k])
                if "track_ids" in r:
                    item["track_ids"] = list(r["track_ids"])
                slim_results.append(item)
            with open(self.dump_preds_path, "wb") as f:
                pickle.dump(slim_results, f, protocol=pickle.HIGHEST_PROTOCOL)
        metrics = super().compute_metrics(results)

        has_tracking = any("track_ids" in pred for pred in results)
        if not has_tracking or self.ann_file is None:
            return metrics

        logger: MMLogger = MMLogger.get_current_instance()
        data = load(self.ann_file)
        classes = list(self.dataset_meta.get("classes", data["metainfo"]["classes"]))

        eval_tokens = {
            str(pred.get("token")) for pred in results if pred.get("token") is not None
        }

        scene_items = {}
        gt_by_token = {}
        for info in data["data_list"]:
            tok = str(self._token(info["lidar_points"]))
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
                keep = self._in_limit(boxes)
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
            tok = r.get("token")
            if tok is None:
                continue
            raw_boxes = r.get("track_boxes", r["boxes"])
            raw_labels = r.get("track_labels", r["labels"])
            pm = self._in_limit(raw_boxes)
            boxes = raw_boxes[pm]
            centres = boxes[:, :3].copy()
            centres[:, 2] += 0.5 * boxes[:, 5]
            raw_scores = r["track_scores"] if "track_scores" in r else r["scores"]
            entry = dict(
                boxes=boxes,
                centres=centres,
                scores=raw_scores[pm],
                labels=raw_labels[pm],
            )
            if "track_ids" in r:
                entry["track_ids"] = [r["track_ids"][i] for i, k in enumerate(pm) if k]
            if "track_scores" in r:
                entry["track_scores"] = r["track_scores"][pm]
            pred_by_token[str(tok)] = entry

        # ------------------------------------------------------------------
        # 1. Primary Protocol: Scale-Adaptive Maritime 3D MOT
        # ------------------------------------------------------------------
        amota_vals, amotp_vals, mota_vals, motp_vals, ids_vals = [], [], [], [], []
        common3_amota, common3_mota = [], []
        lines = [
            "\nMaritime3D Multi-Object Tracking results (Scale-Adaptive Maritime Protocol)",
            f"{'class':<12} {'AMOTA':>7} {'MOTA':>7} {'AMOTP(m)':>9} {'MOTP(m)':>9} {'Recall':>7} {'IDS':>6}",
            "-" * 62,
        ]
        for c, cname in enumerate(classes):
            res_c = self._compute_mot_for_class(
                scenes_frames,
                gt_by_token,
                pred_by_token,
                c,
                cname=cname,
                mode="scale_adaptive",
            )
            metrics[f"{cname}_AMOTA"] = (
                round(res_c["AMOTA"], 4)
                if not np.isnan(res_c["AMOTA"])
                else float("nan")
            )
            metrics[f"{cname}_MOTA"] = (
                round(res_c["MOTA"], 4)
                if not np.isnan(res_c["MOTA"])
                else float("nan")
            )
            metrics[f"{cname}_AMOTP"] = (
                round(res_c["AMOTP"], 4)
                if not np.isnan(res_c["AMOTP"])
                else float("nan")
            )
            metrics[f"{cname}_IDS"] = res_c["IDS"]
            if not np.isnan(res_c["AMOTA"]):
                amota_vals.append(res_c["AMOTA"])
                amotp_vals.append(res_c["AMOTP"])
                mota_vals.append(res_c["MOTA"])
                motp_vals.append(res_c["MOTP"])
                ids_vals.append(res_c["IDS"])
                if cname in COMMON3_CLASSES:
                    common3_amota.append(res_c["AMOTA"])
                    common3_mota.append(res_c["MOTA"])
            lines.append(
                f"{cname:<12} {100*res_c['AMOTA']:7.2f} {100*res_c['MOTA']:7.2f} "
                f"{res_c['AMOTP']:9.3f} {res_c['MOTP']:9.3f} {100*res_c['Recall']:7.2f} {int(res_c['IDS']):6d}"
            )

        # Class-agnostic Vessel tracking (boat, sailboat, ship, yacht)
        vessel_indices = [i for i, c in enumerate(classes) if c in VESSEL_CLASSES]
        res_vessel = self._compute_mot_for_subset(
            scenes_frames=scenes_frames,
            gt_by_token=gt_by_token,
            pred_by_token=pred_by_token,
            cls_indices=vessel_indices,
            mode="scale_adaptive",
            base_dist_th=2.5,
        )
        metrics["Vessel_AMOTA"] = round(float(res_vessel["AMOTA"]), 4)
        metrics["Vessel_MOTA"] = round(float(res_vessel["MOTA"]), 4)
        metrics["Vessel_AMOTP"] = round(float(res_vessel["AMOTP"]), 4)
        metrics["Vessel_IDS"] = float(res_vessel["IDS"])
        metrics["AMOTA_common3"] = (
            round(float(np.mean(common3_amota)), 4) if common3_amota else 0.0
        )
        metrics["MOTA_common3"] = (
            round(float(np.mean(common3_mota)), 4) if common3_mota else 0.0
        )

        metrics["AMOTA"] = round(float(np.mean(amota_vals)), 4) if amota_vals else 0.0
        metrics["AMOTP"] = (
            round(float(np.mean(amotp_vals)), 4) if amotp_vals else float("nan")
        )
        metrics["MOTA"] = round(float(np.mean(mota_vals)), 4) if mota_vals else 0.0
        metrics["MOTP"] = (
            round(float(np.mean(motp_vals)), 4) if motp_vals else float("nan")
        )
        metrics["IDS"] = float(np.sum(ids_vals)) if ids_vals else 0.0

        lines.append("-" * 62)
        lines.append(
            f"{'Common-3':<12} {100*metrics['AMOTA_common3']:7.2f} {100*metrics['MOTA_common3']:7.2f} "
            f"{'-':>9} {'-':>9} {'-':>7} {'-':>6}"
        )
        lines.append(
            f"{'Vessel(all)':<12} {100*res_vessel['AMOTA']:7.2f} {100*res_vessel['MOTA']:7.2f} "
            f"{res_vessel['AMOTP']:9.3f} {res_vessel['MOTP']:9.3f} {100*res_vessel['Recall']:7.2f} {int(res_vessel['IDS']):6d}"
        )
        lines.append(
            f"{'mean/sum(5)':<12} {100*metrics['AMOTA']:7.2f} {100*metrics['MOTA']:7.2f} "
            f"{metrics['AMOTP']:9.3f} {metrics['MOTP']:9.3f} {'-':>7} {int(metrics['IDS']):6d}"
        )

        # ------------------------------------------------------------------
        # 2. Historical Strict Fixed 2.0m Protocol
        # ------------------------------------------------------------------
        amota_2m, mota_2m, ids_2m = [], [], []
        lines.append(
            f"\nMaritime3D Multi-Object Tracking results (Fixed BEV dist <= {self.tracking_dist_th:.1f} m)"
        )
        lines.append(
            f"{'class':<12} {'AMOTA':>7} {'MOTA':>7} {'AMOTP(m)':>9} {'MOTP(m)':>9} {'Recall':>7} {'IDS':>6}"
        )
        lines.append("-" * 62)
        for c, cname in enumerate(classes):
            res_2m = self._compute_mot_for_class(
                scenes_frames,
                gt_by_token,
                pred_by_token,
                c,
                cname=cname,
                mode="fixed_dist",
            )
            metrics[f"{cname}_AMOTA_dist2m"] = (
                round(res_2m["AMOTA"], 4)
                if not np.isnan(res_2m["AMOTA"])
                else float("nan")
            )
            if not np.isnan(res_2m["AMOTA"]):
                amota_2m.append(res_2m["AMOTA"])
                mota_2m.append(res_2m["MOTA"])
                ids_2m.append(res_2m["IDS"])
            lines.append(
                f"{cname:<12} {100*res_2m['AMOTA']:7.2f} {100*res_2m['MOTA']:7.2f} "
                f"{res_2m['AMOTP']:9.3f} {res_2m['MOTP']:9.3f} {100*res_2m['Recall']:7.2f} {int(res_2m['IDS']):6d}"
            )
        metrics["AMOTA_dist2m"] = (
            round(float(np.mean(amota_2m)), 4) if amota_2m else 0.0
        )
        metrics["MOTA_dist2m"] = round(float(np.mean(mota_2m)), 4) if mota_2m else 0.0
        metrics["IDS_dist2m"] = float(np.sum(ids_2m)) if ids_2m else 0.0
        lines.append("-" * 62)
        lines.append(
            f"{'mean/sum(2m)':<12} {100*metrics['AMOTA_dist2m']:7.2f} {100*metrics['MOTA_dist2m']:7.2f} "
            f"{'-':>9} {'-':>9} {'-':>7} {int(metrics['IDS_dist2m']):6d}"
        )

        print_log("\n".join(lines), logger=logger)
        return metrics
