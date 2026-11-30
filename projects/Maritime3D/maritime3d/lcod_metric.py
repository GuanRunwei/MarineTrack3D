# Copyright (c) OpenMMLab. All rights reserved.
"""KITTI-protocol AP metric for the LCOD dataset.

mmdet3d's :class:`KittiMetric` delegates to ``kitti_eval``, which hardcodes
the KITTI class names (``clean_data`` / ``class_to_name``), so it cannot
score arbitrary class sets. This subclass keeps KittiMetric's result
formatting and anno conversion but evaluates with a generic per-class
greedy matcher at a configurable IoU threshold (default 0.5), reporting
40-recall-point AP for bbox / BEV / 3D at the three KITTI difficulty
levels.
"""
from typing import Dict, List, Optional

import numpy as np
from mmengine.logging import MMLogger, print_log

from mmdet3d.evaluation.functional.kitti_utils.eval import (
    bev_box_overlap, d3_box_overlap, image_box_overlap)
from mmdet3d.evaluation.metrics.kitti_metric import KittiMetric
from mmdet3d.registry import METRICS

# KITTI difficulty thresholds
MIN_HEIGHTS = [40, 25, 25]
MAX_OCCLUSION = [0, 1, 2]
MAX_TRUNCATION = [0.15, 0.3, 0.5]
DIFFICULTIES = ['easy', 'moderate', 'hard']


def _gt_difficulty(anno):
    """Per-GT KITTI difficulty from 2D height, truncation and occlusion."""
    height = anno['bbox'][:, 3] - anno['bbox'][:, 1]
    diff = np.full(len(anno['name']), 3, dtype=np.int64)
    for level in range(3):
        ok = (height > MIN_HEIGHTS[level]) & \
             (anno['occluded'] <= MAX_OCCLUSION[level]) & \
             (anno['truncated'] <= MAX_TRUNCATION[level])
        diff = np.where(ok & (diff > level), level, diff)
    return diff


def _overlaps(dt_anno, gt_anno, eval_type):
    """(num_dt, num_gt) IoU matrix for one frame and eval type."""
    if len(dt_anno['name']) == 0 or len(gt_anno['name']) == 0:
        return np.zeros((len(dt_anno['name']), len(gt_anno['name'])))
    if eval_type == 'bbox':
        return image_box_overlap(dt_anno['bbox'], gt_anno['bbox'])
    gt_boxes = np.concatenate(
        [gt_anno['location'], gt_anno['dimensions'],
         gt_anno['rotation_y'][..., None]], axis=1)
    dt_boxes = np.concatenate(
        [dt_anno['location'], dt_anno['dimensions'],
         dt_anno['rotation_y'][..., None]], axis=1)
    if eval_type == 'bev':
        # camera-frame BEV: x/z location, x/z extents, yaw
        return bev_box_overlap(dt_boxes[:, [0, 2, 3, 5, 6]],
                               gt_boxes[:, [0, 2, 3, 5, 6]])
    return d3_box_overlap(dt_boxes, gt_boxes)


def _ap40(recall, precision):
    """40-recall-point interpolated AP (KITTI R40)."""
    points = np.arange(0, 1.0 + 1.0 / 40, 1.0 / 40)
    ap = 0.0
    for r in points:
        pre = precision[recall >= r]
        ap += (pre.max() if len(pre) else 0.0) / 41.0
    return ap


def _eval_class(gt_annos, dt_annos, cls_name, difficulty, iou_thr,
                eval_type):
    """Greedy score-sorted matching of one class at one difficulty."""
    # valid GT are the ones to detect; GT of a harder level is 'ignored':
    # detections matched to it are neither TP nor FP.
    gt_flags = []  # (frame, idx) -> 1 valid, 0 ignored
    num_valid_gt = 0
    for anno in gt_annos:
        is_cls = np.array([n == cls_name for n in anno['name']])
        diff = _gt_difficulty(anno)
        flags = np.zeros(len(anno['name']), dtype=np.int64)
        flags[is_cls & (diff <= difficulty)] = 1
        flags[is_cls & (diff > difficulty)] = 0
        num_valid_gt += int((flags == 1).sum())
        gt_flags.append(flags)

    dets = []  # (score, frame, idx)
    for i, anno in enumerate(dt_annos):
        for j, n in enumerate(anno['name']):
            if n == cls_name:
                dets.append((float(anno['score'][j]), i, j))
    dets.sort(key=lambda d: -d[0])

    ov_cache = {}
    matched = [np.zeros(len(a['name']), dtype=bool) for a in gt_annos]
    tps, fps, scores = [], [], []
    for score, fi, di in dets:
        if fi not in ov_cache:
            ov_cache[fi] = _overlaps(dt_annos[fi], gt_annos[fi], eval_type)
        ov = ov_cache[fi][di]
        jmax = int(np.argmax(ov)) if len(ov) else -1
        if jmax >= 0 and ov[jmax] >= iou_thr and gt_flags[fi][jmax] == 1:
            if not matched[fi][jmax]:
                tps.append(1.0)
                fps.append(0.0)
                matched[fi][jmax] = True
            else:
                fps.append(1.0)
                tps.append(0.0)
        elif jmax >= 0 and ov[jmax] >= iou_thr:
            # matched an ignored GT: not counted
            continue
        else:
            tps.append(0.0)
            fps.append(1.0)
        scores.append(score)

    if num_valid_gt == 0:
        return None
    tps = np.cumsum(tps)
    fps = np.cumsum(fps)
    recall = tps / num_valid_gt
    precision = tps / np.maximum(tps + fps, 1e-9)
    return _ap40(recall, precision)


def lcod_eval(gt_annos, dt_annos, classes, iou_thr=0.5, eval_types=None):
    """Evaluate KITTI-style annos for arbitrary classes at one IoU level."""
    if eval_types is None:
        eval_types = ['bbox', 'bev', '3d']
    result = ''
    ap_dict = {}
    overall = {t: np.zeros(3) for t in eval_types}
    for cls_name in classes:
        result += f'\n----------- {cls_name} AP40@IoU{iou_thr} -----------\n'
        for eval_type in eval_types:
            aps = []
            for difficulty in range(3):
                ap = _eval_class(gt_annos, dt_annos, cls_name, difficulty,
                                 iou_thr, eval_type)
                aps.append(ap)
            for d, ap in zip(DIFFICULTIES, aps):
                if ap is not None:
                    ap_dict[f'LCOD/{cls_name}_{eval_type}_AP40_{d}'] = \
                        float(ap)
                    overall[eval_type][DIFFICULTIES.index(d)] += ap
            result += '{} AP40: {}\n'.format(
                eval_type, ', '.join('{:.4f}'.format(a) if a is not None
                                     else 'n/a' for a in aps))
    ncls = len(classes)
    for eval_type in eval_types:
        for d in range(3):
            ap_dict[f'LCOD/Overall_{eval_type}_AP40_{DIFFICULTIES[d]}'] = \
                float(overall[eval_type][d] / ncls)
    result += f'\nOverall AP40@IoU{iou_thr}: ' + ', '.join(
        '{} {:.4f}/{:.4f}/{:.4f}'.format(
            t, *(overall[t] / ncls)) for t in eval_types)
    return result, ap_dict


@METRICS.register_module()
class LCODMetric(KittiMetric):
    """KittiMetric with class-agnostic KITTI-protocol evaluation.

    Args:
        iou_thr (float): IoU threshold for a match (3D IoU for '3d',
            BEV IoU for 'bev', 2D IoU for 'bbox'). Defaults to 0.5.
    """

    def __init__(self, *args, iou_thr: float = 0.5, **kwargs) -> None:
        self.iou_thr = iou_thr
        super().__init__(*args, **kwargs)

    def kitti_evaluate(self,
                       results_dict: dict,
                       gt_annos: List[dict],
                       metric: Optional[str] = None,
                       classes: Optional[List[str]] = None,
                       logger: Optional[MMLogger] = None) -> Dict[str, float]:
        """Evaluate in KITTI protocol with arbitrary class names."""
        ap_dict = dict()
        for name in results_dict:
            if name == 'pred_instances' or metric == 'img_bbox':
                eval_types = ['bbox']
            else:
                eval_types = ['bbox', 'bev', '3d']
            ap_result_str, ap_dict_ = lcod_eval(
                gt_annos,
                results_dict[name],
                classes,
                iou_thr=self.iou_thr,
                eval_types=eval_types)
            for ap_type, ap in ap_dict_.items():
                ap_dict[f'{name}/{ap_type}'] = float(f'{ap:.4f}')

            print_log(f'Results of {name}:\n' + ap_result_str, logger=logger)

        return ap_dict
