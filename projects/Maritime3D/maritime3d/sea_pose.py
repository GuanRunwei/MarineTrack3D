"""Sea-surface CenterPoint with 9-DoF boxes (target pitch / roll).

EvidenceSeaCenterHead + two (sin, cos) heads for pitch and roll, so that the
final model (sea surface + MariFusion) predicts [x, y, z, l, w, h, yaw, pitch,
roll] like the 9-DoF CenterPoint. The sea-surface machinery only reads the
first 10 columns of the box code and is unchanged; the attitude code is
appended as columns 10-13 (pitch sin/cos, roll sin/cos).

Needs ``common_heads`` with ``pitch=(2, 2), roll=(2, 2)``, 14
``code_weights``, dataset ``box_3d_dof=9`` / ``box_type_3d='Maritime'``.
"""
from typing import List

import torch
from mmengine.structures import InstanceData
from torch import Tensor

from mmdet3d.registry import MODELS
from mmdet3d.structures import LiDARInstance3DBoxes
from .evidence_centerpoint import (EvidenceCenterPointBBoxCoder,
                                   EvidenceSeaCenterHead)
from mmdet3d.registry import TASK_UTILS


@TASK_UTILS.register_module()
class EvidencePoseCenterPointBBoxCoder(EvidenceCenterPointBBoxCoder):
    """'vel' = [a2c (2), log_b, fb, pitch (2), roll (2)] -> box
    [x, y, z, l, w, h, yaw, log_b, fb, pitch, roll]."""

    def decode(self, heat, rot_sine, rot_cosine, hei, dim, vel, reg=None,
               task_id=-1) -> List[dict]:
        batch, K = heat.shape[0], self.max_num
        _, inds, _, _, _ = self._topk(heat, K=K)
        a = self._transpose_and_gather_feat(vel[:, 4:8], inds).view(
            batch, K, 4)
        pitch = torch.atan2(a[..., 0:1], a[..., 1:2])
        roll = torch.atan2(a[..., 2:3], a[..., 3:4])
        pcr = torch.as_tensor(self.post_center_range, device=heat.device)
        return self._with_att(heat, rot_sine, rot_cosine, hei, dim,
                              vel[:, :4], reg, task_id, pitch, roll, pcr)

    def _with_att(self, heat, rs, rc, hei, dim, vel4, reg, task_id, pitch,
                  roll, pcr):
        batch, K = heat.shape[0], self.max_num
        # reuse the parent's geometry by decoding unmasked boxes
        saved = self.post_center_range, self.score_threshold
        self.post_center_range = [-1e9, -1e9, -1e9, 1e9, 1e9, 1e9]
        self.score_threshold = None
        try:
            full = EvidenceCenterPointBBoxCoder.decode(
                self, heat, rs, rc, hei, dim, vel4, reg, task_id)
        finally:
            self.post_center_range, self.score_threshold = saved
        res = []
        for i in range(batch):
            boxes = torch.cat([full[i]['bboxes'], pitch[i], roll[i]], dim=1)
            sc = full[i]['scores']
            m = (boxes[:, :3] >= pcr[:3]).all(1) & \
                (boxes[:, :3] <= pcr[3:]).all(1)
            if self.score_threshold:
                m &= sc > self.score_threshold
            res.append(dict(bboxes=boxes[m], scores=sc[m],
                            labels=full[i]['labels'][m]))
        return res


@MODELS.register_module()
class EvidenceSeaPoseCenterHead(EvidenceSeaCenterHead):
    EXTRA_KEYS = ('pitch', 'roll')

    def get_targets_single(self, gt_instances_3d):
        labels = gt_instances_3d.labels_3d
        boxes = gt_instances_3d.bboxes_3d.tensor
        base = InstanceData(
            labels_3d=labels,
            bboxes_3d=LiDARInstance3DBoxes(boxes[:, :7], box_dim=7))
        if 'anchors_3d' in gt_instances_3d:
            base.anchors_3d = gt_instances_3d.anchors_3d
        heatmaps, codes, inds, masks = super().get_targets_single(base)
        att = boxes[:, 7:9].to(labels.device)
        acode = torch.stack(
            [att[:, 0].sin(), att[:, 0].cos(), att[:, 1].sin(),
             att[:, 1].cos()], dim=1)
        flag = 0
        for t, names in enumerate(self.class_names):
            # same per-task ordering as the parent: class by class
            sel = torch.cat([torch.where(labels == flag + j)[0]
                             for j in range(len(names))])
            flag += len(names)
            rows = codes[t].shape[0]
            ext = codes[t].new_zeros(rows, 4)
            n = min(len(sel), rows)
            ext[:n] = acode[sel[:n]]
            codes[t] = torch.cat([codes[t], ext], dim=1)
        return heatmaps, codes, inds, masks

    def predict_by_feat(self, preds_dicts, batch_input_metas, *args,
                        **kwargs):
        for preds_dict in preds_dicts:
            p = preds_dict[0]
            extra = [p['sig'], p['fb']] if 'sig' in p else \
                [torch.zeros_like(p['a2c'])]
            p['vel'] = torch.cat([p['a2c']] + extra + [p['pitch'], p['roll']],
                                 dim=1)
        # skip EvidenceSeaCenterHead's own predict (it rebuilds 7-d boxes)
        # the 11-column working box (pitch / roll after log_b, fb) is held in
        # plain LiDAR boxes; the final 9-DoF type is restored below
        orig = [m['box_type_3d'] for m in batch_input_metas]
        for m in batch_input_metas:
            m['box_type_3d'] = LiDARInstance3DBoxes
        try:
            results = super(EvidenceSeaCenterHead, self).predict_by_feat(
                preds_dicts, batch_input_metas, *args, **kwargs)
        finally:
            for m, t in zip(batch_input_metas, orig):
                m['box_type_3d'] = t
        for meta, r in zip(batch_input_metas, results):
            b = r.bboxes_3d.tensor  # cols 7/8: log_b, fb; 9/10: pitch, roll
            box = torch.cat([b[:, :7], b[:, 9:11]], dim=1).clone()
            if self.sea is not None and self.sea_at_test:
                box[:, 2] = self._sea_bottoms(meta, b, r.scores_3d)
            r.bboxes_3d = meta['box_type_3d'](box, box_dim=9)
        return results
