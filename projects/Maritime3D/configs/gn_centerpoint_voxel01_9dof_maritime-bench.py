"""CenterPoint (GroupNorm, 20 epochs) with 9-DoF boxes and nothing else.

Identical to gn_centerpoint_voxel01_maritime-bench.py (data, augmentation,
schedule, heatmap loss, metric) except that every box carries the target's
pitch and roll: [x, y, z, l, w, h, yaw, pitch, roll] (MaritimePoseBoxes, so
the rotate / scale / flip augmentations keep pitch and roll consistent),
regressed as (sin, cos) by two extra heads. MaritimeMetric then also reports
AOE_pitch / AOE_roll. Detection AP keeps the 7-DoF IoU, so the AP change is
what predicting attitude costs or buys the shared features.

gn_centerpoint_voxel01_9dof-cb_maritime-bench.py additionally swaps in the
class-balanced heatmap loss; this config isolates the 9-DoF part.
"""
_base_ = ['./gn_centerpoint_voxel01_maritime-bench.py']

model = dict(
    pts_bbox_head=dict(
        type='MaritimeCenterHead',
        common_heads=dict(pitch=(2, 2), roll=(2, 2)),
        bbox_coder=dict(type='MaritimePoseCenterPointBBoxCoder', code_size=9)),
    train_cfg=dict(pts=dict(code_weights=[1.0] * 12)))

pose = dict(box_type_3d='Maritime', box_3d_dof=9)
train_dataloader = dict(dataset=pose)
val_dataloader = dict(dataset=pose)
test_dataloader = dict(dataset=pose)
