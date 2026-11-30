"""BEVFusion-LC, 9-DoF head, trained jointly for 80 epochs (LiDAR + two front cameras).

The 20+6 ep entry fine-tunes the camera branch from a TransFusion-L
checkpoint (official recipe, 7-DoF). This one trains LiDAR and camera together
from scratch for 80 epochs and predicts pitch / roll too. Same architecture,
data and GroupNorm backbone as gn_bevfusion_lidar-cam; lr 1e-4, warmup +
cosine. The camera BEV feature is dropped for a whole batch with p=0.3 so the
LiDAR path organises itself first (on LCOD the dense camera BEV otherwise
drowned the LiDAR branch).
"""
_base_ = ['./gn_bevfusion_lidar-cam_maritime-bench.py']

model = dict(
    cam_dropout=0.3,
    bbox_head=dict(
        common_heads=dict(pitch=[2, 2], roll=[2, 2]),
        bbox_coder=dict(type='TransFusionPoseBBoxCoder', code_size=12),
        train_cfg=dict(code_weights=[1.0] * 12)))

# 9-DoF: every box carries the target's pitch and roll [x,y,z,l,w,h,yaw,pitch,
# roll] (MaritimePoseBoxes keeps them consistent under rotate / scale / flip),
# regressed as (sin, cos) by two extra heads (TransFusionPoseBBoxCoder, code
# size 12). AP keeps the 7-DoF IoU; MaritimeMetric also reports AOE_pitch /
# AOE_roll.
_pose_ds = dict(box_type_3d='Maritime', box_3d_dof=9)
train_dataloader = dict(dataset=_pose_ds)
val_dataloader = dict(dataset=_pose_ds)
test_dataloader = dict(dataset=_pose_ds)

epoch_num = 80
train_cfg = dict(by_epoch=True, max_epochs=epoch_num, val_interval=5)
param_scheduler = [
    dict(type="LinearLR", start_factor=0.33333333, by_epoch=False, begin=0,
         end=500),
    dict(type="CosineAnnealingLR", begin=0, T_max=epoch_num, end=epoch_num,
         by_epoch=True, eta_min_ratio=1e-4, convert_to_iter_based=True),
    dict(type="CosineAnnealingMomentum", eta_min=0.8947, begin=0,
         end=epoch_num * 0.4, by_epoch=True, convert_to_iter_based=True),
    dict(type="CosineAnnealingMomentum", eta_min=1, begin=epoch_num * 0.4,
         end=epoch_num, by_epoch=True, convert_to_iter_based=True),
]
load_from = None
