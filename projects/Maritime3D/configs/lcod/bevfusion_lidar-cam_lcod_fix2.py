"""Second-round fix for BEVFusion on LCOD.

Round 1 (``bevfusion_lidar-cam_lcod_fix.py``) kept the CAM3 baseline geometry
fix and the CP epoch_34 warm start, but by epoch 9/10 the LiDAR pathway had
collapsed again: fused 3d AP40 = 0.0000 and lidar-only ablation = 0.0000, with
warm-started weights drifting 14-26% relative L2 in 10 epochs (diag6/diag7 in
/tmp/diag_bevfusion). Camera BEV features still carry 5-18x the energy of the
LiDAR ones, so joint training keeps drowning the LiDAR branch.

This config pins the LiDAR voxel-to-BEV extractor at its warm-start quality
(``pts_middle_encoder`` gets lr 0 via paramwise_cfg) and randomly drops the
camera BEV feature (p=0.4, per training batch) so the head must first organize
a LiDAR-only solution and the camera stream can only add on top.
"""

_base_ = ['./bevfusion_lidar-cam_lcod_fix.py']

model = dict(cam_dropout=0.4)

optim_wrapper = dict(
    paramwise_cfg=dict(
        custom_keys={'pts_middle_encoder': dict(lr_mult=0, decay_mult=0)}))
