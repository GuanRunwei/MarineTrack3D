"""BEVFusion-LC LCOD fix run.

Two fixes over ``bevfusion_lidar-cam_lcod.py``, both addressing the
diagnosed camera-chain failure (ep20 val 3d AP 0.0249 vs CenterPoint
0.2721 at ep15; diagnosis in /tmp/diag_bevfusion/report.md):

1. CAM3 stereo baseline geometry: ``LCODDataset.parse_data_info`` now
   folds the 1.604 m baseline (stored only in ``cam2img``'s 4x4
   translation column) into CAM3's ``lidar2cam``, so the LiftSplat rays
   of the right camera no longer coincide with CAM2's.  The fix lives
   in ``projects/Maritime3D/maritime3d/lcod_dataset.py`` and applies to
   every run started after it.

2. LiDAR-branch warm start: ``load_from`` points at a converted
   checkpoint holding the 167 shape-matched LiDAR keys (pillar scatter +
   SECOND backbone + SECFPN neck) from the converging LCOD CenterPoint
   run (epoch_34, val 3d AP 0.3339 @ ep30).  The previous run trained
   the LiDAR path from zero while the dense camera BEV features (28x
   the LiDAR feature energy) drowned it: LiDAR-only inference on the
   fused model scored 0.0009 vs 0.2721 for pure-LiDAR CenterPoint.
"""

_base_ = ['./bevfusion_lidar-cam_lcod.py']

load_from = 'work_dirs/bevfusion_lidar_warmstart.pth'
