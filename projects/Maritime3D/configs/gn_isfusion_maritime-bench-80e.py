"""IS-Fusion (CVPR 2024: Hierarchical Scene Fusion + Instance-Guided Fusion),
9-DoF head, 80 epochs, LiDAR + two front cameras, trained jointly from scratch.

See maritime3d/isfusion.py. Shares the exact data pipeline, image resolution
(320x1024), LiDAR voxel grid (3200x3200x80 -> 400x400 BEV), GroupNorm 2D
normalization, 9-DoF TransFusionPoseBBoxCoder, and 80-epoch cosine schedule
with gn_bevfusion_lidar-cam_maritime-bench-80e.py and
gn_transfusion-lc_maritime-bench-80e.py.
"""
_base_ = ['./gn_bevfusion_lidar-cam_maritime-bench.py']

custom_imports = dict(
    imports=['projects.Maritime3D.maritime3d',
             'projects.BEVFusion.bevfusion'],
    allow_failed_imports=False)

gn = dict(type='GN', num_groups=32, eps=1e-3)

model = dict(
    type='ISFusion',
    cam_dropout=0.3,
    view_transform=None,
    fusion_layer=None,
    img_backbone=dict(with_cp=True),
    isfusion_encoder=dict(
        type='ISFusionEncoder',
        embed_dims=256,
        lidar_channels=512,
        num_classes=5,
        bev_size=400,
        num_points_in_pillar=10,
        instance_num=200,
        win_size=6,
        img_stride=8,
        point_cloud_range=[-160.0, -160.0, -8.0, 160.0, 160.0, 24.0],
        voxel_size=[0.1, 0.1, 0.4],
        out_size_factor=8,
        norm_cfg=gn),
    pts_backbone=dict(
        _delete_=True,
        type='ISFusionSECONDV2',
        in_channels=128,
        out_channels=[128, 256],
        layer_nums=[5, 5],
        layer_strides=[1, 2],
        norm_cfg=gn,
        conv_cfg=dict(type='Conv2d', bias=False)),
    bbox_head=dict(
        type='ISFusionHead',
        num_decoder_layers=1,
        in_channels=512,
        common_heads=dict(pitch=[2, 2], roll=[2, 2]),
        bbox_coder=dict(type='TransFusionPoseBBoxCoder', code_size=12),
        train_cfg=dict(code_weights=[1.0] * 12)))

# 9-DoF: every box carries the target's pitch and roll [x,y,z,l,w,h,yaw,pitch,
# roll], regressed as (sin, cos) by two extra heads (TransFusionPoseBBoxCoder,
# code size 12).
_pose_ds = dict(box_type_3d='Maritime', box_3d_dof=9)
train_dataloader = dict(dataset=_pose_ds)
val_dataloader = dict(dataset=_pose_ds)
test_dataloader = dict(dataset=_pose_ds)

epoch_num = 80
train_cfg = dict(by_epoch=True, max_epochs=epoch_num, val_interval=5)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.33333333, by_epoch=False, begin=0,
         end=500),
    dict(type='CosineAnnealingLR', begin=0, T_max=epoch_num, end=epoch_num,
         by_epoch=True, eta_min_ratio=1e-4, convert_to_iter_based=True),
    dict(type='CosineAnnealingMomentum', eta_min=0.8947, begin=0,
         end=epoch_num * 0.4, by_epoch=True, convert_to_iter_based=True),
    dict(type='CosineAnnealingMomentum', eta_min=1, begin=epoch_num * 0.4,
         end=epoch_num, by_epoch=True, convert_to_iter_based=True),
]
load_from = None
