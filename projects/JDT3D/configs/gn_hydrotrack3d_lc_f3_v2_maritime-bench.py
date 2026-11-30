"""HydroTrack3D (MariFusion-Track) Camera+LiDAR Stage-2 V2 (3-frame joint detection, tracking, and forecasting, lc_f3_v2) on Maritime3D benchmark.

Warmstarted from Stage-1 V2 (`work_dirs/bench_gn_hydrotrack3d_lc_f1_v2/best_stage1.pth`)
with pure LiDAR BEV + full-resolution [640, 2048] RGB ResNet-50 2-level FPN + E-SIF
and 3-frame HydroSpatialTemporalReasoner + RANSAC/IMU ego-motion compensation (`if_update_ego=True`).
"""
_base_ = ['./gn_hydrotrack3d_lc_f1_v2_maritime-bench.py']

num_frames_per_sample = 3
num_epochs = 16

model = dict(
    batch_clip=False,
    tracking=True,
    train_backbone=True,
    train_img_backbone=True,
    freeze_lidar_base=False,
    if_update_ego=True,
    motion_prediction=False,
    motion_prediction_ref_update=False,
    runtime_tracker=dict(
        output_threshold=0.2,
        score_threshold=0.4,
        record_threshold=0.4,
        max_age_since_update=7,
    ),
    spatial_temporal_reason=dict(
        type='HydroSpatialTemporalReasoner',
        history_reasoning=True,
        future_reasoning=True,
        fut_len=8,
        enable_hydro_decouple=True,
        enable_heading_rectify=True,
    ),
)

train_dataloader = dict(
    dataset=dict(
        num_frames_per_sample=num_frames_per_sample,
        forecasting=True,
    ),
)

lr = 1e-4
optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys=dict(
            img_backbone=dict(lr_mult=0.1),
            img_neck=dict(lr_mult=0.2),
            pts_voxel_encoder=dict(lr_mult=0.1),
            pts_middle_encoder=dict(lr_mult=0.1),
            pts_backbone=dict(lr_mult=0.1),
            pts_neck=dict(lr_mult=0.1),
        )
    ),
)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.33333333, by_epoch=False, begin=0, end=500),
    dict(
        type='CosineAnnealingLR',
        begin=0,
        T_max=num_epochs,
        end=num_epochs,
        by_epoch=True,
        eta_min_ratio=1e-4,
        convert_to_iter_based=True,
    ),
    dict(
        type='CosineAnnealingMomentum',
        eta_min=0.8947,
        begin=0,
        end=int(num_epochs * 0.4),
        by_epoch=True,
        convert_to_iter_based=True,
    ),
    dict(
        type='CosineAnnealingMomentum',
        eta_min=1.0,
        begin=int(num_epochs * 0.4),
        end=num_epochs,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
]

train_cfg = dict(by_epoch=True, max_epochs=num_epochs, val_interval=2)

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=2,
        max_keep_ckpts=4,
        save_best='Maritime/AMOTA',
        rule='greater',
    ),
)

load_from = 'work_dirs/bench_gn_hydrotrack3d_lc_f1_v2/best_stage1.pth'
find_unused_parameters = True
