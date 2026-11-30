'''Standard Sparse Cross-Attention Fusion (un-truncated RoI, no evidential gate, coupled Cartesian) - Stage-2 (f3, 10 epochs).'''
_base_ = ['./fusion_cross_attn_coupled_f1.py']
num_frames_per_sample = 3
num_epochs = 4
model = dict(
    batch_clip=False,
    tracking=True,
    train_backbone=False,
    train_img_backbone=True,
    freeze_lidar_base=True,
    if_update_ego=True,
    motion_prediction=False,
    motion_prediction_ref_update=False,
    runtime_tracker=dict(output_threshold=0.2, score_threshold=0.4, record_threshold=0.4, max_age_since_update=7),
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
    batch_size=1,
    num_workers=4,
    dataset=dict(num_frames_per_sample=num_frames_per_sample, forecasting=True),
)
lr = 1e-4
optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.01),
    paramwise_cfg=dict(custom_keys=dict(img_backbone=dict(lr_mult=0.1), img_neck=dict(lr_mult=0.2))),
)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.33333333, by_epoch=False, begin=0, end=300),
    dict(type='CosineAnnealingLR', begin=0, T_max=num_epochs, end=num_epochs, by_epoch=True, eta_min_ratio=1e-4, convert_to_iter_based=True),
]
train_cfg = dict(by_epoch=True, max_epochs=num_epochs, val_interval=2)
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=2, max_keep_ckpts=3, save_best='Maritime/AMOTA', rule='greater'),
)
load_from = 'work_dirs/tpami_full_suite/train/fusion_cross_attn_coupled_f1/best_stage1.pth'
