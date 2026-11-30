"""HydroTrack3D (MariFusion-Track) LiDAR-only Stage-2 (3-frame joint detection, tracking, and forecasting, f3) on Maritime3D benchmark."""
_base_ = ['./gn_hydrotrack3d_f1_maritime-bench.py']

num_frames_per_sample = 3
num_epochs = 12

model = dict(
    batch_clip=False,
    tracking=True,
    train_backbone=True,
    if_update_ego=False,
    motion_prediction=True,
    motion_prediction_ref_update=True,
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

train_cfg = dict(by_epoch=True, max_epochs=num_epochs, val_interval=2)

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=2,
        max_keep_ckpts=3,
        save_best='Maritime/AMOTA',
        rule='greater',
    ),
)

load_from = 'work_dirs/bench_gn_jdt3d_f1/best_Maritime_mAP3D_epoch_10.pth'
find_unused_parameters = True
