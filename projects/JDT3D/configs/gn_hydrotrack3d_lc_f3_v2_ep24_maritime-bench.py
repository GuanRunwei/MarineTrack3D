"""HydroTrack3D (MariFusion-Track) Camera+LiDAR Stage-2 V2 Continuation (+8 epochs -> 24 epochs total).

Continues from `work_dirs/bench_gn_hydrotrack3d_lc_f3_v2/epoch_16.pth` (44.51% Test mAP3D)
with a warm 2.5e-5 cosine schedule for 8 additional epochs (global epochs 17-24) to match the
full 24-epoch training budget while preserving `bench_gn_hydrotrack3d_lc_f3_v2/` intact.
"""
_base_ = ['./gn_hydrotrack3d_lc_f3_v2_maritime-bench.py']

num_epochs = 8
lr = 2.5e-5

optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.01),
)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.5, by_epoch=False, begin=0, end=200),
    dict(
        type='CosineAnnealingLR',
        begin=0,
        T_max=num_epochs,
        end=num_epochs,
        by_epoch=True,
        eta_min_ratio=1e-3,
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

load_from = 'work_dirs/bench_gn_hydrotrack3d_lc_f3_v2/epoch_16.pth'
resume = False
find_unused_parameters = True
