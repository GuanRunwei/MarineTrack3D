"""Auto-generated convergence extension config (+6 epochs) from gn_hydrotrack3d_f3_maritime-bench.py."""
_base_ = ['./gn_hydrotrack3d_f3_maritime-bench.py']

num_epochs = 6
lr = 2.5e-05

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
        max_keep_ckpts=3,
        save_best='Maritime/AMOTA',
        rule='greater',
    ),
)

load_from = 'work_dirs/bench_gn_hydrotrack3d_f3/best_Maritime_AMOTA_epoch_8.pth'
resume = False
