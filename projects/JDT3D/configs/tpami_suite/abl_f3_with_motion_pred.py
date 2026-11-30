'''Hydro-Track3D-LC Stage-2 Component Ablation: Full Hydro-Track3D-LC V2 w/ Future Motion Ref Update.'''
_base_ = ['../gn_hydrotrack3d_lc_f3_v2_maritime-bench.py']
num_epochs = 4
model = dict(
    train_backbone=False,
    freeze_lidar_base=True,
    motion_prediction=True, motion_prediction_ref_update=True,
)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.33333333, by_epoch=False, begin=0, end=300),
    dict(type='CosineAnnealingLR', begin=0, T_max=num_epochs, end=num_epochs, by_epoch=True, eta_min_ratio=1e-4, convert_to_iter_based=True),
]
train_cfg = dict(by_epoch=True, max_epochs=num_epochs, val_interval=2)
load_from = 'work_dirs/bench_gn_hydrotrack3d_lc_f1_v2/best_stage1.pth'
