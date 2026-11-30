'''Hydro-Track3D-LC Stage-2 Component Ablation: w/o Surge-Sway Hydrodynamic Future Decoupling.'''
_base_ = ['../gn_hydrotrack3d_lc_f3_v2_maritime-bench.py']
num_epochs = 4
model = dict(
    train_backbone=False,
    freeze_lidar_base=True,
    spatial_temporal_reason=dict(type='HydroSpatialTemporalReasoner', history_reasoning=True, future_reasoning=True, fut_len=8, enable_hydro_decouple=False, enable_heading_rectify=True),
)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.33333333, by_epoch=False, begin=0, end=300),
    dict(type='CosineAnnealingLR', begin=0, T_max=num_epochs, end=num_epochs, by_epoch=True, eta_min_ratio=1e-4, convert_to_iter_based=True),
]
train_cfg = dict(by_epoch=True, max_epochs=num_epochs, val_interval=2)
load_from = 'work_dirs/bench_gn_hydrotrack3d_lc_f1_v2/best_stage1.pth'
