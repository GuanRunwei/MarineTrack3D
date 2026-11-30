'''ROW-Fusion w/o Evidential Gating (simple content gate w/o Dirichlet uncertainty & FoV mask) - Stage-1 (f1, 10 epochs).'''
_base_ = ['../gn_hydrotrack3d_lc_f1_v2_maritime-bench.py']
num_epochs = 4
model = dict(
    enable_vwa_ha=True,
    esif_cfg=dict(fusion_mode='row', use_waterline_cut=True, use_evidential_gate=False, use_ray_orthogonal=True, use_image=True, num_levels=2, cls_calib_scale=2.0, use_fov_cam_reg=True, drop_all=0.25, drop_single=0.10),
)
train_dataloader = dict(batch_size=1, num_workers=4)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.33333333, by_epoch=False, begin=0, end=300),
    dict(type='CosineAnnealingLR', begin=0, T_max=num_epochs, end=num_epochs, by_epoch=True, eta_min_ratio=1e-4, convert_to_iter_based=True),
]
train_cfg = dict(by_epoch=True, max_epochs=num_epochs, val_interval=2)
