'''JDT3D-LC (ECCV 2024, Dense BEV LSS) trained WITH Gyro-RANSAC Ego-Motion Compensation (if_update_ego=True).'''
_base_ = ['../../../Maritime3D/configs/gn_jdt3d_lc_f3_maritime-bench.py']
num_epochs = 6
model = dict(if_update_ego=True)
train_cfg = dict(by_epoch=True, max_epochs=num_epochs, val_interval=2)
load_from = 'work_dirs/bench_gn_jdt3d_lc_f1/best_stage1.pth'
