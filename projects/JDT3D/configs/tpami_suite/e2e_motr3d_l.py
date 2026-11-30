'''MOTR3D / TrackFormer3D (LiDAR E2E): pure learnable object/track queries, no heatmap snapping, no Past/Future.'''
_base_ = ['../../../Maritime3D/configs/gn_jdt3d_f3_maritime-bench.py']
num_epochs = 6
model = dict(
    heatmap_query_init=False,
    if_update_ego=False,
    motion_prediction=False,
    motion_prediction_ref_update=False,
    spatial_temporal_reason=dict(history_reasoning=False, future_reasoning=False, fut_len=8),
)
train_cfg = dict(by_epoch=True, max_epochs=num_epochs, val_interval=2)
load_from = 'work_dirs/bench_gn_jdt3d_f1/best_Maritime_mAP3D_epoch_10.pth'
