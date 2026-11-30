"""PointPillars baseline for LCOD (9 classes).

Voxel size 0.175 x 0.18 m: the 196x180 m range yields a 1120x1000 BEV
grid (both divisible by the 8x backbone stride), small enough for dense
pillars while keeping sub-metre piles and stand-up paddles resolvable.

Anchor sizes and z centres are the per-class medians measured on the
1331-frame train split.
Small classes (stand-up-paddle, pedal_boat, pile) get the loose buoy-style
assigner thresholds so their anchors do not starve.

80 epochs on ~1300 train frames, lr 1e-3 with 500-iter warmup + one cosine
(the schedule that fixed the divergence of the two-phase recipe, see
pointpillars_maritime-3d-5class-v5.py).
"""
_base_ = ['./_base_/lcod-9class.py']

point_cloud_range = {{_base_.point_cloud_range}}
class_names = {{_base_.class_names}}
voxel_size = [0.175, 0.18, 12.0]
grid_size = [1120, 1000, 1]

model = dict(
    type='VoxelNet',
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        voxel=True,
        voxel_layer=dict(
            max_num_points=32,
            point_cloud_range=point_cloud_range,
            voxel_size=voxel_size,
            max_voxels=(48000, 64000))),
    voxel_encoder=dict(
        type='PillarFeatureNet',
        in_channels=4,
        feat_channels=[64],
        with_distance=False,
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range),
    middle_encoder=dict(
        type='PointPillarsScatter', in_channels=64, output_shape=grid_size[:2]),
    backbone=dict(
        type='SECOND',
        in_channels=64,
        layer_nums=[3, 5, 5],
        layer_strides=[2, 2, 2],
        out_channels=[64, 128, 256]),
    neck=dict(
        type='SECONDFPN',
        in_channels=[64, 128, 256],
        upsample_strides=[1, 2, 4],
        out_channels=[128, 128, 128]),
    bbox_head=dict(
        type='Anchor3DHead',
        num_classes=9,
        in_channels=384,
        feat_channels=384,
        use_direction_classifier=True,
        assign_per_class=True,
        anchor_generator=dict(
            type='AlignedAnchor3DRangeGenerator',
            # sizes are (dx, dy, dz) estimates per class; z is the expected
            # box centre height (waterline ~ -2 m below the LiDAR)
            # measured from the 1331-frame train split (median LiDAR-frame
            # box dims and centre z per class)
            ranges=[
                [-26.0, -120.0, 0.48, 170.0, 60.0, 0.48],   # motorboat
                [-26.0, -120.0, 2.25, 170.0, 60.0, 2.25],   # sailboat
                [-26.0, -120.0, 1.52, 170.0, 60.0, 1.52],   # sailboat_bare
                [-26.0, -120.0, 1.01, 170.0, 60.0, 1.01],   # stand-up-paddle
                [-26.0, -120.0, 1.84, 170.0, 60.0, 1.84],   # catamaran
                [-26.0, -120.0, 3.23, 170.0, 60.0, 3.23],   # ferry
                [-26.0, -120.0, 4.73, 170.0, 60.0, 4.73],   # pedal_boat
                [-26.0, -120.0, 2.10, 170.0, 60.0, 2.10],   # motor_vessel
                [-26.0, -120.0, 1.20, 170.0, 60.0, 1.20],   # pile
            ],
            sizes=[
                [2.76, 6.28, 2.30],     # motorboat
                [2.86, 8.95, 12.42],    # sailboat (mast)
                [3.87, 11.12, 14.14],   # sailboat_under_bare_poles
                [1.28, 3.51, 1.90],     # stand_up_paddle
                [8.25, 33.40, 9.40],    # catamaran
                [13.96, 70.48, 14.83],  # ferry
                [2.25, 4.73, 2.36],     # pedal_boat
                [5.29, 20.71, 5.87],    # motor_vessel
                [1.55, 1.00, 4.87],     # pile
            ],
            rotations=[0, 1.57],
            reshape_out=False),
        diff_rad_by_sin=True,
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
        loss_cls=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(
            type='mmdet.SmoothL1Loss', beta=1.0 / 9.0, loss_weight=2.0),
        loss_dir=dict(
            type='mmdet.CrossEntropyLoss', use_sigmoid=False,
            loss_weight=0.2)),
    train_cfg=dict(
        assigner=[
            dict(type='Max3DIoUAssigner',
                 iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                 pos_iou_thr=0.5, neg_iou_thr=0.35, min_pos_iou=0.35,
                 ignore_iof_thr=-1),   # motorboat
            dict(type='Max3DIoUAssigner',
                 iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                 pos_iou_thr=0.5, neg_iou_thr=0.35, min_pos_iou=0.35,
                 ignore_iof_thr=-1),   # sailboat
            dict(type='Max3DIoUAssigner',
                 iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                 pos_iou_thr=0.5, neg_iou_thr=0.35, min_pos_iou=0.35,
                 ignore_iof_thr=-1),   # sailboat_under_bare_poles
            # small classes: looser thresholds keep them from starving
            dict(type='Max3DIoUAssigner',
                 iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                 pos_iou_thr=0.35, neg_iou_thr=0.25, min_pos_iou=0.25,
                 ignore_iof_thr=-1),   # stand-up-paddle
            dict(type='Max3DIoUAssigner',
                 iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                 pos_iou_thr=0.5, neg_iou_thr=0.35, min_pos_iou=0.35,
                 ignore_iof_thr=-1),   # catamaran
            dict(type='Max3DIoUAssigner',
                 iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                 pos_iou_thr=0.5, neg_iou_thr=0.35, min_pos_iou=0.35,
                 ignore_iof_thr=-1),   # ferry
            dict(type='Max3DIoUAssigner',
                 iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                 pos_iou_thr=0.35, neg_iou_thr=0.25, min_pos_iou=0.25,
                 ignore_iof_thr=-1),   # pedal_boat
            dict(type='Max3DIoUAssigner',
                 iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                 pos_iou_thr=0.5, neg_iou_thr=0.35, min_pos_iou=0.35,
                 ignore_iof_thr=-1),   # motor_vessel
            dict(type='Max3DIoUAssigner',
                 iou_calculator=dict(type='mmdet3d.BboxOverlapsNearest3D'),
                 pos_iou_thr=0.35, neg_iou_thr=0.25, min_pos_iou=0.25,
                 ignore_iof_thr=-1),   # pile
        ],
        allowed_border=0,
        pos_weight=-1,
        debug=False),
    test_cfg=dict(
        use_rotate_nms=True,
        nms_across_levels=False,
        nms_thr=0.25,
        score_thr=0.1,
        min_bbox_size=0,
        nms_pre=1000,
        max_num=200))

lr = 0.001
epoch_num = 80
train_cfg = dict(by_epoch=True, max_epochs=epoch_num, val_interval=5)
val_cfg = dict()
test_cfg = dict()

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=lr, betas=(0.95, 0.99), weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2))

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        begin=0,
        end=500,
        by_epoch=False),
    dict(
        type='CosineAnnealingLR',
        T_max=epoch_num,
        eta_min=lr * 1e-4,
        begin=0,
        end=epoch_num,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingMomentum',
        T_max=epoch_num * 0.4,
        eta_min=0.85 / 0.95,
        begin=0,
        end=epoch_num * 0.4,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingMomentum',
        T_max=epoch_num * 0.6,
        eta_min=1,
        begin=epoch_num * 0.4,
        end=epoch_num,
        by_epoch=True,
        convert_to_iter_based=True),
]

default_scope = 'mmdet3d'
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=5, max_keep_ckpts=3),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='Det3DVisualizationHook'))
env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False
