"""Hydro-Track3D V3 (TPAMI End-to-End SOTA): ROWFusionCenterPoint + Surge-Sway Reasoner + ISR Prior.

Stage-1 (Section IV-C): GroupNorm SECOND + SECONDFPN + ResNet-50/FPN + CenterHead +
  ROWFusionRefineHead (warmstarted from converged Stage-1 `cp_rowfusion/best_stage1.pth`).
Stage-2 (Section IV-D & IV-E): End-to-end 3-frame SurgeSwayQueryReasoner (ego-aligned temporal
  cross-attention + zero-init quality/box residual + Eq. 4 Surge-Sway L_f=8 future forecasting)
  + Inertial-Sea Reference Prior (Gyro-RANSAC + Scale-Adaptive Query Gating + HydroOnlineQueryTracker).
"""
custom_imports = dict(
    imports=[
        'projects.Maritime3D.maritime3d',
        'projects.BEVFusion.bevfusion',
        'projects.JDT3D.tracking_plugin',
        'projects.PETR.petr',
    ],
    allow_failed_imports=False,
)

point_cloud_range = [-160.0, -160.0, -8.0, 160.0, 160.0, 24.0]
voxel_size = [0.1, 0.1, 0.4]
grid_size = [3200, 3200, 80]
out_size_factor = 8
post_range = [-180.0, -180.0, -10.0, 180.0, 180.0, 30.0]
image_size = [640, 2048]

class_names = ['boat', 'buoy', 'sailboat', 'ship', 'yacht']
num_classes = 5
dataset_type = 'MaritimeTrackingDataset'
data_root = 'dataset/'
input_modality = dict(use_lidar=True, use_camera=True)
backend_args = None
gn = dict(type='GN', num_groups=32, eps=1e-3)

model = dict(
    type='HydroTrack3DV3',
    freeze_stage1=True,
    freeze_lidar_stage1=True,
    max_queries_per_frame=128,
    hist_len=3,
    fut_len=8,
    num_classes=num_classes,
    embed_dims=256,
    if_update_ego=True,
    scale_assoc_factor=0.35,
    enable_heading_rectify=True,
    enable_hydro_decouple=True,
    test_corrupt=None,
    hydro_lifecycle_cfg=dict(
        high_thr=0.25,
        low_thr=0.10,
        birth_thr=0.25,
        init_high_thr=0.25,
        min_hits=1,
        max_coast_out=0,
        score_out_blend=0.0,
        birth_score_scale=1.0,
        box_ema=0.80,
        gate_mult=1.6,
    ),
    data_preprocessor=dict(
        type='TrackDataPreprocessor',
        voxel=True,
        voxel_layer=dict(
            max_num_points=10,
            point_cloud_range=point_cloud_range,
            voxel_size=voxel_size,
            max_voxels=(90000, 120000),
        ),
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32,
    ),
    img_backbone=dict(
        type='mmdet.ResNet',
        depth=50,
        num_stages=3,
        strides=(1, 2, 2),
        dilations=(1, 1, 1),
        out_indices=(1, 2),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50'),
    ),
    img_neck=dict(
        type='mmdet.FPN',
        in_channels=[512, 1024],
        out_channels=256,
        num_outs=2,
    ),
    pts_voxel_encoder=dict(type='HardSimpleVFE', num_features=4),
    pts_middle_encoder=dict(
        type='SparseEncoder',
        in_channels=4,
        sparse_shape=[81, 3200, 3200],
        output_channels=128,
        order=('conv', 'norm', 'act'),
        encoder_channels=((16, 16, 32), (32, 32, 64), (64, 64, 128), (128, 128)),
        encoder_paddings=((0, 0, 1), (0, 0, 1), (0, 0, [0, 1, 1]), (0, 0)),
        block_type='basicblock',
    ),
    pts_backbone=dict(
        type='SECOND',
        in_channels=512,
        out_channels=[128, 256],
        layer_nums=[5, 5],
        layer_strides=[1, 2],
        norm_cfg=gn,
        conv_cfg=dict(type='Conv2d', bias=False),
    ),
    pts_neck=dict(
        type='SECONDFPN',
        in_channels=[128, 256],
        out_channels=[256, 256],
        upsample_strides=[1, 2],
        norm_cfg=gn,
        upsample_cfg=dict(type='deconv', bias=False),
        use_conv_for_no_stride=True,
    ),
    pts_bbox_head=dict(
        type='CenterHead',
        in_channels=512,
        tasks=[
            dict(num_class=1, class_names=['boat']),
            dict(num_class=1, class_names=['buoy']),
            dict(num_class=1, class_names=['sailboat']),
            dict(num_class=1, class_names=['ship']),
            dict(num_class=1, class_names=['yacht']),
        ],
        common_heads=dict(reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2)),
        share_conv_channel=64,
        bbox_coder=dict(
            type='CenterPointBBoxCoder',
            pc_range=point_cloud_range[:2],
            post_center_range=post_range,
            max_num=500,
            score_threshold=0.01,
            out_size_factor=out_size_factor,
            voxel_size=voxel_size[:2],
            code_size=7,
        ),
        separate_head=dict(type='SeparateHead', init_bias=-2.19, final_kernel=3),
        loss_cls=dict(type='mmdet.GaussianFocalLoss', reduction='mean'),
        loss_bbox=dict(type='mmdet.L1Loss', reduction='mean', loss_weight=0.25),
        norm_bbox=True,
    ),
    refine_head=dict(
        type='ROWFusionRefineHead',
        num_classes=num_classes,
        bev_channels=512,
        img_channels=256,
        hidden=256,
        pc_range=point_cloud_range,
        use_image=True,
        num_levels=2,
        grid=4,
        widen=0.2,
        waterline_margin=2.0,
        drop_all=0.25,
        drop_single=0.1,
        pos_iou=0.25,
        max_train_props=128,
        gt_jitter=True,
        score_alpha=0.5,
    ),
    train_cfg=dict(
        pts=dict(
            grid_size=grid_size,
            voxel_size=voxel_size,
            point_cloud_range=point_cloud_range,
            out_size_factor=out_size_factor,
            dense_reg=1,
            gaussian_overlap=0.1,
            max_objs=500,
            min_radius=2,
            code_weights=[1.0] * 8,
        )
    ),
    test_cfg=dict(
        pts=dict(
            post_center_limit_range=post_range,
            pc_range=point_cloud_range[:2],
            max_per_img=500,
            max_pool_nms=False,
            min_radius=[4, 1, 4, 12, 4],
            score_threshold=0.01,
            out_size_factor=out_size_factor,
            voxel_size=voxel_size[:2],
            nms_type='rotate',
            pre_max_size=1000,
            post_max_size=100,
            nms_thr=0.2,
        )
    ),
)

train_pipeline = [
    dict(
        type='BEVLoadMultiViewImageFromFiles',
        to_float32=True,
        color_type='color',
        num_views=2,
        backend_args=backend_args,
    ),
    dict(
        type='mmdet3d.LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args,
    ),
    dict(
        type='mmdet3d.TrackLoadAnnotations3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_forecasting=True,
    ),
    dict(
        type='ImageAug3D',
        final_dim=image_size,
        resize_lim=[1.0, 1.0],
        bot_pct_lim=[0.15, 0.19],
        rot_lim=[0.0, 0.0],
        rand_flip=False,
        is_train=True,
    ),
    dict(type='mmdet3d.TrackObjectNameFilter', classes=class_names),
    dict(type='mmdet3d.PointShuffle'),
]

train_pipeline_multiframe = [
    dict(
        type='mmdet3d.SeqBEVFusionGlobalRotScaleTrans',
        scale_ratio_range=[0.95, 1.05],
        rot_range=[-0.78539816, 0.78539816],
        translation_std=0.5,
    ),
    dict(type='mmdet3d.SeqBEVFusionRandomFlip3D'),
    dict(type='mmdet3d.SeqPointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(
        type='mmdet3d.SeqTrackInstanceRangeFilter',
        point_cloud_range=point_cloud_range,
    ),
    dict(
        type='mmdet3d.Pack3DTrackInputs',
        keys=[
            'img',
            'points',
            'gt_bboxes_3d',
            'gt_labels_3d',
            'instance_inds',
            'gt_forecasting_locs',
            'gt_forecasting_masks',
            'gt_forecasting_types',
        ],
        meta_keys=[
            'cam2img',
            'ori_cam2img',
            'lidar2cam',
            'lidar2img',
            'cam2lidar',
            'ori_lidar2img',
            'img_aug_matrix',
            'box_type_3d',
            'sample_idx',
            'lidar_path',
            'lidar2global',
            'img_path',
            'transformation_3d_flow',
            'pcd_rotation',
            'pcd_scale_factor',
            'pcd_trans',
            'lidar_aug_matrix',
            'num_pts_feats',
            'timestamp',
            'pad_shape',
            'scene_token',
        ],
    ),
]

test_pipeline = [
    dict(
        type='BEVLoadMultiViewImageFromFiles',
        to_float32=True,
        color_type='color',
        num_views=2,
        backend_args=backend_args,
    ),
    dict(
        type='mmdet3d.LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args,
    ),
    dict(
        type='ImageAug3D',
        final_dim=image_size,
        resize_lim=[1.0, 1.0],
        bot_pct_lim=[0.17, 0.17],
        rot_lim=[0.0, 0.0],
        rand_flip=False,
        is_train=False,
    ),
    dict(
        type='mmdet3d.PointsRangeFilter',
        point_cloud_range=point_cloud_range,
    ),
]

test_pipeline_multiframe = [
    dict(
        type='mmdet3d.Pack3DTrackInputs',
        keys=['img', 'points'],
        meta_keys=[
            'cam2img',
            'ori_cam2img',
            'lidar2cam',
            'lidar2img',
            'cam2lidar',
            'ori_lidar2img',
            'img_aug_matrix',
            'box_type_3d',
            'sample_idx',
            'lidar_path',
            'img_path',
            'num_pts_feats',
            'timestamp',
            'lidar2global',
            'pad_shape',
            'scene_token',
        ],
    ),
]

train_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        num_frames_per_sample=3,
        forecasting=True,
        data_root=data_root,
        ann_file='infos/detection/maritime_infos_train.pkl',
        pipeline=train_pipeline,
        pipeline_multiframe=train_pipeline_multiframe,
        modality=input_modality,
        test_mode=False,
        box_type_3d='LiDAR',
        filter_empty_gt=True,
        backend_args=backend_args,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='TrackSampler3D'),
    dataset=dict(
        type=dataset_type,
        num_frames_per_sample=1,
        data_root=data_root,
        ann_file='infos/detection/maritime_infos_val.pkl',
        pipeline=test_pipeline,
        pipeline_multiframe=test_pipeline_multiframe,
        modality=input_modality,
        test_mode=True,
        box_type_3d='LiDAR',
        filter_empty_gt=False,
        backend_args=backend_args,
    ),
)

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='TrackSampler3D'),
    dataset=dict(
        type=dataset_type,
        num_frames_per_sample=1,
        data_root=data_root,
        ann_file='infos/detection/maritime_infos_test.pkl',
        pipeline=test_pipeline,
        pipeline_multiframe=test_pipeline_multiframe,
        modality=input_modality,
        test_mode=True,
        box_type_3d='LiDAR',
        filter_empty_gt=False,
        backend_args=backend_args,
    ),
)

val_evaluator = dict(
    type='MaritimeTrackingMetric',
    ann_file=data_root + 'infos/detection/maritime_infos_val.pkl',
    pcd_limit_range=point_cloud_range,
    iou_thresholds=dict(boat=0.5, buoy=0.25, sailboat=0.5, ship=0.5, yacht=0.5),
)
test_evaluator = dict(
    type='MaritimeTrackingMetric',
    ann_file=data_root + 'infos/detection/maritime_infos_test.pkl',
    pcd_limit_range=point_cloud_range,
    iou_thresholds=dict(boat=0.5, buoy=0.25, sailboat=0.5, ship=0.5, yacht=0.5),
)

num_epochs = 4
lr = 2e-4
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2),
)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.33333333, by_epoch=False, begin=0, end=500),
    dict(
        type='CosineAnnealingLR',
        begin=0,
        T_max=num_epochs,
        end=num_epochs,
        by_epoch=True,
        eta_min_ratio=1e-4,
        convert_to_iter_based=True,
    ),
]

train_cfg = dict(by_epoch=True, max_epochs=num_epochs, val_interval=2)
val_cfg = dict()
test_cfg = dict()

default_scope = 'mmdet3d'
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=200),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=2,
        max_keep_ckpts=3,
        save_best='Maritime/AMOTA',
        rule='greater',
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='Det3DVisualizationHook'),
)

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl', timeout=10800),
)
log_processor = dict(
    type='LogProcessor',
    window_size=50,
    by_epoch=True,
    mean_pattern=r'(^|[._/])loss|^time$|^data_time$|^grad_norm$',
)
log_level = 'INFO'
load_from = 'work_dirs/tpami_full_suite/train/cp_rowfusion/best_stage1.pth'
resume = False
model_wrapper_cfg = dict(
    type='MMDistributedDataParallel',
    find_unused_parameters=True,
)
