"""HydroTrack3D (MariFusion-Track) Camera+LiDAR Stage-1 (lc_f1) on Maritime3D benchmark.

Integrates:
  - Module 1 (ST-SSF): Sparsity-Stabilized GroupNorm + BEV Point-Density + Kalman-SSR Sea-Surface Field
  - Module 2 (VWA-HAHead): Visible Waterline Anchor (VWA) + 9-Point Hull-Anisotropic Feature Aggregation
  - Module 3 (E-SIF): Reflection-Aware Horizon-Band Sparse Instance Fusion + Dirichlet Evidential Gating
                      (Strict No-Worse-Than-LiDAR Ray-Split Guarantee)
  - Module 4 (Hydro-STReasoner): Scale-Normalized VWA Hungarian Cost + HydroTrackingLossCombo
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
position_range = [-180.0, -180.0, -10.0, 180.0, 180.0, 30.0]
voxel_size = [0.1, 0.1, 0.4]
grid_size = [3200, 3200, 80]
out_size_factor = 8

class_names = ['boat', 'buoy', 'sailboat', 'ship', 'yacht']
num_classes = 5
num_query = 300

dataset_type = 'MaritimeTrackingDataset'
data_root = 'dataset/'
input_modality = dict(use_lidar=True, use_camera=True)
backend_args = None
gn = dict(type='GN', num_groups=32, eps=1e-3)

model = dict(
    type='HydroTrack3D',
    data_preprocessor=dict(
        type='TrackDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=False,
        pad_size_divisor=32,
    ),
    voxelize_cfg=dict(
        max_num_points=10,
        point_cloud_range=point_cloud_range,
        voxel_size=voxel_size,
        max_voxels=[120000, 160000],
    ),
    voxelize_reduce=True,
    feat_channels=512,
    hidden_channel=256,
    heatmap_query_init=True,
    heatmap_nms_kernel=3,
    batch_clip=False,
    tracking=False,
    train_backbone=False,
    use_grid_mask=True,
    if_update_ego=False,
    motion_prediction=False,
    motion_prediction_ref_update=False,
    num_query=num_query,
    num_classes=num_classes,
    pc_range=point_cloud_range,
    # HydroTrack3D Maritime Domain-Specific Modules
    enable_st_ssf=True,
    enable_vwa_ha=True,
    enable_esif=True,
    vwa_kappa=0.5,
    scale_assoc_factor=0.35,
    scale_assoc_min_r=1.6,
    scale_assoc_max_r=6.5,
    st_ssf_cfg=dict(
        top_m_obs=24,
        plane_scale=80.0,
        ridge_lambda=2.0,
        kalman_q=0.04,
        init_var=1.5,
        init_wave_len=36.0,
        init_wave_std=0.25,
        min_obs_score=0.15,
    ),
    vwa_ha_cfg=dict(
        vwa_kappa=0.5,
        delta_xy_scale=2.5,
    ),
    esif_cfg=dict(
        horizon_v_min=0.15,
        horizon_v_max=0.88,
        use_image=True,
    ),
    runtime_tracker=dict(
        output_threshold=0.1,
        score_threshold=0.4,
        record_threshold=0.4,
        max_age_since_update=7,
    ),
    spatial_temporal_reason=dict(
        type='HydroSpatialTemporalReasoner',
        history_reasoning=True,
        future_reasoning=True,
        hist_len=3,
        fut_len=8,
        num_classes=num_classes,
        pc_range=point_cloud_range,
        enable_hydro_decouple=True,
        enable_heading_rectify=True,
        heading_rectify_min_disp=0.8,
        heading_rectify_cos_thr=-0.35,
        buoy_drift_damping=0.15,
        vessel_sway_damping=0.25,
        hist_temporal_transformer=dict(
            type='TemporalTransformer',
            decoder=dict(
                type='PETRTransformerDecoder',
                return_intermediate=True,
                num_layers=2,
                transformerlayers=dict(
                    type='PETRTransformerDecoderLayer',
                    with_cp=False,
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1,
                        ),
                        dict(
                            type='PETRMultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1,
                        ),
                    ],
                    feedforward_channels=2048,
                    ffn_dropout=0.1,
                    operation_order=(
                        'self_attn',
                        'norm',
                        'cross_attn',
                        'norm',
                        'ffn',
                        'norm',
                    ),
                ),
            ),
        ),
        spatial_transformer=dict(
            type='TemporalTransformer',
            decoder=dict(
                type='PETRTransformerDecoder',
                return_intermediate=True,
                num_layers=2,
                transformerlayers=dict(
                    type='PETRTransformerDecoderLayer',
                    with_cp=False,
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1,
                        ),
                        dict(
                            type='PETRMultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1,
                        ),
                    ],
                    feedforward_channels=2048,
                    ffn_dropout=0.1,
                    operation_order=(
                        'self_attn',
                        'norm',
                        'cross_attn',
                        'norm',
                        'ffn',
                        'norm',
                    ),
                ),
            ),
        ),
        fut_temporal_transformer=dict(
            type='TemporalTransformer',
            decoder=dict(
                type='PETRTransformerDecoder',
                return_intermediate=True,
                num_layers=2,
                transformerlayers=dict(
                    type='PETRTransformerDecoderLayer',
                    with_cp=False,
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1,
                        ),
                        dict(
                            type='PETRMultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1,
                        ),
                    ],
                    feedforward_channels=2048,
                    ffn_dropout=0.1,
                    operation_order=(
                        'self_attn',
                        'norm',
                        'cross_attn',
                        'norm',
                        'ffn',
                        'norm',
                    ),
                ),
            ),
        ),
    ),
    img_backbone=dict(
        type='mmdet.SwinTransformer',
        embed_dims=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.2,
        patch_norm=True,
        out_indices=[1, 2, 3],
        with_cp=False,
        convert_weights=True,
    ),
    img_neck=dict(
        type='GeneralizedLSSFPN',
        in_channels=[192, 384, 768],
        out_channels=256,
        start_level=0,
        num_outs=3,
        norm_cfg=dict(type='BN2d', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        upsample_cfg=dict(mode='bilinear', align_corners=False),
    ),
    view_transform=dict(
        type='DepthLSSTransform',
        in_channels=256,
        out_channels=80,
        image_size=[320, 1024],
        feature_size=[40, 128],
        xbound=[-160.0, 160.0, 0.4],
        ybound=[-160.0, 160.0, 0.4],
        zbound=[-8.0, 24.0, 32.0],
        dbound=[1.0, 160.0, 1.0],
        downsample=2,
    ),
    fusion_layer=dict(
        type='ConvFuser',
        in_channels=[80, 512],
        out_channels=512,
    ),
    pts_voxel_encoder=dict(type='HardSimpleVFE', num_features=4),
    pts_middle_encoder=dict(
        type='BEVFusionSparseEncoder',
        in_channels=4,
        sparse_shape=grid_size,
        order=('conv', 'norm', 'act'),
        norm_cfg=dict(type='BN1d', eps=0.001, momentum=0.01),
        encoder_channels=((16, 16, 32), (32, 32, 64), (64, 64, 128), (128, 128)),
        encoder_paddings=((0, 0, 1), (0, 0, 1), (0, 0, (1, 1, 0)), (0, 0)),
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
        type='BEVFusionTrackingHead',
        num_classes=num_classes,
        in_channels=256,
        LID=True,
        with_position=True,
        with_multiview=True,
        position_range=position_range,
        normedlinear=False,
        num_pred=1,
        transformer=dict(
            type='PETRTrackingTransformer',
            decoder=dict(
                type='PETRTransformerDecoder',
                return_intermediate=True,
                num_layers=1,
                transformerlayers=dict(
                    type='PETRTransformerDecoderLayer',
                    with_cp=False,
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1,
                        ),
                        dict(
                            type='PETRMultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1,
                        ),
                    ],
                    feedforward_channels=2048,
                    ffn_dropout=0.1,
                    operation_order=(
                        'self_attn',
                        'norm',
                        'cross_attn',
                        'norm',
                        'ffn',
                        'norm',
                    ),
                ),
            ),
        ),
        bbox_coder=dict(
            type='TrackNMSFreeCoder',
            post_center_range=position_range,
            pc_range=point_cloud_range,
            max_num=150,
            voxel_size=voxel_size,
            score_threshold=0.0,
            num_classes=num_classes,
        ),
        positional_encoding=dict(
            type='mmdet.SinePositionalEncoding', num_feats=128, normalize=True
        ),
    ),
    test_cfg=dict(
        pts=None,
        grid_size=grid_size,
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
        out_size_factor=out_size_factor,
        dataset='maritime',
    ),
    loss=dict(
        type='HydroTrackingLossCombo',
        num_classes=num_classes,
        interm_loss=True,
        code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2],
        loss_sea_weight=0.15,
        loss_vwa_weight=0.20,
        loss_hydro_weight=0.15,
        vwa_kappa=0.5,
        plane_scale=80.0,
        loss_cls=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0,
        ),
        loss_bbox=dict(type='mmdet.L1Loss', loss_weight=0.25),
        loss_heatmap=dict(
            type='mmdet.GaussianFocalLoss', reduction='mean', loss_weight=1.0
        ),
        gaussian_overlap=0.1,
        min_gauss_radius=2,
        loss_iou=dict(type='mmdet.GIoULoss', loss_weight=0.0),
        loss_prediction=dict(type='mmdet.L1Loss', loss_weight=0.5),
        assigner=dict(
            type='HungarianAssigner3D',
            cls_cost=dict(type='FocalLossCost', weight=2.0),
            reg_cost=dict(
                type='ScaleNormalizedVWACost',
                weight=0.25,
                vwa_kappa=0.5,
                vwa_weight=0.35,
            ),
            iou_cost=dict(type='IoUCost', weight=0.0),
            iou_calculator=dict(type='BboxOverlaps3D', coordinate='lidar'),
            pc_range=point_cloud_range,
        ),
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
        final_dim=[320, 1024],
        resize_lim=[0.48, 0.52],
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
        scale_ratio_range=[0.9, 1.1],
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
        final_dim=[320, 1024],
        resize_lim=[0.5, 0.5],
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
        num_frames_per_sample=1,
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

num_epochs = 12
lr = 1e-4
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2),
    paramwise_cfg=dict(
        custom_keys=dict(
            pts_voxel_encoder=dict(lr_mult=0.1),
            pts_middle_encoder=dict(lr_mult=0.1),
            pts_backbone=dict(lr_mult=0.1),
            pts_neck=dict(lr_mult=0.1),
        )
    ),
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
    dict(
        type='CosineAnnealingMomentum',
        eta_min=0.8947,
        begin=0,
        end=int(num_epochs * 0.4),
        by_epoch=True,
        convert_to_iter_based=True,
    ),
    dict(
        type='CosineAnnealingMomentum',
        eta_min=1.0,
        begin=int(num_epochs * 0.4),
        end=num_epochs,
        by_epoch=True,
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
        save_best='Maritime/mAP3D',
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
load_from = 'work_dirs/jdt3d_gn_bevf_lc_warmstart.pth'
resume = False
find_unused_parameters = True
