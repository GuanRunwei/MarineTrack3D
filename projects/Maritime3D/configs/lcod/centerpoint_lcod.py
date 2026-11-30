"""CenterPoint (voxel) on LCOD, 9 classes -- GroupNorm backbone.

Same architecture recipe as gn_centerpoint_voxel01_maritime-bench.py (the
GroupNorm variant, which removed the BN train/eval gap on the maritime
benchmark): voxel 0.1 x 0.1 x 0.4 m, 8x sparse encoder, one task per class
so 0.5 m piles and 30 m ferries do not share a heatmap.

- range [-26, -120, -4] to [170, 60, 8], voxel 0.125 x 0.125 x 0.15 m ->
  1568x1440x80 grid, sparse shape [81, 1440, 1568], 196x180 BEV at 1.0 m.
  Voxel z is 0.15 m (z grid 80): the sparse encoder folds the last 4 z
  layers into the 512 BEV channels, so the z span must be 80 voxels as in
  the maritime grid. The BEV sides must be divisible by 4 for the
  stride-2 SECOND/SECONDFPN deconv (196x180 are; the 0.1 m grid's 245x225
  are not);
- 80 epochs, warmup + cosine at lr 1e-4 (the maritime 80e recipe);
- batch 2 per GPU (batch 4 over the maritime grid overflowed mmcv's int32
  sparse-conv indexing; the same applies here: 1960*1800*31*4 > 2^31 is
  close, so keep batch 2).
"""
_base_ = ['./_base_/lcod-9class.py']

custom_imports = dict(
    imports=['projects.Maritime3D.maritime3d', 'projects.BEVFusion.bevfusion'],
    allow_failed_imports=False)

point_cloud_range = [-26.0, -120.0, -4.0, 170.0, 60.0, 8.0]
voxel_size = [0.125, 0.125, 0.15]
grid_size = [1568, 1440, 80]
out_size_factor = 8
post_range = [-28.0, -122.0, -6.0, 172.0, 62.0, 10.0]
gn = dict(type='GN', num_groups=32, eps=1e-3)

model = dict(
    type='CenterPoint',
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        voxel=True,
        voxel_layer=dict(
            max_num_points=10,
            point_cloud_range=point_cloud_range,
            voxel_size=voxel_size,
            max_voxels=(90000, 120000))),
    pts_voxel_encoder=dict(type='HardSimpleVFE', num_features=4),
    pts_middle_encoder=dict(
        type='SparseEncoder',
        in_channels=4,
        sparse_shape=[81, 1440, 1568],
        output_channels=128,
        order=('conv', 'norm', 'act'),
        encoder_channels=((16, 16, 32), (32, 32, 64), (64, 64, 128), (128,
                                                                      128)),
        encoder_paddings=((0, 0, 1), (0, 0, 1), (0, 0, [0, 1, 1]), (0, 0)),
        block_type='basicblock'),
    pts_backbone=dict(
        type='SECOND',
        in_channels=512,
        out_channels=[128, 256],
        layer_nums=[5, 5],
        layer_strides=[1, 2],
        norm_cfg=gn,
        conv_cfg=dict(type='Conv2d', bias=False)),
    pts_neck=dict(
        type='SECONDFPN',
        in_channels=[128, 256],
        out_channels=[256, 256],
        upsample_strides=[1, 2],
        norm_cfg=gn,
        upsample_cfg=dict(type='deconv', bias=False),
        use_conv_for_no_stride=True),
    pts_bbox_head=dict(
        type='CenterHead',
        in_channels=sum([256, 256]),
        tasks=[
            dict(num_class=1, class_names=['motorboat']),
            dict(num_class=1, class_names=['sailboat']),
            dict(num_class=1, class_names=['sailboat_under_bare_poles']),
            dict(num_class=1, class_names=['stand-up-paddle']),
            dict(num_class=1, class_names=['catamaran']),
            dict(num_class=1, class_names=['ferry']),
            dict(num_class=1, class_names=['pedal_boat']),
            dict(num_class=1, class_names=['motor_vessel']),
            dict(num_class=1, class_names=['pile']),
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
            code_size=7),
        separate_head=dict(
            type='SeparateHead', init_bias=-2.19, final_kernel=3),
        loss_cls=dict(type='mmdet.GaussianFocalLoss', reduction='mean'),
        loss_bbox=dict(
            type='mmdet.L1Loss', reduction='mean', loss_weight=0.25),
        norm_bbox=True),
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
            code_weights=[1.0] * 8)),
    test_cfg=dict(
        pts=dict(
            post_center_limit_range=post_range,
            pc_range=point_cloud_range[:2],
            max_per_img=500,
            max_pool_nms=False,
            # motorboat, sailboat, sailboat_bare, sup, catamaran, ferry,
            # pedal_boat, motor_vessel, pile
            min_radius=[4, 4, 4, 1, 4, 12, 1, 8, 1],
            score_threshold=0.01,
            out_size_factor=out_size_factor,
            voxel_size=voxel_size[:2],
            nms_type='rotate',
            pre_max_size=1000,
            post_max_size=100,
            nms_thr=0.2)))

train_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=None),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(
        type='BEVFusionGlobalRotScaleTrans',
        scale_ratio_range=[0.95, 1.05],
        rot_range=[-0.78539816, 0.78539816],
        translation_std=[0.5, 0.5, 0.2]),
    dict(type='BEVFusionRandomFlip3D'),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='PointShuffle'),
    dict(
        type='Pack3DDetInputs',
        keys=['points', 'gt_bboxes_3d', 'gt_labels_3d'])
]
train_dataloader = dict(
    batch_size=2, num_workers=4, dataset=dict(pipeline=train_pipeline))

lr = 0.0001
epoch_num = 80
train_cfg = dict(by_epoch=True, max_epochs=epoch_num, val_interval=5)
val_cfg = dict()
test_cfg = dict()
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2))
param_scheduler = [
    dict(type='LinearLR', start_factor=0.33333333, by_epoch=False, begin=0,
         end=500),
    dict(type='CosineAnnealingLR', begin=0, T_max=epoch_num, end=epoch_num,
         by_epoch=True, eta_min_ratio=1e-4, convert_to_iter_based=True),
    dict(type='CosineAnnealingMomentum', eta_min=0.8947, begin=0,
         end=epoch_num * 0.4, by_epoch=True, convert_to_iter_based=True),
    dict(type='CosineAnnealingMomentum', eta_min=1, begin=epoch_num * 0.4,
         end=epoch_num, by_epoch=True, convert_to_iter_based=True),
]
auto_scale_lr = dict(enable=False, base_batch_size=16)

default_scope = 'mmdet3d'
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=3),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='Det3DVisualizationHook'))
env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))
log_processor = dict(
    type='LogProcessor',
    window_size=50,
    by_epoch=True,
    mean_pattern=r'(^|[._/])loss|^time$|^data_time$|^grad_norm$')
log_level = 'INFO'
load_from = None
resume = False
