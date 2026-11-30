"""BEVFormer-tiny (camera-only, CAM2/CAM3 stereo pair) on LCOD, 9 classes.

Official BEVFormer v1.0 ported to mmengine/mmcv 2.x in projects/BEVFormer,
tiny recipe (3 encoder + 3 decoder layers, 256 queries, single feature
level), adapted from the nuScenes recipe to LCOD:

- images fed at the native 1920x1200 rectified resolution with NO geometric
  augmentation (only PhotoMetricDistortion3D): spatial cross attention
  projects BEV pillar reference points through the LCOD lidar2img metas, so
  any resize/crop in the pipeline would desynchronise the projection.
  LCODLoadMultiViewImageFromFiles supplies the per-view matrices from the
  LCOD infos;
- BEV grid 196x196 at 1 m over a symmetric pc_range xy = +-98 m, z [-4, 8]
  (LCOD convention): Lake Constance traffic fits inside a +-98 m square
  while keeping the detr3d_lcod input budget (batch 2 x 2 views);
- nuScenes-specific inputs get neutral defaults: can_bus = zeros(18) (so
  prev-BEV rotation/shift is identity), single-frame queues (video off,
  prev_bev=None), scene_token from sample_idx -- all filled in by
  BEVFormer._prepare_img_metas;
- 80 epochs (val every 5) at lr 2e-4 with the backbone at 0.1x, warm-started
  from the FCOS3D nuScenes-monocular checkpoint (checkpoints/fcos3d.pth) so
  the caffe-style ResNet101-DCN starts from a meaningful init, exactly like
  the detr3d_lcod baseline.
"""
_base_ = ['./_base_/lcod-9class.py']

custom_imports = dict(
    imports=['projects.BEVFormer', 'projects.Maritime3D.maritime3d'],
    allow_failed_imports=False)

point_cloud_range = [-98.0, -98.0, -4.0, 98.0, 98.0, 8.0]
voxel_size = [1.0, 1.0, 12.0]
num_classes = 9
input_modality = dict(use_lidar=False, use_camera=True)

img_norm_cfg = dict(
    mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], bgr_to_rgb=False)

_dim_ = 256
bev_h_ = 196
bev_w_ = 196

model = dict(
    type='BEVFormer',
    use_grid_mask=False,
    video_test_mode=False,
    data_preprocessor=dict(
        type='Det3DDataPreprocessor', **img_norm_cfg, pad_size_divisor=32),
    img_backbone=dict(
        type='mmdet.ResNet',
        depth=101,
        num_stages=4,
        out_indices=(1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN2d', requires_grad=False),
        norm_eval=True,
        style='caffe',
        dcn=dict(type='DCNv2', deform_groups=1, fallback_on_stride=False),
        stage_with_dcn=(False, False, True, True)),
    img_neck=dict(
        type='mmdet.FPN',
        in_channels=[512, 1024, 2048],
        out_channels=_dim_,
        start_level=2,
        num_outs=1),
    pts_bbox_head=dict(
        type='BEVFormerHead',
        bev_h=bev_h_,
        bev_w=bev_w_,
        num_query=256,
        num_classes=num_classes,
        in_channels=_dim_,
        sync_cls_avg_factor=True,
        with_box_refine=True,
        as_two_stage=False,
        transformer=dict(
            type='PerceptionTransformer',
            rotate_prev_bev=True,
            use_shift=True,
            use_can_bus=True,
            can_bus_norm=True,
            embed_dims=_dim_,
            num_cams=2,
            num_feature_levels=1,
            encoder=dict(
                type='BEVFormerEncoder',
                num_layers=3,
                pc_range=point_cloud_range,
                num_points_in_pillar=4,
                return_intermediate=False,
                transformerlayers=dict(
                    type='BEVFormerLayer',
                    attn_cfgs=[
                        dict(
                            type='TemporalSelfAttention',
                            embed_dims=_dim_,
                            num_levels=1),
                        dict(
                            type='SpatialCrossAttention',
                            pc_range=point_cloud_range,
                            num_cams=2,
                            deformable_attention=dict(
                                type='MSDeformableAttention3D',
                                embed_dims=_dim_,
                                num_points=8,
                                num_levels=1),
                            embed_dims=_dim_)
                    ],
                    feedforward_channels=512,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'cross_attn',
                                     'norm', 'ffn', 'norm'))),
            decoder=dict(
                type='DetectionTransformerDecoder',
                num_layers=3,
                return_intermediate=True,
                transformerlayers=dict(
                    type='DetrTransformerDecoderLayer',
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=_dim_,
                            num_heads=8,
                            dropout=0.1),
                        dict(
                            type='CustomMSDeformableAttention',
                            embed_dims=_dim_,
                            num_levels=1)
                    ],
                    feedforward_channels=512,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'cross_attn',
                                     'norm', 'ffn', 'norm')))),
        bbox_coder=dict(
            type='NMSFreeCoder',
            post_center_range=[-100.0, -100.0, -6.0, 100.0, 100.0, 10.0],
            pc_range=point_cloud_range,
            max_num=300,
            voxel_size=voxel_size,
            num_classes=num_classes),
        code_weights=[1.0] * 8 + [0.0, 0.0],
        code_size=10,
        positional_encoding=dict(
            type='mmdet.LearnedPositionalEncoding',
            num_feats=128,
            row_num_embed=bev_h_,
            col_num_embed=bev_w_),
        loss_cls=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='mmdet.L1Loss', loss_weight=0.25),
        loss_iou=dict(type='mmdet.GIoULoss', loss_weight=0.0)),
    train_cfg=dict(
        pts=dict(
            assigner=dict(
                type='HungarianAssigner3D',
                cls_cost=dict(type='FocalLossCost', weight=2.0),
                reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
                iou_cost=dict(type='IoUCost', weight=0.0),
                pc_range=point_cloud_range))))

meta_keys = [
    'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
    'box_type_3d', 'sample_idx', 'img_path', 'num_pts_feats', 'img_shape'
]
train_pipeline = [
    dict(
        type='LCODLoadMultiViewImageFromFiles',
        to_float32=True,
        color_type='color',
        backend_args=None),
    dict(
        type='LoadAnnotations3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_attr_label=False),
    dict(
        type='MultiViewWrapper',
        transforms=[dict(type='PhotoMetricDistortion3D')],
        # keep the loader's img_shape in the results: MultiViewWrapper's
        # collected_keys bookkeeping pops the key when it is not a list,
        # and BEVFormer's spatial cross attention needs it
        collected_keys=[]),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(
        type='Pack3DDetInputs',
        keys=['img', 'gt_bboxes_3d', 'gt_labels_3d'],
        meta_keys=meta_keys)
]
test_pipeline = [
    dict(
        type='LCODLoadMultiViewImageFromFiles',
        to_float32=True,
        color_type='color',
        backend_args=None),
    dict(
        type='Pack3DDetInputs', keys=['img'], meta_keys=meta_keys)
]
_mod = dict(modality=input_modality)
train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(pipeline=train_pipeline, **_mod))
val_dataloader = dict(dataset=dict(pipeline=test_pipeline, **_mod))
test_dataloader = dict(dataset=dict(pipeline=test_pipeline, **_mod))

# base evaluator filters prediction centres to its own forward-heavy range;
# point it at the BEVFormer square pc_range (+2 m padding, like detr3d)
val_evaluator = dict(
    pcd_limit_range=[-100.0, -100.0, -6.0, 100.0, 100.0, 10.0])
test_evaluator = dict(
    pcd_limit_range=[-100.0, -100.0, -6.0, 100.0, 100.0, 10.0])

lr = 0.0002
epoch_num = 80
train_cfg = dict(by_epoch=True, max_epochs=epoch_num, val_interval=5)
val_cfg = dict()
test_cfg = dict()
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={'img_backbone': dict(lr_mult=0.1)}),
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
load_from = 'checkpoints/fcos3d.pth'
resume = False
