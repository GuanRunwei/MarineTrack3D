"""PETR (camera-only) baseline on the 5-class maritime3d benchmark (60 epochs + early stopping).

Stands in for BEVFormer/DETR3D as a query-based multi-view camera-only 3D detector:
3D queries attending to multi-view image features with 3D position embeddings, no LiDAR.

Trained on the official 5-class Maritime3D benchmark split (`maritime-3d-5class-bench.py`)
for up to 60 epochs with validation every 2 epochs, best checkpoint selection, and
early stopping on `Maritime/mAPdist`.
"""
custom_imports = dict(
    imports=['projects.Maritime3D.maritime3d', 'projects.PETR.petr'],
    allow_failed_imports=False)

_base_ = ['./_base_/maritime-3d-5class-bench.py']

point_cloud_range = [-160.0, -160.0, -8.0, 160.0, 160.0, 24.0]
class_names = ['boat', 'buoy', 'sailboat', 'ship', 'yacht']
num_classes = 5
# PETR normalises 3D positions by this range, so it has to be a little wider
# than the annotated volume
position_range = [-180.0, -180.0, -10.0, 180.0, 180.0, 30.0]

# union of the two camera frusta, in degrees from the vessel heading
camera_azimuth_range = [-35.0, 24.0]

input_modality = dict(use_lidar=False, use_camera=True)
data_prefix = dict(pts='', CAM_FRONT_LEFT='', CAM_FRONT_RIGHT='')

# 2048 * 0.390625 = 800 exactly, so no horizontal crop at test time; 1080 * that
# is 421, of which the top 5 rows (sky) are dropped to reach a 416 height
# rand_flip=False so single-view image horizontal flip does not desynchronize
# with 3D box coordinates / roll angle.
ida_aug_conf = {
    'resize_lim': (0.390625, 0.43),
    'final_dim': (416, 800),
    'bot_pct_lim': (0.0, 0.0),
    'rot_lim': (0.0, 0.0),
    'H': 1080,
    'W': 2048,
    'rand_flip': False,
}

model = dict(
    type='PETR',
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        mean=[103.530, 116.280, 123.675],
        std=[57.375, 57.120, 58.395],
        bgr_to_rgb=False,
        pad_size_divisor=32),
    use_grid_mask=True,
    img_backbone=dict(
        type='mmdet.ResNet',
        depth=50,
        num_stages=4,
        out_indices=(2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN2d', requires_grad=False),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(
            type='Pretrained', checkpoint='torchvision://resnet50')),
    img_neck=dict(
        type='CPFPN', in_channels=[1024, 2048], out_channels=256, num_outs=2),
    pts_bbox_head=dict(
        type='PETRHead',
        num_classes=num_classes,
        in_channels=256,
        num_query=100,
        LID=True,
        with_position=True,
        with_multiview=True,
        position_range=position_range,
        normedlinear=False,
        # 10 = cx, cy, log dx, log dy, cz, log dz, sin yaw, cos yaw, pitch, roll
        # (decodes via denormalize_bbox to 9-DoF [x, y, z, dx, dy, dz, yaw, pitch, roll])
        code_size=10,
        code_weights=[
            1 / 160, 1 / 160, 1.0, 1.0, 1 / 16, 1.0, 1.0, 1.0, 1.0, 1.0
        ],
        transformer=dict(
            type='PETRTransformer',
            decoder=dict(
                type='PETRTransformerDecoder',
                return_intermediate=True,
                num_layers=6,
                transformerlayers=dict(
                    type='PETRTransformerDecoderLayer',
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            attn_drop=0.1,
                            dropout_layer=dict(type='Dropout', drop_prob=0.1)),
                        dict(
                            type='PETRMultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            attn_drop=0.1,
                            dropout_layer=dict(type='Dropout', drop_prob=0.1)),
                    ],
                    feedforward_channels=2048,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                     'ffn', 'norm')),
            )),
        bbox_coder=dict(
            type='NMSFreeCoder',
            post_center_range=[-180.0, -180.0, -10.0, 180.0, 180.0, 30.0],
            pc_range=point_cloud_range,
            max_num=100,
            num_classes=num_classes),
        positional_encoding=dict(
            type='SinePositionalEncoding3D', num_feats=128, normalize=True),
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
            grid_size=[1024, 1024, 1],
            voxel_size=[0.3125, 0.3125, 32.0],
            point_cloud_range=point_cloud_range,
            out_size_factor=4,
            assigner=dict(
                type='HungarianAssigner3D',
                cls_cost=dict(type='FocalLossCost', weight=2.0),
                reg_cost=dict(
                    type='NormalizedBBox3DL1Cost',
                    weight=0.25,
                    pc_range=point_cloud_range),
                iou_cost=dict(type='IoUCost', weight=0.0),
                pc_range=point_cloud_range))))

train_pipeline = [
    dict(
        type='LoadMultiViewImageFromFiles',
        to_float32=True,
        num_views=2,
        backend_args=None),
    dict(
        type='LoadAnnotations3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_attr_label=False),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectAzimuthFilter', azimuth_range=camera_azimuth_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(
        type='ResizeCropFlipImage', data_aug_conf=ida_aug_conf, training=True),
    dict(
        type='MaritimeGlobalRotScaleTransImage',
        rot_range=[-0.3925, 0.3925],
        translation_std=[0, 0, 0],
        scale_ratio_range=[0.95, 1.05],
        training=True),
    dict(
        type='Pack3DDetInputs', keys=['img', 'gt_bboxes_3d', 'gt_labels_3d'])
]

test_pipeline = [
    dict(
        type='LoadMultiViewImageFromFiles',
        to_float32=True,
        num_views=2,
        backend_args=None),
    dict(
        type='ResizeCropFlipImage', data_aug_conf=ida_aug_conf,
        training=False),
    dict(type='Pack3DDetInputs', keys=['img'])
]

_ds = dict(
    modality=input_modality,
    data_prefix=data_prefix,
    default_cam_key='CAM_FRONT_LEFT',
    box_type_3d='Maritime',
    box_3d_dof=9)

train_dataloader = dict(
    batch_size=2,
    dataset=dict(pipeline=train_pipeline, **_ds))
val_dataloader = dict(
    dataset=dict(pipeline=test_pipeline, **_ds))
test_dataloader = dict(
    dataset=dict(pipeline=test_pipeline, **_ds))

val_evaluator = dict(
    type='MaritimeMetric', pcd_limit_range=point_cloud_range)
test_evaluator = val_evaluator

lr = 0.0002
epoch_num = 60
train_cfg = dict(by_epoch=True, max_epochs=epoch_num, val_interval=2)
val_cfg = dict()
test_cfg = dict()

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={'img_backbone': dict(lr_mult=0.1)}),
    clip_grad=dict(max_norm=35, norm_type=2))

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.33333333,
        by_epoch=False,
        begin=0,
        end=500),
    dict(
        type='CosineAnnealingLR',
        begin=0,
        T_max=epoch_num,
        end=epoch_num,
        by_epoch=True,
        eta_min_ratio=1e-3,
        convert_to_iter_based=True),
]

randomness = dict(seed=1, deterministic=False, diff_rank_seed=False)
default_scope = 'mmdet3d'
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=2,
        max_keep_ckpts=3,
        save_best='Maritime/mAPdist',
        rule='greater'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='Det3DVisualizationHook'))

custom_hooks = [
    dict(
        type='EarlyStoppingHook',
        monitor='Maritime/mAPdist',
        rule='greater',
        min_delta=0.0005,
        patience=10,
        strict=False)
]

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False
