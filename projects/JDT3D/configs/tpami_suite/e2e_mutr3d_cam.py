'''MUTR3D (CVPRW 2022, Camera-Only E2E 3D Tracking): Cam3DTracker + PETRCamTrackingHead, query propagation w/o Past-Future.'''
_base_ = ['../../../Maritime3D/configs/gn_jdt3d_lc_f3_maritime-bench.py']

point_cloud_range = [-160.0, -160.0, -8.0, 160.0, 160.0, 24.0]
position_range = [-180.0, -180.0, -10.0, 180.0, 180.0, 30.0]
class_names = ['boat', 'buoy', 'sailboat', 'ship', 'yacht']
num_classes = 5
num_query = 100
num_epochs = 4
maritime_code_weights = [0.00625, 0.00625, 1.0, 1.0, 0.0625, 1.0, 1.0, 1.0, 0.2, 0.2]

input_modality = dict(use_lidar=False, use_camera=True)
backend_args = None

ida_aug_conf = dict(
    H=1080,
    W=2048,
    resize_lim=(0.390625, 0.43),
    final_dim=(416, 800),
    bot_pct_lim=(0.0, 0.0),
    rot_lim=(0.0, 0.0),
    rand_flip=False,
)

model = dict(
    _delete_=True,
    type='Cam3DTracker',
    data_preprocessor=dict(
        type='TrackDataPreprocessor',
        mean=[103.530, 116.280, 123.675],
        std=[57.375, 57.120, 58.395],
        bgr_to_rgb=False,
        pad_size_divisor=32,
    ),
    use_grid_mask=True,
    num_classes=num_classes,
    num_query=num_query,
    tracking=True,
    train_backbone=True,
    if_update_ego=True,
    motion_prediction=False,
    motion_prediction_ref_update=False,
    pc_range=point_cloud_range,
    position_range=position_range,
    img_backbone=dict(
        type='mmdet.ResNet',
        depth=50,
        num_stages=4,
        out_indices=(2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN2d', requires_grad=False),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50'),
    ),
    img_neck=dict(type='CPFPN', in_channels=[1024, 2048], out_channels=256, num_outs=2),
    pts_bbox_head=dict(
        type='PETRCamTrackingHead',
        num_classes=num_classes,
        in_channels=256,
        num_query=num_query,
        LID=True,
        with_position=True,
        with_multiview=True,
        position_range=position_range,
        normedlinear=False,
        code_size=10,
        code_weights=maritime_code_weights,
        transformer=dict(
            type='PETRTrackingTransformer',
            decoder=dict(
                type='PETRTransformerDecoder',
                return_intermediate=True,
                num_layers=6,
                transformerlayers=dict(
                    type='PETRTransformerDecoderLayer',
                    with_cp=False,
                    attn_cfgs=[
                        dict(type='MultiheadAttention', embed_dims=256, num_heads=8, attn_drop=0.1, dropout_layer=dict(type='Dropout', drop_prob=0.1)),
                        dict(type='PETRMultiheadAttention', embed_dims=256, num_heads=8, attn_drop=0.1, dropout_layer=dict(type='Dropout', drop_prob=0.1)),
                    ],
                    feedforward_channels=2048,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm', 'ffn', 'norm'),
                ),
            ),
        ),
        bbox_coder=dict(
            type='TrackNMSFreeCoder',
            post_center_range=[-180.0, -180.0, -10.0, 180.0, 180.0, 30.0],
            pc_range=point_cloud_range,
            max_num=100,
            num_classes=num_classes,
        ),
        positional_encoding=dict(type='SinePositionalEncoding3D', num_feats=128, normalize=True),
        loss_cls=dict(type='mmdet.FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=2.0),
        loss_bbox=dict(type='mmdet.L1Loss', loss_weight=0.25),
        loss_iou=dict(type='mmdet.GIoULoss', loss_weight=0.0),
    ),
    runtime_tracker=dict(output_threshold=0.1, score_threshold=0.3, record_threshold=0.3, max_age_since_update=7),
    spatial_temporal_reason=dict(
        history_reasoning=False,
        future_reasoning=False,
        hist_len=3,
        fut_len=8,
        num_classes=num_classes,
        pc_range=point_cloud_range,
    ),
    loss=dict(
        type='TrackingLossCombo',
        num_classes=num_classes,
        interm_loss=True,
        code_weights=maritime_code_weights,
        loc_refine_code_weights=maritime_code_weights,
        loss_cls=dict(type='mmdet.FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=2.0),
        loss_bbox=dict(type='mmdet.L1Loss', loss_weight=0.25),
        loss_iou=dict(type='mmdet.GIoULoss', loss_weight=0.0),
        loss_prediction=dict(type='mmdet.L1Loss', loss_weight=0.5),
        assigner=dict(
            type='HungarianAssigner3D',
            cls_cost=dict(type='FocalLossCost', weight=2.0),
            reg_cost=dict(type='NormalizedBBox3DL1Cost', weight=0.25, pc_range=point_cloud_range),
            iou_cost=dict(type='IoUCost', weight=0.0),
            pc_range=point_cloud_range,
        ),
    ),
)

train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True, num_views=2, backend_args=backend_args),
    dict(type='mmdet3d.TrackLoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_forecasting=True),
    dict(type='mmdet3d.TrackObjectNameFilter', classes=class_names),
]

train_pipeline_multiframe = [
    dict(type='mmdet3d.SeqTrackCamResizeCropFlipImage', data_aug_conf=ida_aug_conf, training=True),
    dict(type='mmdet3d.SeqTrackInstanceRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='mmdet3d.SeqTrackObjectAzimuthFilter', azimuth_range=[-35.0, 24.0]),
    dict(
        type='mmdet3d.Pack3DTrackInputs',
        keys=[
            'img',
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
            'box_type_3d',
            'sample_idx',
            'lidar_path',
            'lidar2global',
            'img_path',
            'timestamp',
            'pad_shape',
            'scene_token',
        ],
    ),
]

test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True, num_views=2, backend_args=backend_args),
]

test_pipeline_multiframe = [
    dict(type='mmdet3d.SeqTrackCamResizeCropFlipImage', data_aug_conf=ida_aug_conf, training=False),
    dict(
        type='mmdet3d.Pack3DTrackInputs',
        keys=['img'],
        meta_keys=[
            'cam2img',
            'ori_cam2img',
            'lidar2cam',
            'lidar2img',
            'cam2lidar',
            'box_type_3d',
            'sample_idx',
            'lidar_path',
            'img_path',
            'timestamp',
            'lidar2global',
            'pad_shape',
            'scene_token',
        ],
    ),
]

train_dataloader = dict(
    dataset=dict(
        pipeline=train_pipeline,
        pipeline_multiframe=train_pipeline_multiframe,
        modality=input_modality,
    ),
)

val_dataloader = dict(
    dataset=dict(
        pipeline=test_pipeline,
        pipeline_multiframe=test_pipeline_multiframe,
        modality=input_modality,
    ),
)

test_dataloader = dict(
    dataset=dict(
        pipeline=test_pipeline,
        pipeline_multiframe=test_pipeline_multiframe,
        modality=input_modality,
    ),
)

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=1e-4, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2),
    paramwise_cfg=dict(custom_keys=dict(img_backbone=dict(lr_mult=0.1))),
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
load_from = 'work_dirs/bench_petr_60e/epoch_60_cam3d.pth'
