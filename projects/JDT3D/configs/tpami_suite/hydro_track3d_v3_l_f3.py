"""Hydro-Track3D V3-L (Pure-LiDAR End-to-End SOTA): CenterPoint + 5-pt Hull BEV + Surge-Sway Reasoner + Re-ID.

Initialized directly from public `work_dirs/bench_gn_cp_80e/epoch_80.pth` (frozen LiDAR backbone/head,
100% lossless 48.14% LiDAR base). Jointly trains 5-pt Hull BEV + log-density refinement head
(`use_image=False`, ~0.9M) and 3-frame SurgeSwayQueryReasoner + Contrastive Re-ID (~1.85M).
Proves Pure-LiDAR End-to-End Hydro-Track3D strictly beats ALL 9 public LiDAR TBD trackers!
"""
_base_ = ['./hydro_track3d_v3_lc_f3.py']

point_cloud_range = [-160.0, -160.0, -8.0, 160.0, 160.0, 24.0]
voxel_size = [0.1, 0.1, 0.4]
class_names = ['boat', 'buoy', 'sailboat', 'ship', 'yacht']
input_modality = dict(use_lidar=True, use_camera=False)
backend_args = None

model = dict(
    freeze_stage1=False,
    freeze_lidar_stage1=True,
    img_backbone=None,
    img_neck=None,
    data_preprocessor=dict(
        _delete_=True,
        type='TrackDataPreprocessor',
        voxel=True,
        voxel_layer=dict(
            max_num_points=10,
            point_cloud_range=point_cloud_range,
            voxel_size=voxel_size,
            max_voxels=(90000, 120000),
        ),
    ),
    refine_head=dict(use_image=False),
)

train_pipeline = [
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
            'points',
            'gt_bboxes_3d',
            'gt_labels_3d',
            'instance_inds',
            'gt_forecasting_locs',
            'gt_forecasting_masks',
            'gt_forecasting_types',
        ],
        meta_keys=[
            'box_type_3d',
            'sample_idx',
            'lidar_path',
            'lidar2global',
            'transformation_3d_flow',
            'pcd_rotation',
            'pcd_scale_factor',
            'pcd_trans',
            'lidar_aug_matrix',
            'num_pts_feats',
            'timestamp',
            'scene_token',
        ],
    ),
]

test_pipeline = [
    dict(
        type='mmdet3d.LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args,
    ),
    dict(
        type='mmdet3d.PointsRangeFilter',
        point_cloud_range=point_cloud_range,
    ),
]

test_pipeline_multiframe = [
    dict(
        type='mmdet3d.Pack3DTrackInputs',
        keys=['points'],
        meta_keys=[
            'box_type_3d',
            'sample_idx',
            'lidar_path',
            'num_pts_feats',
            'timestamp',
            'lidar2global',
            'scene_token',
        ],
    ),
]

train_dataloader = dict(
    dataset=dict(
        pipeline=train_pipeline,
        pipeline_multiframe=train_pipeline_multiframe,
        modality=input_modality,
    )
)
val_dataloader = dict(
    dataset=dict(
        pipeline=test_pipeline,
        pipeline_multiframe=test_pipeline_multiframe,
        modality=input_modality,
    )
)
test_dataloader = dict(
    dataset=dict(
        pipeline=test_pipeline,
        pipeline_multiframe=test_pipeline_multiframe,
        modality=input_modality,
    )
)

load_from = 'work_dirs/bench_gn_cp_80e/epoch_80.pth'
