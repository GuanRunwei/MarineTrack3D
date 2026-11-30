"""Shared dataset/eval settings for the LCOD (Lake Constance Obstacle
Detection) dataset, 9 classes.

Data comes from tools/dataset_converters/lcod_converter.py:
- data/lake_constance/lcod_format/{train,val,test}/{velodyne,calib,image_2,
  image_3,label_2}/ in a KITTI layout, rectified 1920x1200 stereo (CAM2 left,
  CAM3 right)
- data/lake_constance/lcod_infos_{train,val,test}.pkl with standard KITTI
  fields plus ``plane_normal`` / ``plane_offset`` (water surface in the LiDAR
  frame) and ``imu_orientation`` per frame.

Evaluation is KITTI R40 at IoU 0.5 via LCODMetric. The point cloud range is
forward-heavy: the sensor looks ahead (+x to 170 m) with an asymmetric
lateral FOV (left +60 m, right -120 m). x starts at -26 (not -25) so the
196 m span divides by 0.8 m BEV cells (245) and 0.4 m LSS grids exactly.
"""
custom_imports = dict(
    imports=['projects.Maritime3D.maritime3d'], allow_failed_imports=False)

dataset_type = 'LCODDataset'
data_root = 'data/lake_constance/'
class_names = [
    'motorboat', 'sailboat', 'sailboat_under_bare_poles', 'stand-up-paddle',
    'catamaran', 'ferry', 'pedal_boat', 'motor_vessel', 'pile'
]
metainfo = dict(
    classes=class_names,
    palette=[(255, 90, 0), (0, 120, 255), (0, 200, 120), (255, 210, 0),
             (200, 0, 255), (0, 200, 255), (160, 120, 60), (120, 60, 160),
             (200, 200, 200)])

point_cloud_range = [-26.0, -120.0, -4.0, 170.0, 60.0, 8.0]
input_modality = dict(use_lidar=True, use_camera=False)
backend_args = None

train_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='PointShuffle'),
    dict(
        type='Pack3DDetInputs',
        keys=['points', 'gt_bboxes_3d', 'gt_labels_3d'])
]
test_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='Pack3DDetInputs', keys=['points'])
]


common = dict(
    type=dataset_type,
    data_root=data_root,
    modality=input_modality,
    metainfo=metainfo,
    box_type_3d='LiDAR',
    default_cam_key='CAM2',
    backend_args=backend_args)

train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        **common,
        ann_file='lcod_infos_train.pkl',
        data_prefix=dict(
            pts='lcod_format/train/velodyne',
            CAM2='lcod_format/train/image_2',
            CAM3='lcod_format/train/image_3'),
        pipeline=train_pipeline,
        test_mode=False,
        filter_empty_gt=True))
val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        **common,
        ann_file='lcod_infos_val.pkl',
        data_prefix=dict(
            pts='lcod_format/val/velodyne',
            CAM2='lcod_format/val/image_2',
            CAM3='lcod_format/val/image_3'),
        pipeline=test_pipeline,
        test_mode=True,
        filter_empty_gt=False))
test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        **common,
        ann_file='lcod_infos_test.pkl',
        data_prefix=dict(
            pts='lcod_format/test/velodyne',
            CAM2='lcod_format/test/image_2',
            CAM3='lcod_format/test/image_3'),
        pipeline=test_pipeline,
        test_mode=True,
        filter_empty_gt=False))

val_evaluator = dict(
    type='LCODMetric',
    ann_file=data_root + 'lcod_infos_val.pkl',
    metric='bbox',
    iou_thr=0.5,
    pcd_limit_range=point_cloud_range,
    backend_args=backend_args)
test_evaluator = dict(
    type='LCODMetric',
    ann_file=data_root + 'lcod_infos_test.pkl',
    metric='bbox',
    iou_thr=0.5,
    pcd_limit_range=point_cloud_range,
    backend_args=backend_args)

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='Det3DLocalVisualizer', vis_backends=vis_backends, name='visualizer')
