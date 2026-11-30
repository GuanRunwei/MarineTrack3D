# Copyright (c) OpenMMLab. All rights reserved.
from typing import Callable, List, Union

import numpy as np

from mmdet3d.datasets.kitti_dataset import KittiDataset
from mmdet3d.registry import DATASETS


@DATASETS.register_module()
class LCODDataset(KittiDataset):
    """Lake Constance Obstacle Detection (LCOD) dataset.

    Data is produced by ``tools/dataset_converters/lcod_converter.py`` into a
    KITTI-style layout under ``data/lake_constance/lcod_format`` plus
    ``lcod_infos_{train,val,test}.pkl``. Boxes in the infos are stored in the
    rectified left-camera frame as ``[x, y, z, w, h, l, ry]``: the LCOD
    devkit constructs boxes with ``w`` along the x axis and ``l`` along the
    z axis, so in mmdet3d CameraInstance3DBoxes terms (dx, dy, dz) =
    (w, h, l) -- note this differs from KITTI's (l, h, w). They are
    converted to LiDAR coordinates by
    :class:`KittiDataset` via ``lidar2cam`` (``R0_rect`` is the identity).
    Each info additionally carries ``plane_normal`` / ``plane_offset``: the
    water surface in the LiDAR frame with ``normal @ p + offset == 0``, for
    sea-surface supervision.

    Args:
        data_root (str): Dataset root, typically ``data/lake_constance``.
        ann_file (str): Annotation pkl relative to ``data_root``.
        pipeline (list): Processing pipeline.
        modality (dict): Which sensors to load. Defaults to LiDAR only.
        default_cam_key (str): Camera used by image-based branches.
        box_type_3d (str): Box coordinate system. Defaults to 'LiDAR'.
        filter_empty_gt (bool): Evaluation splits should set this to False.
        pcd_limit_range (list): Range used to filter predicted boxes. The
            default covers the sensor's working range on open water
            (x forward up to ~170 m, y left/right +-60 m observed).
    """

    METAINFO = {
        'classes': ('motorboat', 'sailboat', 'sailboat_under_bare_poles',
                    'stand-up-paddle', 'catamaran', 'ferry', 'pedal_boat',
                    'motor_vessel', 'pile'),
        'palette': [(255, 90, 0), (0, 120, 255), (0, 200, 120),
                    (255, 210, 0), (200, 0, 255), (0, 200, 255),
                    (160, 120, 60), (120, 60, 160), (200, 200, 200)],
    }

    def __init__(self,
                 data_root: str,
                 ann_file: str,
                 pipeline: List[Union[dict, Callable]] = [],
                 modality: dict = dict(use_lidar=True, use_camera=False),
                 default_cam_key: str = 'CAM2',
                 load_type: str = 'frame_based',
                 box_type_3d: str = 'LiDAR',
                 filter_empty_gt: bool = True,
                 test_mode: bool = False,
                 pcd_limit_range: List[float] = [
                     -25.0, -120.0, -4.0, 170.0, 60.0, 8.0
                 ],
                 **kwargs) -> None:
        super().__init__(
            data_root=data_root,
            ann_file=ann_file,
            pipeline=pipeline,
            modality=modality,
            default_cam_key=default_cam_key,
            load_type=load_type,
            box_type_3d=box_type_3d,
            filter_empty_gt=filter_empty_gt,
            test_mode=test_mode,
            pcd_limit_range=pcd_limit_range,
            **kwargs)

    def parse_data_info(self, info: dict) -> dict:
        # the converter stores the rectification matrix next to CAM2/CAM3 in
        # `images`; multi-view loaders (BEVLoadMultiViewImageFromFiles)
        # iterate over every entry and require an `img_path`, so drop it
        if 'images' in info:
            info['images'] = {
                k: v
                for k, v in info['images'].items()
                if isinstance(v, dict) and 'img_path' in v
            }
            # and it stores cam2img as 4x4; the multi-view loaders want 3x3.
            # A non-zero K[0, 3] on the right stereo camera encodes the
            # baseline (-fx * b); it only survives in that translation
            # column, so fold it into lidar2cam before cropping or the
            # camera rays coincide with the left camera's (CAM3 == CAM2).
            for img_info in info['images'].values():
                K = np.asarray(img_info.get('cam2img'))
                if K.shape == (4, 4):
                    if abs(K[0, 3]) > 1e-6:
                        baseline = -K[0, 3] / K[0, 0]
                        l2c = np.asarray(
                            img_info['lidar2cam'],
                            dtype=np.float64).copy()
                        l2c[:3, 3] += [-baseline, 0.0, 0.0]
                        img_info['lidar2cam'] = l2c
                    img_info['cam2img'] = np.array(K[:3, :3])
        return super().parse_data_info(info)
