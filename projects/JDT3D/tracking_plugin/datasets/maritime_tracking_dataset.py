# -*- coding: utf-8 -*-
import copy
from os import path as osp
from typing import Callable, Dict, List, Optional, Union
import numpy as np

from mmengine.dataset import Compose
from mmdet3d.datasets.det3d_dataset import Det3DDataset
from mmdet3d.registry import DATASETS
from mmdet3d.structures import LiDARInstance3DBoxes


@DATASETS.register_module()
class MaritimeTrackingDataset(Det3DDataset):
    """Maritime3D multi-frame tracking & forecasting dataset for JDT3D & HydroTrack3D.

    Supports RANSAC + IMU gyroscope ego-pose (`lidar2global`) either embedded directly
    in `maritime_infos_{train,val,test}.pkl` or loaded from `ego_poses_ransac_imu.npz`.
    """

    METAINFO = {
        "classes": ("boat", "buoy", "sailboat", "ship", "yacht"),
    }

    def __init__(
        self,
        data_root: str,
        ann_file: str,
        pipeline: List[Union[dict, Callable]] = [],
        pipeline_multiframe: List[Union[dict, Callable]] = None,
        num_frames_per_sample: int = 1,
        forecasting: bool = True,
        forecasting_length: int = 13,
        ratio: int = 1,
        box_type_3d: str = "LiDAR",
        modality: dict = dict(use_camera=False, use_lidar=True),
        filter_empty_gt: bool = True,
        test_mode: bool = False,
        ego_pose_file: Optional[str] = "infos/detection/ego_poses_ransac_imu.npz",
        **kwargs,
    ) -> None:
        self.num_frames_per_sample = num_frames_per_sample
        self.forecasting = forecasting
        self.forecasting_length = forecasting_length
        self.ratio = ratio
        self.pipeline_multiframe = (
            Compose(pipeline_multiframe) if pipeline_multiframe is not None else None
        )
        self.scene_tokens = []
        self.indices_per_scene = {}
        self.num_frames_per_scene = {}

        # Load fallback RANSAC+IMU ego-pose lookup table if available
        self._ego_by_tok: Dict[str, np.ndarray] = {}
        self._ego_by_ts: Dict[int, np.ndarray] = {}
        if ego_pose_file is not None:
            ego_path = (
                ego_pose_file
                if osp.isabs(ego_pose_file)
                else osp.join(data_root, ego_pose_file)
            )
            if osp.exists(ego_path):
                try:
                    z = np.load(ego_path, allow_pickle=True)
                    for k, m in zip(z["tokens"], z["lidar2global"]):
                        self._ego_by_tok[str(k)] = m.astype(np.float32)
                    if "timestamps" in z and "ts_lidar2global" in z:
                        for ts, m in zip(z["timestamps"], z["ts_lidar2global"]):
                            self._ego_by_ts[int(ts)] = m.astype(np.float32)
                except Exception:
                    pass

        if modality.get("use_camera", False):
            default_prefix = dict(
                pts="",
                CAM_FRONT_LEFT="",
                CAM_FRONT_RIGHT="",
            )
        else:
            default_prefix = dict(pts="")
        data_prefix = kwargs.pop("data_prefix", default_prefix)
        kwargs.pop("serialize_data", None)
        kwargs.pop("use_valid_flag", None)

        super().__init__(
            data_root=data_root,
            ann_file=ann_file,
            modality=modality,
            data_prefix=data_prefix,
            pipeline=pipeline,
            box_type_3d=box_type_3d,
            filter_empty_gt=filter_empty_gt,
            test_mode=test_mode,
            serialize_data=False,
            **kwargs,
        )

    def __len__(self) -> int:
        if not self.test_mode:
            return super().__len__() // self.ratio
        return super().__len__()

    def parse_data_info(self, info: dict) -> dict:
        raw_ts = info["timestamp"]
        ts_ns = int(raw_ts)
        info["timestamp_ns"] = ts_ns
        info["timestamp"] = float(raw_ts) * 1e-9 if raw_ts > 1e12 else float(raw_ts)

        tok = str(info.get("token", ""))
        if "lidar2global" in info and info["lidar2global"] is not None:
            info["lidar2global"] = np.asarray(info["lidar2global"], dtype=np.float32)
        elif tok in self._ego_by_tok:
            info["lidar2global"] = self._ego_by_tok[tok].copy()
        elif ts_ns in self._ego_by_ts:
            info["lidar2global"] = self._ego_by_ts[ts_ns].copy()
        else:
            info["lidar2global"] = np.eye(4, dtype=np.float32)

        info = super().parse_data_info(info)
        info["lidar_path"] = info["lidar_points"]["lidar_path"]

        if self.modality.get("use_camera", False) and "images" in info:
            cam2img, lidar2cam, lidar2img, cam2lidar = [], [], [], []
            for cam_key, cam_info in info["images"].items():
                if (
                    "img_path" in cam_info
                    and not osp.isabs(cam_info["img_path"])
                    and not cam_info["img_path"].startswith(self.data_root)
                ):
                    cam_info["img_path"] = osp.join(self.data_root, cam_info["img_path"])
                c2i = np.eye(4, dtype=np.float32)
                raw_c2i = np.asarray(cam_info["cam2img"], dtype=np.float32)
                c2i[: raw_c2i.shape[0], : raw_c2i.shape[1]] = raw_c2i
                l2c = np.asarray(cam_info["lidar2cam"], dtype=np.float32)
                l2i = c2i @ l2c
                c2l = np.linalg.inv(l2c).astype(np.float32)
                cam2img.append(c2i)
                lidar2cam.append(l2c)
                lidar2img.append(l2i)
                cam2lidar.append(c2l)
            info["cam2img"] = cam2img
            info["lidar2cam"] = lidar2cam
            info["lidar2img"] = lidar2img
            info["cam2lidar"] = cam2lidar
        return info

    def load_data_list(self) -> List[dict]:
        data_list = super().load_data_list()

        scene_frames = {}
        for info in data_list:
            st = info.get("scene_token", "default_scene")
            scene_frames.setdefault(st, []).append(info)
        for st in scene_frames:
            scene_frames[st].sort(key=lambda x: x["timestamp"])

        ordered_list = []
        for st in sorted(scene_frames.keys()):
            ordered_list.extend(scene_frames[st])

        self.scene_tokens = []
        self.indices_per_scene = {}
        self.num_frames_per_scene = {}
        for idx, info in enumerate(ordered_list):
            info["sample_idx"] = idx
            st = info["scene_token"]
            self.scene_tokens.append(st)
            self.indices_per_scene.setdefault(st, []).append(idx)
            self.num_frames_per_scene[st] = self.num_frames_per_scene.get(st, 0) + 1

        token_to_id = {}
        next_uid = 0

        for st, frames in scene_frames.items():
            num_f = len(frames)
            frame_tok_box = []
            for f_idx, finfo in enumerate(frames):
                tmap = {}
                for inst in finfo.get("instances", []):
                    tok = inst.get("instance_token", "")
                    if not tok:
                        tok = f"anon_{st}_{f_idx}_{next_uid}"
                        inst["instance_token"] = tok
                    if tok not in token_to_id:
                        token_to_id[tok] = next_uid
                        next_uid += 1
                    inst["instance_inds"] = token_to_id[tok]
                    inst["bbox_3d_isvalid"] = True
                    if 0 <= int(inst["bbox_label_3d"]) < len(self.num_ins_per_cat):
                        self.num_ins_per_cat[int(inst["bbox_label_3d"])] += 1
                    tmap[tok] = np.asarray(inst["bbox_3d"], dtype=np.float32)[:7]
                frame_tok_box.append(tmap)

            for f_idx, finfo in enumerate(frames):
                ts_curr = finfo["timestamp"]
                for inst in finfo.get("instances", []):
                    tok = inst["instance_token"]
                    box = frame_tok_box[f_idx][tok]

                    vx, vy = 0.0, 0.0
                    if f_idx + 1 < num_f and tok in frame_tok_box[f_idx + 1]:
                        dt = frames[f_idx + 1]["timestamp"] - ts_curr
                        if 0.01 < dt < 5.0:
                            nbox = frame_tok_box[f_idx + 1][tok]
                            vx = float(np.clip((nbox[0] - box[0]) / dt, -30.0, 30.0))
                            vy = float(np.clip((nbox[1] - box[1]) / dt, -30.0, 30.0))
                    elif f_idx - 1 >= 0 and tok in frame_tok_box[f_idx - 1]:
                        dt = ts_curr - frames[f_idx - 1]["timestamp"]
                        if 0.01 < dt < 5.0:
                            pbox = frame_tok_box[f_idx - 1][tok]
                            vx = float(np.clip((box[0] - pbox[0]) / dt, -30.0, 30.0))
                            vy = float(np.clip((box[1] - pbox[1]) / dt, -30.0, 30.0))
                    inst["velocity"] = [vx, vy]

                    locs = np.zeros((self.forecasting_length, 3), dtype=np.float32)
                    masks = np.zeros((self.forecasting_length,), dtype=np.float32)
                    types = np.full(
                        (self.forecasting_length,),
                        int(inst["bbox_label_3d"]),
                        dtype=np.int64,
                    )
                    last_loc = np.array(
                        [box[0], box[1], box[2] + 0.5 * box[5]], dtype=np.float32
                    )
                    still_present = True
                    for k in range(self.forecasting_length):
                        if k == 0:
                            locs[k] = last_loc
                            masks[k] = 1.0
                        elif (
                            still_present
                            and (f_idx + k < num_f)
                            and (tok in frame_tok_box[f_idx + k])
                        ):
                            fbox = frame_tok_box[f_idx + k][tok]
                            last_loc = np.array(
                                [fbox[0], fbox[1], fbox[2] + 0.5 * fbox[5]],
                                dtype=np.float32,
                            )
                            locs[k] = last_loc
                            masks[k] = 1.0
                        else:
                            still_present = False
                            locs[k] = last_loc
                            masks[k] = 0.0
                    inst["forecasting_locs"] = locs
                    inst["forecasting_masks"] = masks
                    inst["forecasting_types"] = types

                finfo["ann_info"] = self.parse_ann_info(finfo)
                if self.test_mode and self.load_eval_anns:
                    finfo["eval_ann_info"] = finfo["ann_info"]

        return ordered_list

    def parse_ann_info(self, info: dict) -> dict:
        instances = [
            inst
            for inst in info.get("instances", [])
            if inst.get("bbox_label_3d", -1) >= 0 and inst.get("bbox_3d_isvalid", True)
        ]
        if len(instances) == 0:
            gt_bboxes_3d = LiDARInstance3DBoxes(
                np.zeros((0, 9), dtype=np.float32),
                box_dim=9,
                origin=(0.5, 0.5, 0.0),
            )
            return dict(
                gt_bboxes_3d=gt_bboxes_3d,
                gt_labels_3d=np.zeros((0,), dtype=np.int64),
                instance_inds=np.zeros((0,), dtype=np.int64),
                forecasting_locs=np.zeros(
                    (0, self.forecasting_length, 3), dtype=np.float32
                ),
                forecasting_masks=np.zeros(
                    (0, self.forecasting_length), dtype=np.float32
                ),
                forecasting_types=np.zeros(
                    (0, self.forecasting_length), dtype=np.int64
                ),
            )

        bboxes, labels, inst_inds, f_locs, f_masks, f_types = [], [], [], [], [], []
        for inst in instances:
            b7 = np.asarray(inst["bbox_3d"], dtype=np.float32)[:7]
            vel = np.asarray(inst.get("velocity", [0.0, 0.0]), dtype=np.float32)[:2]
            bboxes.append(np.concatenate([b7, vel], axis=0))
            labels.append(int(inst["bbox_label_3d"]))
            inst_inds.append(int(inst.get("instance_inds", 0)))
            f_locs.append(
                inst.get(
                    "forecasting_locs",
                    np.zeros((self.forecasting_length, 3), dtype=np.float32),
                )
            )
            f_masks.append(
                inst.get(
                    "forecasting_masks",
                    np.zeros((self.forecasting_length,), dtype=np.float32),
                )
            )
            f_types.append(
                inst.get(
                    "forecasting_types",
                    np.zeros((self.forecasting_length,), dtype=np.int64),
                )
            )

        gt_bboxes_3d = LiDARInstance3DBoxes(
            np.stack(bboxes, axis=0).astype(np.float32),
            box_dim=9,
            origin=(0.5, 0.5, 0.0),
        )
        return dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=np.array(labels, dtype=np.int64),
            instance_inds=np.array(inst_inds, dtype=np.int64),
            forecasting_locs=np.stack(f_locs, axis=0).astype(np.float32),
            forecasting_masks=np.stack(f_masks, axis=0).astype(np.float32),
            forecasting_types=np.stack(f_types, axis=0).astype(np.int64),
        )

    def _prepare_data_single(self, index: int) -> Union[dict, None]:
        ori_input_dict = self.get_data_info(index)
        input_dict = copy.deepcopy(ori_input_dict)
        input_dict["box_type_3d"] = self.box_type_3d
        input_dict["box_mode_3d"] = self.box_mode_3d

        if not self.test_mode and self.filter_empty_gt:
            if len(input_dict["ann_info"]["gt_labels_3d"]) == 0:
                return None

        example = self.pipeline(input_dict)
        if not self.test_mode and self.filter_empty_gt:
            if example is None or len(example["gt_bboxes_3d"]) == 0:
                return None
        return example

    def generate_track_data_indexes(self, index: int) -> List[int]:
        index_list = [
            max(0, i)
            for i in range(index - self.num_frames_per_sample + 1, index + 1)
        ]
        scene_tokens = [self.scene_tokens[i] for i in index_list]
        tgt_scene_token, earliest_index = scene_tokens[-1], index_list[-1]
        for i in range(self.num_frames_per_sample)[::-1]:
            if scene_tokens[i] == tgt_scene_token:
                earliest_index = index_list[i]
            elif self.test_mode:
                index_list = index_list[i + 1 :]
                break
            else:
                index_list[i] = earliest_index
        return index_list

    def prepare_data(self, index: int) -> Union[dict, None]:
        input_dict = self._prepare_data_single(index)
        if input_dict is None:
            return None
        ann_info = input_dict["ann_info"]
        if (
            not self.test_mode
            and self.filter_empty_gt
            and len(ann_info["gt_labels_3d"]) == 0
        ):
            return None
        scene_token = input_dict["scene_token"]
        data_queue = [input_dict]

        index_list = self.generate_track_data_indexes(index)[::-1]
        for i in index_list[1:]:
            data_info_i = self._prepare_data_single(i)
            if data_info_i is None or data_info_i["scene_token"] != scene_token:
                return None
            if (
                not self.test_mode
                and self.filter_empty_gt
                and len(data_info_i["ann_info"]["gt_labels_3d"]) == 0
            ):
                return None
            data_queue.append(data_info_i)

        data_queue = data_queue[::-1]
        if self.pipeline_multiframe is not None:
            return self.pipeline_multiframe(data_queue)
        return data_queue

    def get_num_scenes(self) -> int:
        return len(self.num_frames_per_scene)

    def get_scene_token(self, index: int) -> str:
        return self.scene_tokens[index]

    def get_all_scene_tokens(self) -> List[str]:
        return sorted(list(set(self.scene_tokens)))
