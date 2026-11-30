"""LCOD variant of LoadSeaUp: keyed by sample_idx, sourced from the
per-frame water plane (``plane_normal`` / ``plane_offset``) that the LCOD
converter stores in the infos.

The maritime ``LoadSeaUp`` parses ``points4/<seq>/<ns>.bin`` paths into a
(seq, timestamp) key; LCOD frames live at
``lcod_format/<split>/velodyne/lcod_<sec>_<ms>.bin`` and their ``sample_idx``
is the unique key. Everything else (augmentation-following rotation of the
up vector, the valid flags, the heave side-channel) is identical, so this
subclasses it and only changes the table layout and the key derivation.

The npz tables are written by ``tools/create_lcod_sea_up.py``:
- sea up npz: ``key`` (str), ``up`` / ``up_causal`` (float [N, 3]; both hold
  the plane-derived up, LCOD has a flat lake surface) and ``valid``;
- sea heave npz: ``key``, ``heave`` (zeros) and ``heave_valid`` (all False --
  a lake has no swell; the Kalman level filter simply falls back to its
  prior).
"""
import os
import warnings

import numpy as np

from mmdet3d.registry import TRANSFORMS
from .sea_up import LoadSeaUp


@TRANSFORMS.register_module()
class LoadSeaUpLCOD(LoadSeaUp):
    """LoadSeaUp with LCOD keys. See module docstring."""

    def _load(self):
        d = np.load(self.lookup, allow_pickle=False)
        up = d[self.up_key].astype(np.float64)
        valid = d['valid'].astype(bool)
        self._table = {
            str(k): (up[i], bool(valid[i]))
            for i, k in enumerate(d['key'])
        }
        self._heave = {}
        if self.heave_lookup and not os.path.exists(self.heave_lookup):
            warnings.warn(f'{self.heave_lookup} not found: every frame gets '
                          'sea_heave_valid=False')
        elif self.heave_lookup:
            hv = np.load(self.heave_lookup, allow_pickle=False)
            self._heave = {
                str(k): (float(h), bool(v))
                for k, h, v in zip(hv['key'], hv['heave'], hv['heave_valid'])
            }

    def transform(self, results: dict) -> dict:
        if self._table is None:
            self._load()
        key = str(results.get('sample_idx', ''))
        up, valid = self._table.get(key, (None, False))
        if up is None:
            up, valid = np.array([0.0, 0.0, 1.0]), False
        aug = results.get('lidar_aug_matrix')
        rot = np.eye(2)
        if aug is not None:
            m = np.asarray(aug, dtype=np.float64)[:3, :3]
            up = m @ up
            rot = m[:2, :2] / m[2, 2]
        elif any(k in results for k in ('pcd_rotation', 'pcd_horizontal_flip',
                                        'pcd_vertical_flip')):
            raise RuntimeError(
                'LoadSeaUpLCOD needs lidar_aug_matrix (BEVFusion augmentation '
                'transforms) to follow the augmentation of the points')
        results['sea_up'] = (up / np.linalg.norm(up)).astype(np.float32)
        results['sea_up_valid'] = bool(valid)
        results['sea_up_rot'] = rot.astype(np.float32)
        heave, hvalid = self._heave.get(key, (0.0, False))
        results['sea_heave'] = float(heave)
        results['sea_heave_valid'] = bool(hvalid)
        return results
