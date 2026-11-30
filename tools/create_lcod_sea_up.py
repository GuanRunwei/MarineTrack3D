"""Build the sea-up / sea-heave lookup tables for MariFusion on LCOD.

Reads the LCOD infos pickles (which carry ``plane_normal`` / ``plane_offset``
per frame, the water plane in the LiDAR frame with ``n @ p + offset == 0``)
and writes two npz files consumed by ``LoadSeaUpLCOD``:

- ``lcod_sea_up.npz``: ``key`` (sample_idx, str), ``up`` and ``up_causal``
  ([N, 3], identical: the plane normal, flipped to point up), ``valid``;
- ``lcod_sea_heave.npz``: ``key``, ``heave`` zeros, ``heave_valid`` all
  False (no swell on the lake; the Kalman level filter uses its prior).

Example:
    python tools/create_lcod_sea_up.py \
        --infos data/lake_constance/lcod_infos_train.pkl \
                data/lake_constance/lcod_infos_val.pkl \
                data/lake_constance/lcod_infos_test.pkl \
        --out data/lake_constance/lcod_sea_up.npz \
        --heave-out data/lake_constance/lcod_sea_heave.npz
"""
import argparse
import pickle

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--infos', nargs='+', required=True,
                    help='lcod_infos_*.pkl files to merge into the tables')
    ap.add_argument('--out', required=True, help='sea-up npz path')
    ap.add_argument('--heave-out', required=True, help='sea-heave npz path')
    args = ap.parse_args()

    keys, ups, valids = [], [], []
    for path in args.infos:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        infos = data['data_list'] if isinstance(data, dict) else data
        for info in infos:
            n = np.asarray(info['plane_normal'], dtype=np.float64)
            if not np.all(np.isfinite(n)) or np.linalg.norm(n) < 1e-6:
                keys.append(str(info['sample_idx']))
                ups.append(np.array([0.0, 0.0, 1.0]))
                valids.append(False)
                continue
            n = n / np.linalg.norm(n)
            up = n if n[2] > 0 else -n
            keys.append(str(info['sample_idx']))
            ups.append(up)
            valids.append(True)

    keys = np.array(keys)
    up = np.stack(ups).astype(np.float32)
    valid = np.array(valids, dtype=bool)
    np.savez(args.out, key=keys, up=up, up_causal=up, valid=valid)
    np.savez(args.heave_out, key=keys, heave=np.zeros(len(keys)),
             heave_valid=np.zeros(len(keys), dtype=bool))
    print(f'{args.out}: {len(keys)} frames, {int(valid.sum())} valid')
    print(f'{args.heave_out}: {len(keys)} frames (heave invalid everywhere)')


if __name__ == '__main__':
    main()
