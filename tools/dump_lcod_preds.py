#!/usr/bin/env python3
"""Dump per-frame 3D predictions for all 8 LCOD paradigm models on test & val.

Runs 8 workers in parallel across GPUs 0..7 (1 model per GPU) using
LCODMetric's pklfile_prefix so every model's predictions are converted to
the unified CameraInstance3DBoxes format and saved to:
    work_dirs/lcod_preds/<run>/<split>/pred_instances_3d.pkl
"""
import concurrent.futures
import os
import subprocess
import sys

from mmengine.config import Config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RUNS = [
    ('lcod_marifusion_s2', 'marifusion_lcod_stage2.py', 'epoch_6.pth'),
    ('lcod_marifusion_s1', 'marifusion_lcod_stage1.py', 'epoch_80.pth'),
    ('lcod_centerpoint', 'centerpoint_lcod.py', 'epoch_80.pth'),
    ('lcod_pointpillars_fix', 'pointpillars_lcod_fix.py', 'epoch_80.pth'),
    ('lcod_transfusion', 'transfusion_lidar_lcod.py', 'epoch_80.pth'),
    ('lcod_bevfusion_fix2', 'bevfusion_lidar-cam_lcod_fix2.py', 'epoch_80.pth'),
    ('lcod_bevformer', 'bevformer_lcod.py', 'epoch_80.pth'),
    ('lcod_detr3d', 'detr3d_lcod.py', 'epoch_80.pth'),
]


def run_one_model(gpu_id, run, cfg_name, ckpt_name):
    wd = os.path.join(ROOT, 'work_dirs', run)
    cfg_path = os.path.join(wd, cfg_name)
    ckpt_path = os.path.join(wd, ckpt_name)
    c = Config.fromfile(cfg_path, import_custom_modules=False)

    env = dict(os.environ, PYTHONPATH=ROOT, CUDA_VISIBLE_DEVICES=str(gpu_id))
    for split in ('test', 'val'):
        out_dir = os.path.join(ROOT, 'work_dirs', 'lcod_preds', run, split)
        pkl_out = os.path.join(out_dir, 'pred_instances_3d.pkl')
        if os.path.exists(pkl_out):
            print(f'[GPU {gpu_id}] {run}/{split} already exists: {pkl_out}',
                  flush=True)
            continue
        os.makedirs(out_dir, exist_ok=True)
        ov_cfg = os.path.join(out_dir, 'cfg.py')
        ev = dict(c.test_evaluator)
        ev['ann_file'] = f'data/lake_constance/lcod_infos_{split}.pkl'
        ev['pklfile_prefix'] = out_dir
        txt = (f"_base_ = ['{cfg_path}']\n"
               f"test_evaluator = {ev!r}\n")
        if split == 'val':
            ds = c.val_dataloader.dataset
            txt += ("test_dataloader = dict(dataset=dict(ann_file="
                    f"{ds.ann_file!r}, data_prefix={dict(ds.data_prefix)!r}))\n")
        with open(ov_cfg, 'w') as f:
            f.write(txt)
        log_file = os.path.join(out_dir, 'test.log')
        print(f'[GPU {gpu_id}] starting {run}/{split} ...', flush=True)
        runner_code = (
            "import sys; "
            "from mmengine.registry import Registry; "
            "_orig = Registry._register_module; "
            "Registry._register_module = lambda self, module, module_name=None, force=False: "
            "_orig(self, module, module_name=module_name, force=True); "
            "import projects.Maritime3D.maritime3d; "
            "sys.argv = ['tools/test.py', sys.argv[1], sys.argv[2], '--work-dir', sys.argv[3]]; "
            "exec(open('tools/test.py').read())"
        )
        with open(log_file, 'w') as lf:
            rc = subprocess.call(
                [sys.executable, '-c', runner_code, ov_cfg, ckpt_path, out_dir],
                cwd=ROOT, env=env, stdout=lf, stderr=lf)
        print(f'[GPU {gpu_id}] finished {run}/{split} exit={rc} -> '
              f'exists={os.path.exists(pkl_out)}', flush=True)


def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [
            ex.submit(run_one_model, idx % 8, run, cfg, ckpt)
            for idx, (run, cfg, ckpt) in enumerate(RUNS)
        ]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()


if __name__ == '__main__':
    main()
