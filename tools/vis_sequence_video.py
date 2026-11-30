#!/usr/bin/env python3
"""Render ~1.5-minute (90 s) videos of MarineFusion 3D bounding box predictions
projected onto camera images for both Maritime3D and LCOD (Lake Constance).

Usage:
  python tools/vis_sequence_video.py --dataset lcod
  python tools/vis_sequence_video.py --dataset maritime3d
  python tools/vis_sequence_video.py --dataset all
"""
import argparse
import datetime
import math
import multiprocessing as mp
import os
import pickle
import shutil
import subprocess
import sys
import time

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import vis_maritime_samples as V  # noqa: E402
from vis_paradigm_comparison import (LCOD_COLORS, LCOD_NAME_TO_ID, LCOD_SHORT,
                                     MARI_CAM, MARI_CLASSES, MARI_COLORS,
                                     mari_box_in_cam, project_lcod_box)

EDGES = V.EDGES
TS_SCALE = 1e-9  # nanoseconds -> seconds


# ==============================================================================
# Common Video Encoding Helper
# ==============================================================================

def encode_video(frames_dir, out_mp4, fps=10.0):
    """Encode frame_%04d.png into an H.264 MP4 video (with OpenCV fallback)."""
    ffmpeg_bin = shutil.which('ffmpeg')
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin, '-y',
            '-framerate', f'{fps:g}',
            '-i', os.path.join(frames_dir, 'frame_%04d.png'),
            '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-crf', '18',
            '-pix_fmt', 'yuv420p',
            out_mp4
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and os.path.exists(out_mp4):
            print(f'  Encoded H.264 MP4 via ffmpeg ({fps:g} fps): {out_mp4}')
            return

    print(f'  Using OpenCV VideoWriter ({fps:g} fps) to encode MP4...')
    pngs = sorted(
        os.path.join(frames_dir, p) for p in os.listdir(frames_dir)
        if p.startswith('frame_') and p.endswith('.png'))
    first = cv2.imread(pngs[0])
    H, W = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    vw = cv2.VideoWriter(out_mp4, fourcc, float(fps), (W, H))
    for p in pngs:
        vw.write(cv2.imread(p))
    vw.release()
    print(f'  Encoded MP4 via OpenCV VideoWriter: {out_mp4}')


# ==============================================================================
# 1. Maritime3D Sequence Video
# ==============================================================================

def select_best_test_sequence(test_frames, preds_by_lidar, target_frames=900,
                              score_thr=0.30, target_seq='02'):
    """Pick the richest 900-frame chronological window in `test` for `target_seq`."""
    seq_frames = [
        f for f in test_frames
        if (f.get('seq') or f['lidar_points']['lidar_path'].split('/')[0]) == target_seq
    ]
    seq_frames.sort(key=lambda x: float(x['timestamp']))

    n = len(seq_frames)
    n_pred_fov = np.zeros(n, dtype=np.float32)
    n_cls_fov = np.zeros(n, dtype=np.float32)
    has_rare = np.zeros(n, dtype=np.float32)

    for i, f in enumerate(seq_frames):
        cam = f['images'][MARI_CAM]
        W, H = cam['width'], cam['height']
        r = preds_by_lidar[f['lidar_points']['lidar_path']]
        pb = r['pred_boxes'].numpy()
        ps = r['pred_scores'].numpy()
        pl = r['pred_labels'].numpy()
        m = ps >= score_thr
        pb, ps, pl = pb[m], ps[m], pl[m]

        cls_set = set()
        cnt = 0
        for b, cid in zip(pb, pl):
            if mari_box_in_cam(b[:7], cam, W, H, strict=False) is not None:
                cnt += 1
                cls_set.add(int(cid))
        n_pred_fov[i] = cnt
        n_cls_fov[i] = len(cls_set)
        has_rare[i] = sum(1 for c in cls_set if c > 0)

    best = None
    for start in range(0, n - target_frames + 1, 20):
        end = start + target_frames
        active_ratio = float((n_pred_fov[start:end] > 0).mean())
        mean_boxes = float(n_pred_fov[start:end].mean())
        mean_cls = float(n_cls_fov[start:end].mean())
        rare_ratio = float((has_rare[start:end] > 0).mean())
        score = (3.0 * active_ratio + 0.35 * min(mean_boxes, 10.0)
                 + 1.5 * mean_cls + 2.5 * rare_ratio)
        if best is None or score > best[0]:
            best = (score, start, end)

    _, s, e = best
    chosen = seq_frames[s:e]
    scenes = []
    for f in chosen:
        if not scenes or scenes[-1] != f['scene_name']:
            scenes.append(f['scene_name'])
    meta = dict(
        mode='test_split_chronological',
        seq=target_seq,
        num_frames=len(chosen),
        scenes=scenes,
        scene_start=chosen[0]['scene_name'],
        scene_end=chosen[-1]['scene_name'],
        active_ratio=float((n_pred_fov[s:e] > 0).mean()),
        mean_boxes_in_fov=float(n_pred_fov[s:e].mean()),
    )
    return chosen, meta


def render_one_mari_frame(task):
    """Worker function to render a single Maritime3D frame PNG."""
    (frame_idx, total_frames, rel_time_s, f, pred_boxes, pred_scores,
     pred_labels, score_thr, out_png, dpi) = task

    cam = f['images'][MARI_CAM]
    W, H = cam['width'], cam['height']
    night = f.get('daynight') == 'night'
    img_path = os.path.join(ROOT, 'dataset', cam['img_path'])
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if night:
        img = (255 * (img / 255.0) ** 0.5).astype(np.uint8)

    m = pred_scores >= score_thr
    pb, ps, pl = pred_boxes[m], pred_scores[m], pred_labels[m]

    boxes_2d_info = []
    for b, sc, cid in zip(pb, ps, pl):
        proj_res = mari_box_in_cam(b[:7], cam, W, H, strict=False)
        if proj_res is None:
            continue
        uv, bow_uv = proj_res
        d = math.hypot(b[0], b[1])
        cid = int(cid)
        boxes_2d_info.append(dict(
            uv=uv,
            bow_uv=bow_uv,
            cls_id=cid,
            dist=d,
            label_text=f'{MARI_CLASSES[cid]} {sc:.2f} ({d:.0f}m)'))

    _draw_frame_figure(
        img, boxes_2d_info, MARI_CLASSES, MARI_COLORS,
        hud_text=(f"MarineFusion (Ours)  |  Seq "
                  f"{f.get('seq') or f['lidar_points']['lidar_path'].split('/')[0]} "
                  f"({f['scene_name']})  |  Frame {frame_idx + 1:03d}/{total_frames}  |  "
                  f"Video t = {rel_time_s:05.1f}s  |  FOV Objects: {len(boxes_2d_info)}"),
        out_png=out_png,
        dpi=dpi)
    return len(boxes_2d_info)


def _draw_frame_figure(img, boxes_2d_info, classes, colors, hud_text,
                       out_png, dpi=160):
    """Shared matplotlib figure renderer for video frames."""
    H, W = img.shape[:2]
    fw, fh = W / dpi, H / dpi
    fig = plt.figure(figsize=(fw, fh), dpi=dpi)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(img)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis('off')

    # Draw 3D boxes sorted far-to-near
    boxes_sorted = sorted(boxes_2d_info, key=lambda x: -x.get('dist', 0.0))
    for item in boxes_sorted:
        uv = item['uv']
        col = colors[item['cls_id']]
        for a, c in EDGES:
            ax.plot(
                uv[[a, c], 0],
                uv[[a, c], 1],
                color=col,
                lw=1.8,
                solid_capstyle='round')
        if item.get('bow_uv') is not None:
            buv = item['bow_uv']
            ax.plot(
                buv[:, 0],
                buv[:, 1],
                color=col,
                lw=2.0,
                ls='-',
                solid_capstyle='round')

    # Draw non-overlapping labels
    placed = []
    label_items = sorted(boxes_2d_info, key=lambda x: x['uv'][:, 0].min())
    for item in label_items:
        uv = item['uv']
        col = colors[item['cls_id']]
        txt = item['label_text']
        u0 = float(np.clip(uv[:, 0].min(), 4.0, W - 160.0))
        v_top = float(uv[:, 1].min())
        v0 = max(v_top, 56.0)
        v0 = min(v0, H - 10.0)

        w_est = max(95.0, len(txt) * 7.8)
        h_est = 28.0
        for _ in range(8):
            lab = (u0, v0 - h_est, u0 + w_est, v0)
            conflict = any(
                not (lab[2] < q[0] or lab[0] > q[2] or lab[3] < q[1]
                     or lab[1] > q[3]) for q in placed)
            if not conflict:
                break
            if v0 - h_est - 6.0 >= 52.0:
                v0 -= (h_est + 4.0)
            elif v0 + h_est + 6.0 < H - 8.0:
                v0 += (h_est + 4.0)
            else:
                u0 = min(u0 + 45.0, W - w_est - 4.0)

        lab = (u0, v0 - h_est, u0 + w_est, v0)
        placed.append(lab)
        ax.text(
            u0,
            v0 - 5.0,
            txt,
            color='white',
            fontsize=8.5,
            va='bottom',
            clip_on=True,
            bbox=dict(
                facecolor='black',
                edgecolor=col,
                alpha=0.65,
                pad=1.6,
                lw=1.0))

    # Top-left HUD overlay
    ax.text(
        18.0,
        20.0,
        hud_text,
        color='white',
        fontsize=10.0,
        fontweight='bold',
        va='top',
        ha='left',
        bbox=dict(
            facecolor='black',
            edgecolor='#2a78d6',
            alpha=0.72,
            pad=4.0,
            lw=1.2))

    present = sorted({item['cls_id'] for item in boxes_2d_info})
    if present:
        ax.legend(
            [Line2D([], [], color=colors[k], lw=2.5) for k in present],
            [classes[k] for k in present],
            loc='lower right',
            fontsize=9.5,
            frameon=True,
            facecolor='black',
            edgecolor='white',
            labelcolor='white',
            framealpha=0.65)

    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


def run_maritime3d_video(args):
    out_mp4 = os.path.join(
        args.out_dir, f'marinefusion_seq02_test_900f_{args.frames // args.fps}s.mp4')
    if os.path.exists(out_mp4):
        print(f'[Skip] Maritime3D video already exists: {out_mp4}')
        return

    test_pkl = pickle.load(open(os.path.join(
        ROOT, 'dataset', 'infos', 'detection', 'maritime_infos_test.pkl'), 'rb'))
    test_frames = test_pkl['data_list']
    pred_path = os.path.join(
        ROOT, 'work_dirs', 'safety_eval', 'gn_cp_sea_marifusion', 'results.pkl')
    preds_raw = pickle.load(open(pred_path, 'rb'))
    preds_by_idx = {r['sample_idx']: r for r in preds_raw}
    preds_by_lidar = {
        f['lidar_points']['lidar_path']: preds_by_idx[f['sample_idx']]
        for f in test_frames
    }

    test_win, test_meta = select_best_test_sequence(
        test_frames, preds_by_lidar, target_frames=args.frames,
        score_thr=0.30, target_seq='02')

    seq_tag = 'seq02_test_900f'
    seq_dir = os.path.join(args.out_dir, seq_tag)
    frames_dir = os.path.join(seq_dir, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    tasks = []
    for i, f in enumerate(test_win):
        rel_t = i / float(args.fps)
        r = preds_by_lidar[f['lidar_points']['lidar_path']]
        out_png = os.path.join(frames_dir, f'frame_{i:04d}.png')
        tasks.append((
            i, len(test_win), rel_t, f,
            r['pred_boxes'].numpy(),
            r['pred_scores'].numpy(),
            r['pred_labels'].numpy(),
            0.30, out_png, args.dpi
        ))

    t0 = time.time()
    with mp.Pool(processes=args.workers) as pool:
        for idx, _ in enumerate(pool.imap(render_one_mari_frame, tasks, chunksize=8)):
            if (idx + 1) % 180 == 0 or (idx + 1) == len(tasks):
                print(f'  Rendered {idx + 1}/{len(tasks)} frames ({time.time() - t0:.1f}s)')
    encode_video(frames_dir, out_mp4, fps=args.fps)


# ==============================================================================
# 2. LCOD (Lake Constance) Sequence Videos
# ==============================================================================

def parse_lcod_ts(sample_idx):
    parts = str(sample_idx).split('_')
    sec = float(parts[0])
    ms = float(parts[1]) / 1000.0 if len(parts) > 1 else 0.0
    return sec + ms


def render_one_lcod_frame(task):
    """Worker function to render a single LCOD frame PNG."""
    (frame_idx, total_frames, split, info, dt, score_thr, out_png, dpi) = task

    img_path = os.path.join(
        ROOT, 'data', 'lake_constance', 'lcod_format', split, 'image_2',
        info['images']['CAM2']['img_path'])
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    P2 = np.asarray(info['calib']['P2'], dtype=np.float64)

    boxes_2d_info = []
    if len(dt['name']) > 0:
        m = dt['score'] >= score_thr
        locs = dt['location'][m]
        dims = dt['dimensions'][m]
        rys = dt['rotation_y'][m]
        scores = dt['score'][m]
        names = dt['name'][m]
        for loc, dim, ry, sc, cname in zip(locs, dims, rys, scores, names):
            b = np.array([loc[0], loc[1], loc[2],
                          dim[0], dim[1], dim[2], ry], dtype=np.float64)
            proj_res = project_lcod_box(b, P2, W, H)
            if proj_res is None:
                continue
            uv, bow_uv = proj_res
            d = math.hypot(b[0], b[2])
            cid = LCOD_NAME_TO_ID[str(cname)]
            boxes_2d_info.append(dict(
                uv=uv,
                bow_uv=bow_uv,
                cls_id=cid,
                dist=d,
                label_text=f'{LCOD_SHORT[cid]} {sc:.2f} ({d:.0f}m)'))

    unix_ts = parse_lcod_ts(info['sample_idx'])
    dt_str = datetime.datetime.utcfromtimestamp(unix_ts).strftime('%Y-%m-%d %H:%M:%S')
    hud_text = (f"MarineFusion (Ours)  |  LCOD ({split})  |  "
                f"{dt_str} ({info['sample_idx']})  |  "
                f"Frame {frame_idx + 1:03d}/{total_frames}  |  "
                f"FOV Objects: {len(boxes_2d_info)}")

    _draw_frame_figure(
        img, boxes_2d_info, LCOD_SHORT, LCOD_COLORS,
        hud_text=hud_text, out_png=out_png, dpi=dpi)
    return len(boxes_2d_info)


def run_lcod_videos(args):
    print('=== [LCOD] Loading test & val infos and MarineFusion predictions ===')
    lcod_video_dir = os.path.join(args.out_dir, 'lcod')
    os.makedirs(lcod_video_dir, exist_ok=True)

    splits_data = {}
    for split in ('test', 'val'):
        info_path = os.path.join(
            ROOT, 'data', 'lake_constance', f'lcod_infos_{split}.pkl')
        infos = pickle.load(open(info_path, 'rb'))['data_list']
        pred_path = os.path.join(
            ROOT, 'work_dirs', 'lcod_preds', 'lcod_marifusion_s2', split,
            'pred_instances_3d.pkl')
        preds = pickle.load(open(pred_path, 'rb'))

        # Sort chronologically by timestamp in sample_idx
        paired = sorted(
            zip(infos, preds),
            key=lambda x: parse_lcod_ts(x[0]['sample_idx']))
        splits_data[split] = paired
        print(f'  Loaded LCOD {split}: {len(paired)} frames in chronological order')

    # 1. Render all 310 test frames and all 333 val frames
    for split, target_90s_fps in (('test', 3.5), ('val', 3.7)):
        paired = splits_data[split]
        n_frames = len(paired)
        seq_tag = f'lcod_{split}_{n_frames}f'
        seq_dir = os.path.join(lcod_video_dir, seq_tag)
        frames_dir = os.path.join(seq_dir, 'frames')
        os.makedirs(frames_dir, exist_ok=True)

        tasks = []
        for i, (info, dt) in enumerate(paired):
            out_png = os.path.join(frames_dir, f'frame_{i:04d}.png')
            tasks.append((
                i, n_frames, split, info, dt, 0.30, out_png, args.dpi
            ))

        t0 = time.time()
        print(f'\n  Rendering LCOD {split} ({n_frames} frames) with '
              f'{args.workers} workers...')
        counts = []
        with mp.Pool(processes=args.workers) as pool:
            for idx, c in enumerate(pool.imap(render_one_lcod_frame, tasks, chunksize=8)):
                counts.append(c)
                if (idx + 1) % 100 == 0 or (idx + 1) == n_frames:
                    print(f'    Rendered {idx + 1}/{n_frames} frames '
                          f'({time.time() - t0:.1f}s)')

        # Encode ~90s version (1.5 min) and 5 fps version
        mp4_90s = os.path.join(
            lcod_video_dir, f'marinefusion_lcod_{split}_{n_frames}f_90s.mp4')
        encode_video(frames_dir, mp4_90s, fps=target_90s_fps)

        mp4_5fps = os.path.join(
            lcod_video_dir,
            f'marinefusion_lcod_{split}_{n_frames}f_{int(round(n_frames / 5.0))}s_5fps.mp4')
        encode_video(frames_dir, mp4_5fps, fps=5.0)

        summary_txt = os.path.join(seq_dir, 'sequence_summary.txt')
        with open(summary_txt, 'w') as fh:
            fh.write(f'split: {split}\n')
            fh.write(f'num_frames: {n_frames}\n')
            fh.write(f'sample_start: {paired[0][0]["sample_idx"]}\n')
            fh.write(f'sample_end: {paired[-1][0]["sample_idx"]}\n')
            fh.write(f'active_frames: {sum(1 for c in counts if c > 0)}/{n_frames}\n')
            fh.write(f'mean_objects_in_fov: {np.mean(counts):.2f}\n')
            fh.write(f'video_90s: {mp4_90s} ({target_90s_fps} fps, '
                     f'{n_frames / target_90s_fps:.1f}s)\n')
            fh.write(f'video_5fps: {mp4_5fps} (5.0 fps, {n_frames / 5.0:.1f}s)\n')

    # 2. Also create a combined 450-frame @ 5 fps = 90.0s (1.5 min) video
    #    taking all non-empty / active chronological frames across val + test
    all_paired = (
        [('val', inf, dt) for inf, dt in splits_data['val']]
        + [('test', inf, dt) for inf, dt in splits_data['test']]
    )
    all_paired.sort(key=lambda x: parse_lcod_ts(x[1]['sample_idx']))
    # Select 450 chronological frames (prioritizing frames with objects)
    with_objs = [x for x in all_paired if len(x[2]['name']) > 0 and (x[2]['score'] >= 0.25).any()]
    if len(with_objs) >= 450:
        chosen_450 = with_objs[:450]
    else:
        chosen_450 = all_paired[:450]

    comb_tag = 'lcod_combined_450f'
    comb_dir = os.path.join(lcod_video_dir, comb_tag)
    comb_frames_dir = os.path.join(comb_dir, 'frames')
    os.makedirs(comb_frames_dir, exist_ok=True)

    comb_tasks = []
    for i, (sp, info, dt) in enumerate(chosen_450):
        out_png = os.path.join(comb_frames_dir, f'frame_{i:04d}.png')
        comb_tasks.append((
            i, len(chosen_450), sp, info, dt, 0.30, out_png, args.dpi
        ))

    t0 = time.time()
    print(f'\n  Rendering LCOD combined 450-frame (90s @ 5fps) sequence...')
    with mp.Pool(processes=args.workers) as pool:
        for idx, _ in enumerate(pool.imap(render_one_lcod_frame, comb_tasks, chunksize=8)):
            if (idx + 1) % 150 == 0 or (idx + 1) == len(comb_tasks):
                print(f'    Rendered {idx + 1}/{len(comb_tasks)} frames '
                      f'({time.time() - t0:.1f}s)')

    mp4_comb_90s = os.path.join(
        lcod_video_dir, 'marinefusion_lcod_combined_450f_90s_5fps.mp4')
    encode_video(comb_frames_dir, mp4_comb_90s, fps=5.0)
    print(f'\n=== [LCOD] All LCOD videos saved to {lcod_video_dir} ===')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['maritime3d', 'lcod', 'all'],
                    default='lcod')
    ap.add_argument('--frames', type=int, default=900)
    ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--dpi', type=int, default=160)
    ap.add_argument('--out-dir', default=os.path.join(
        ROOT, 'projects', 'Maritime3D', 'figs', 'vis_comparison',
        'sequence_video'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.dataset in ('maritime3d', 'all'):
        run_maritime3d_video(args)
    if args.dataset in ('lcod', 'all'):
        run_lcod_videos(args)


if __name__ == '__main__':
    main()
