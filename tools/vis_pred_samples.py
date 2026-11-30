"""Draw the Maritime3D benchmark sample frames with GT *and* model
predictions, one six-panel figure per category:

    row 1: left camera (raw) | right camera (raw) | LiDAR BEV (raw input)
    row 2: GT boxes on left camera | predictions on left camera | LiDAR 3D

The BEV panel shows the bare input cloud (height colour, range rings, camera
view wedge); an annotated BEV with GT (green dashed) and prediction (orange
solid) outlines is written per scene to bev_annotated/ next to the figures.

    python tools/vis_pred_samples.py \
        --preds work_dirs/bench_gn_cp_sea_marifusion/test_preds.pkl

Panels reuse tools/vis_maritime_samples.py: the same distorted left-camera
projection (raw unrectified image + cv2 distortion), the same corners/edges,
night brightening (gamma 0.5), and the same category-selection rules. GT
boxes are green dashed, predictions (score >= 0.3) orange solid, both in the
image panels and the BEV; the point cloud is coloured by height.

Frames: the five test-split frames of figs/samples/index_test.tsv are kept.
sailboat/yacht must come from a split the model did not train on, so they are
re-picked with the rules of vis_maritime_samples.py from test, then val. The
strict sailboat rule (< 70 m, wholly inside the image) has no candidate in
test or val, so it is relaxed to the nearest wholly-inside day sailboat
(103 m / 3 lidar points in test vs 83.6 m / 23 points in val -- val wins).
Frames outside the prediction pkl's split (the val sailboat) are inferred on
the fly with the same checkpoint.
"""
import argparse
import math
import os
import pickle
import sys

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import vis_maritime_samples as V  # noqa: E402

CLASSES, COLORS, CAM = V.CLASSES, V.COLORS, V.CAM
CAM_R = 'CAM_FRONT_RIGHT'
TITLES = V.TITLES
GT_COL = '#1f9e44'  # green, dashed
PD_COL = '#ff7f0e'  # orange, solid
SCORE_THR = 0.3
INFO = os.path.join(ROOT, 'dataset', 'infos', 'detection',
                    'maritime_infos_{}.pkl')

# the five frames of figs/samples/index_test.tsv: (split, scene, sample_idx)
FIXED = {
    'crowded_day': ('test', 'scene-0047', 868),
    'crowded_night': ('test', 'scene-0164', 5585),
    'long_range': ('test', 'scene-0300', 9182),
    'scale_span': ('test', 'scene-0287', 8572),
    'open_water': ('test', 'scene-0332', 10297),
}
CONFIG = os.path.join(
    ROOT, 'projects', 'Maritime3D', 'configs',
    'gn_centerpoint-sea-marifusion_maritime-bench.py')
CKPT = os.path.join(ROOT, 'work_dirs', 'bench_gn_cp_sea_marifusion',
                    'best_Maritime_mAP3D_epoch_6.pth')


def token_of(f):
    return os.path.splitext(os.path.basename(
        f['lidar_points']['lidar_path']))[0]


def load_split(split):
    frames = pickle.load(open(INFO.format(split), 'rb'))['data_list']
    toks = [token_of(f) for f in frames]
    assert len(set(toks)) == len(toks), f'duplicate lidar stems in {split}'
    return frames, {t: f for t, f in zip(toks, frames)}


def find(frames, scene, idx):
    for f in frames:
        if f['scene_name'] == scene and f['sample_idx'] == idx:
            return f
    raise KeyError(f'{scene} #{idx}')


def pick_class(frames_by_split, cls, strict):
    """vis_maritime_samples.select() rule for one class, test before val;
    ``strict`` is the < 70 m rule, otherwise the nearest wholly-inside
    day frame at any range."""
    for split in ('test', 'val'):
        frames = frames_by_split[split]
        sel = V.select(frames, used=set(), want={cls})
        if cls in sel:
            return split, sel[cls]
    if strict:
        return pick_class(frames_by_split, cls, strict=False)
    for split in ('val', 'test'):
        best = None
        for f in frames_by_split[split]:
            if f['daynight'] != 'day' or not f['instances']:
                continue
            d = V.in_image(f, cls)
            if d and (best is None or min(d) < best[0]):
                best = (min(d), f)
        if best is not None:
            return split, best[1]
    raise RuntimeError(f'no frame for {cls}')


def load_preds(path):
    preds = pickle.load(open(path, 'rb'))
    return {p['token']: p for p in preds}


_MODEL = None


def infer_one(split, f):
    """Single-frame inference for a frame outside the prediction pkl's
    split, with the same config/checkpoint as the pkl."""
    global _MODEL
    import projects.Maritime3D.maritime3d  # noqa: F401  (registers modules)
    from mmdet3d.apis import inference_multi_modality_detector, init_model
    if _MODEL is None:
        _MODEL = init_model(CONFIG, CKPT, device='cuda:0')
    frames = pickle.load(open(INFO.format(split), 'rb'))['data_list']
    index = next(i for i, q in enumerate(frames)
                 if q['scene_name'] == f['scene_name']
                 and q['sample_idx'] == f['sample_idx'])
    pcd = os.path.join(ROOT, 'dataset', f['lidar_points']['lidar_path'])
    sample, _ = inference_multi_modality_detector(
        _MODEL, pcd, os.path.join(ROOT, 'dataset'), INFO.format(split),
        cam_type='all')
    pred = sample.pred_instances_3d
    return dict(token=token_of(f),
                boxes=pred.bboxes_3d.tensor.cpu().numpy(),
                scores=pred.scores_3d.cpu().numpy(),
                labels=pred.labels_3d.cpu().numpy())


def load_img(cam, night):
    img = cv2.imread(os.path.join(ROOT, 'dataset', cam['img_path']))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if night:
        img = (255 * (img / 255.0) ** 0.5).astype(np.uint8)
    return img


def draw_boxes_2d(ax, boxes, cam, color, dashed, texts=None):
    for k, b in enumerate(boxes):
        uv, z = V.project(V.corners(b), cam)
        if (z < 1).any():
            continue
        for a, c in V.EDGES:
            ax.plot(uv[[a, c], 0], uv[[a, c], 1], color=color,
                    lw=1.3, ls='--' if dashed else '-',
                    solid_capstyle='round')
        if texts is not None:
            ax.text(uv[:, 0].min(), max(uv[:, 1].min() - 6, 10), texts[k],
                    color='white', fontsize=7, va='bottom', clip_on=True,
                    bbox=dict(facecolor=color, alpha=0.75, pad=1.0, lw=0))


def draw_boxes_bev(ax, boxes, color, dashed, R):
    for b in boxes:
        c4 = V.corners(b)[:4]
        xs, ys = -c4[[0, 1, 2, 3, 0], 1], c4[[0, 1, 2, 3, 0], 0]
        ax.plot(xs, ys, color=color, lw=1.3, ls='--' if dashed else '-')
        bx, by = b[0] + math.cos(b[6]) * b[3] / 2, \
            b[1] + math.sin(b[6]) * b[3] / 2
        ax.plot([-b[1], -by], [b[0], bx], color=color, lw=1.0,
                ls='--' if dashed else '-')


def draw_bev(ax, pts, caml, W, f, pb7, annotate):
    """LiDAR BEV, points by height, with range rings and the camera view
    wedge. ``annotate`` overlays GT (green dashed) and prediction (orange
    solid) outlines plus the legend."""
    R = 160
    keep = (np.abs(pts[:, 0]) < R) & (np.abs(pts[:, 1]) < R)
    p = pts[keep]
    ax.scatter(-p[:, 1], p[:, 0], s=0.6, c=p[:, 2], cmap='viridis',
               vmin=-4, vmax=6, lw=0, rasterized=True)
    for rr in (50, 100, 150):
        ax.add_patch(plt.Circle((0, 0), rr, fill=False, color='#c9c8c1',
                                lw=0.6, ls='--'))
        ax.text(rr * 0.71 + 2, rr * 0.71, f'{rr} m', color='#7a7972',
                fontsize=7)
    K = np.asarray(caml['cam2img'])
    Rc = np.asarray(caml['lidar2cam'])[:3, :3]
    for u in (0, W):
        ray = Rc.T @ np.array([(u - K[0, 2]) / K[0, 0], 0, 1.0])
        ray = ray[:2] / np.linalg.norm(ray[:2]) * R * 1.5
        ax.plot([0, -ray[1]], [0, ray[0]], color='#7a7972', lw=0.8, ls=':')
    if annotate:
        draw_boxes_bev(ax, [i['bbox_3d'] for i in f['instances']], GT_COL,
                       dashed=True, R=R)
        draw_boxes_bev(ax, pb7, PD_COL, dashed=False, R=R)
    ax.plot(0, 0, marker='^', color='#0b0b0b', ms=7)
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    if annotate:
        ax.legend([Line2D([], [], color=GT_COL, lw=2, ls='--'),
                   Line2D([], [], color=PD_COL, lw=2)],
                  ['GT', f'pred (score ≥ {SCORE_THR})'], loc='lower right',
                  fontsize=8, frameon=True, framealpha=0.9)


def save_bev_annotated(pts, caml, W, f, pb7, title, path):
    """Standalone annotated BEV (GT + predictions), one PNG per scene."""
    fig = plt.figure(figsize=(7.5, 7.5))
    ax = fig.add_subplot(111)
    draw_bev(ax, pts, caml, W, f, pb7, annotate=True)
    ax.set_title(title + ' — LiDAR BEV (GT green dashed, pred orange)',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def render_3d(pts, f, pd_boxes):
    """The 3D cloud rendered in its own figure (matplotlib 3D leaves large
    margins that cannot be inflated away inside a tight subplot grid), read
    back as an RGB array for imshow.

    Points are sized by distance (nearer = larger); the axes fit the content
    (point percentiles unioned with the box corners, capped to a forward ROI)
    and GT (green dashed) / prediction (orange solid) wireframes are overlaid.
    Only boxes wholly inside the limits are drawn -- matplotlib 3D does not
    clip lines to the axes, so a partially-outside box would sprawl across
    the canvas. White margins of the render are trimmed before returning."""
    import io
    ROI = (-10, 160, -60, 60, -6, 20)
    m3 = ((pts[:, 0] > ROI[0]) & (pts[:, 0] < ROI[1])
          & (pts[:, 1] > ROI[2]) & (pts[:, 1] < ROI[3])
          & (pts[:, 2] > ROI[4]) & (pts[:, 2] < ROI[5]))
    p3 = pts[m3]
    if len(p3) > 150000:
        p3 = p3[np.random.default_rng(0).choice(len(p3), 150000,
                                                replace=False)]
    lo = np.percentile(p3[:, :3], 0.5, axis=0) - 2
    hi = np.percentile(p3[:, :3], 99.5, axis=0) + 2
    boxes = [np.asarray(i['bbox_3d']) for i in f['instances']] + \
        [np.asarray(b[:7]) for b in pd_boxes]
    inb = []
    for b in boxes:
        c = V.corners(b)
        if ROI[0] < c[:, 0].mean() < ROI[1]:
            inb.append(c)
            lo = np.minimum(lo, c.min(0) - 2)
            hi = np.maximum(hi, c.max(0) + 2)
    lo = np.maximum(lo, ROI[::2])
    hi = np.minimum(hi, ROI[1::2])

    d = np.hypot(p3[:, 0], p3[:, 1])
    s = np.clip(220.0 / (d + 12), 1.8, 10)
    fig = plt.figure(figsize=(7.2, 3.6), dpi=200)
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(p3[:, 0], p3[:, 1], p3[:, 2], s=s, c=p3[:, 2],
               cmap='viridis', vmin=-4, vmax=6, lw=0, rasterized=True)
    n_gt = len(f['instances'])
    for k, c in enumerate(inb):
        if (c >= lo - 1).all() and (c <= hi + 1).all():
            col = GT_COL if k < n_gt else PD_COL
            ls = '--' if k < n_gt else '-'
            for a, bb in V.EDGES:
                ax.plot(c[[a, bb], 0], c[[a, bb], 1], c[[a, bb], 2],
                        color=col, lw=1.0, ls=ls)
    ax.view_init(elev=26, azim=-100)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    r = hi - lo
    ax.set_box_aspect((r[0], r[1], r[2] * 2.2))  # exaggerate z for relief
    ax.margins(0)
    ax.set_axis_off()
    pos = ax.get_position()
    cx, cy = pos.x0 + pos.width / 2, pos.y0 + pos.height / 2
    w, h = pos.width * 1.9, pos.height * 1.9
    ax.set_position([cx - w / 2, cy - h / 2, w, h])
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200)
    plt.close(fig)
    buf.seek(0)
    rgb = (plt.imread(buf)[:, :, :3] * 255).astype(np.uint8)
    nonwhite = np.any(rgb < 245, axis=2)
    ys, xs = np.where(nonwhite)
    pad = 8
    return rgb[max(ys.min() - pad, 0):ys.max() + pad,
               max(xs.min() - pad, 0):xs.max() + pad]


def draw(f, pred, title, split, path):
    night = f['daynight'] == 'night'
    caml, camr = f['images'][CAM], f['images'][CAM_R]
    imgL, imgR = load_img(caml, night), load_img(camr, night)
    H, W = imgL.shape[:2]
    pts = np.fromfile(os.path.join(ROOT, 'dataset',
                                   f['lidar_points']['lidar_path']),
                      np.float32).reshape(-1, 4)

    gt_boxes = [i['bbox_3d'] for i in f['instances'] if i['in_fov']]
    gt_texts = [
        f'{CLASSES[i["bbox_label_3d"]]} {math.hypot(*i["bbox_3d"][:2]):.0f} m'
        for i in f['instances'] if i['in_fov']]
    m = pred['scores'] >= SCORE_THR
    pb, ps, pl = pred['boxes'][m], pred['scores'][m], pred['labels'][m]
    # head outputs 7-DoF [x, y, z_bottom, l, w, h, yaw], the same convention
    # as the infos (checked empirically: pred z - matched GT z_bottom has a
    # median of 0.4 m, not h / 2)
    pb7 = [np.asarray(b[:7]) for b in pb]
    pd_texts = [f'{CLASSES[l]} {s:.2f}' for l, s in zip(pl, ps)]

    fig = plt.figure(figsize=(21, 8.6))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.01,
                        wspace=0.03, hspace=0.06)
    axL = fig.add_subplot(2, 3, 1)
    axR = fig.add_subplot(2, 3, 2)
    axB = fig.add_subplot(2, 3, 3)
    axG = fig.add_subplot(2, 3, 4)
    axP = fig.add_subplot(2, 3, 5)
    ax3 = fig.add_subplot(2, 3, 6)

    bright = ' (brightened)' if night else ''
    for ax, img, t in ((axL, imgL, f'left camera input{bright}'),
                       (axR, imgR, f'right camera input{bright}'),
                       (axG, imgL, f'GT 3D boxes on left camera{bright}'),
                       (axP, imgL,
                        f'predictions (score >= {SCORE_THR}){bright}')):
        ax.imshow(img)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis('off')
        ax.set_title(t, fontsize=10)

    draw_boxes_2d(axG, gt_boxes, caml, GT_COL, dashed=True, texts=gt_texts)
    draw_boxes_2d(axP, pb7, caml, PD_COL, dashed=False, texts=pd_texts)

    # ---- BEV: the raw input cloud only (points by height, range rings,
    # camera view wedge); the annotated variant is saved separately
    draw_bev(axB, pts, caml, W, f, pb7, annotate=False)
    axB.set_title('LiDAR BEV input (±160 m, points by height; '
                  'dotted: camera view)', fontsize=10)

    # ---- 3D perspective of the cloud, points by height, boxes overlaid
    ax3.imshow(render_3d(pts, f, pb7))
    ax3.axis('off')
    ax3.set_title('LiDAR point cloud, 3D (points by height; GT green dashed, '
                  'pred orange)', fontsize=10)

    n_gt, n_pd = len(f['instances']), int(m.sum())
    fig.suptitle(f'{title} — {f["scene_name"]}, #{f["sample_idx"]}, '
                 f'{split} split, {f["daynight"]}; '
                 f'{n_gt} GT boxes ({len(gt_boxes)} in view), '
                 f'{n_pd} predictions', fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    bev_dir = os.path.join(os.path.dirname(path), 'bev_annotated')
    os.makedirs(bev_dir, exist_ok=True)
    save_bev_annotated(pts, caml, W, f, pb7, title,
                       os.path.join(bev_dir, os.path.basename(path)))
    return n_gt, len(gt_boxes), len(pred['scores']), n_pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds', default=os.path.join(
        ROOT, 'work_dirs', 'bench_gn_cp_sea_marifusion', 'test_preds.pkl'))
    ap.add_argument('--out', default=os.path.join(
        ROOT, 'projects', 'Maritime3D', 'figs', 'pred_samples'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    frames = {}
    for sp in ('test', 'val'):
        frames[sp], _ = load_split(sp)
    preds = load_preds(args.preds)
    print(f'{len(preds)} predicted frames in {args.preds}')

    sel = {}
    for k, (sp, scene, idx) in FIXED.items():
        sel[k] = (sp, find(frames[sp], scene, idx))
    for cls in ('sailboat', 'yacht'):
        sp, f = pick_class(frames, cls, strict=True)
        print(f'{cls}: picked {sp} {f["scene_name"]} #{f["sample_idx"]}')
        sel[cls] = (sp, f)

    rows = []
    for k in TITLES:
        sp, f = sel[k]
        tok = token_of(f)
        if tok in preds:
            pred = preds[tok]
        else:
            print(f'{k}: {tok} not in preds, running single-frame inference')
            pred = infer_one(sp, f)
        name = f'{k}_{sp}_{f["scene_name"]}_{f["sample_idx"]}'
        n_gt, n_fov, n_raw, n_pd = draw(f, pred, TITLES[k], sp,
                                        os.path.join(args.out, name + '.png'))
        rows.append((k, name, sp, f['scene_name'], f['sample_idx'],
                     f['daynight'], n_gt, n_fov, n_pd, n_raw))
        print(rows[-1])
    with open(os.path.join(args.out, 'index_pred.tsv'), 'w') as fh:
        fh.write('category\tfile\tsplit\tscene\tsample_idx\tdaynight\t'
                 'gt_boxes\tgt_in_fov\tpred_boxes_ge0.3\tpred_boxes_raw\n')
        for r in rows:
            fh.write('\t'.join(str(x) for x in r) + '\n')


if __name__ == '__main__':
    main()
