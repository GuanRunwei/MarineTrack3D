"""Pick representative Mari3D frames and draw their 3D boxes, projected into
the left camera and in LiDAR BEV, side by side for the same frame.

    python tools/vis_maritime_samples.py [--split test] [--out DIR]

Selection (one frame per category, never two from the same 20 s clip):
  crowded_day    most boxes inside the camera view, daytime
  crowded_night  most boxes inside the camera view, night
  long_range     farthest box inside the camera view (with >= 3 points)
  scale_span     a ship inside the camera view, with the largest ratio of
                 the longest to the shortest hull in view (no daytime
                 frame holds a ship and a buoy both in view)
  sailboat       the nearest sailboat (< 70 m) wholly inside the image
  yacht          the nearest yacht wholly inside the image (day first)
  open_water     few, distant targets: the sparse open-sea case
Categories the test split cannot fill fall back to val, then train (the
split is in the file name). Night images are brightened for display (gamma
0.5). Boxes are the GT 7-DoF part (yaw only), as evaluated. The image is the raw
(unrectified) left camera; corners are projected with its distortion.
"""
import argparse
import math
import os
import pickle

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
CLASSES = ('boat', 'buoy', 'sailboat', 'ship', 'yacht')
# categorical slots 1-5 of the validated default palette (fixed order)
COLORS = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4')
CAM = 'CAM_FRONT_LEFT'
TITLES = {
    'crowded_day': 'Crowded harbour, day',
    'crowded_night': 'Crowded harbour, night',
    'long_range': 'Long range',
    'scale_span': 'Scale span: ship next to small craft',
    'sailboat': 'Sailboat (mast height)',
    'yacht': 'Yacht',
    'open_water': 'Open water, sparse targets',
}


def corners(b):
    """8 corners [8, 3] of [x, y, z_bottom, l, w, h, yaw, ...]."""
    x, y, z, l, w, h, yaw = b[:7]
    dx = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * l / 2
    dy = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
    dz = np.array([0, 0, 0, 0, 1, 1, 1, 1]) * h
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x + c * dx - s * dy, y + s * dx + c * dy, z + dz], 1)


EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]


def project(pts, cam):
    """LiDAR points [N, 3] -> pixels [N, 2] (with distortion), depth [N]."""
    T = np.asarray(cam['lidar2cam'], np.float64)
    pc = pts @ T[:3, :3].T + T[:3, 3]
    uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                              np.asarray(cam['cam2img'], np.float64),
                              np.asarray(cam['distortion'], np.float64))
    return uv.reshape(-1, 2), pc[:, 2]


def in_image(f, cls):
    """Distances of the boxes of class ``cls`` that project entirely
    inside the left image (all 8 corners, in front of the camera)."""
    cam = f['images'][CAM]
    out = []
    for i in f['instances']:
        if not i['in_fov'] or CLASSES[i['bbox_label_3d']] != cls:
            continue
        uv, z = project(corners(i['bbox_3d']), cam)
        if (z > 1).all() and (uv[:, 0] >= 0).all() and \
                (uv[:, 0] < cam['width']).all() and (uv[:, 1] >= 0).all() \
                and (uv[:, 1] < cam['height']).all():
            out.append(math.hypot(*i['bbox_3d'][:2]))
    return out


def frame_stats(f):
    st = dict(n=len(f['instances']), fov=[], cls_fov=set(), far=0.0)
    for i in f['instances']:
        b = i['bbox_3d']
        d = math.hypot(b[0], b[1])
        if i['in_fov']:
            c = CLASSES[i['bbox_label_3d']]
            st['fov'].append((c, d, i['num_lidar_pts']))
            st.setdefault('lens', []).append(b[3])
            st['cls_fov'].add(c)
            if i['num_lidar_pts'] >= 3:
                st['far'] = max(st['far'], d)
    st['nf'] = len(st['fov'])
    return st


def select(frames, used=None, want=None):
    S = [(f, frame_stats(f)) for f in frames if f['instances']]
    used = set() if used is None else used
    out = {}

    def take(key, cands, score):
        if want is not None and key not in want:
            return
        cands = [c for c in cands if c[0]['scene_token'] not in used]
        if not cands:
            return
        f, st = max(cands, key=score)
        used.add(f['scene_token'])
        out[key] = f

    day = [c for c in S if c[0]['daynight'] == 'day']
    night = [c for c in S if c[0]['daynight'] == 'night']
    take('crowded_day', day, lambda c: (c[1]['nf'], c[1]['n']))
    take('crowded_night', night, lambda c: (c[1]['nf'], c[1]['n']))
    take('long_range', day, lambda c: c[1]['far'])
    take('scale_span', [c for c in day if 'ship' in c[1]['cls_fov']],
         lambda c: max(c[1]['lens']) / min(c[1]['lens']))
    sb = [(c, in_image(c[0], 'sailboat')) for c in day
          if 'sailboat' in c[1]['cls_fov']]
    take('sailboat', [c for c, d in sb if d and min(d) < 70],
         lambda c: -min(in_image(c[0], 'sailboat')))
    ya = [(c, in_image(c[0], 'yacht')) for c in S
          if 'yacht' in c[1]['cls_fov']]
    take('yacht', [c for c, d in ya if d],
         lambda c: (c[0]['daynight'] == 'day',
                    -min(in_image(c[0], 'yacht'))))
    take('open_water',
         [c for c in day if 1 <= c[1]['nf'] <= 3 and c[1]['n'] <= 4
          and min(d for _, d, _ in c[1]['fov']) > 60],
         lambda c: c[1]['far'])
    return out


def draw(f, title, path):
    cam = f['images'][CAM]
    img = cv2.imread(os.path.join(ROOT, 'dataset', cam['img_path']))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if f['daynight'] == 'night':
        img = (255 * (img / 255.0) ** 0.5).astype(np.uint8)
    H, W = img.shape[:2]
    pts = np.fromfile(os.path.join(ROOT, 'dataset',
                                   f['lidar_points']['lidar_path']),
                      np.float32).reshape(-1, 4)

    # image (2048 x 1080) and a square BEV of the same height, 0.15 in gap
    fh, top = 5.4, 0.86
    ph = fh * top
    iw = ph * W / H
    fw = iw + ph + 0.35
    fig = plt.figure(figsize=(fw, fh))
    ax_i = fig.add_axes([0.1 / fw, 0.03, iw / fw, top])
    ax_b = fig.add_axes([(0.25 + iw) / fw, 0.03, ph / fw, top])

    # ---- camera view
    ax_i.imshow(img)
    ax_i.set_xlim(0, W)
    ax_i.set_ylim(H, 0)
    ax_i.axis('off')
    smallest = None
    placed = []  # label boxes (u0, v0, u1, v1), drawn left to right
    for i in f['instances']:
        if not i['in_fov']:
            continue
        b = i['bbox_3d']
        uv, z = project(corners(b), cam)
        if (z < 1).any():
            continue
        col = COLORS[i['bbox_label_3d']]
        for a, c in EDGES:
            ax_i.plot(uv[[a, c], 0], uv[[a, c], 1], color=col, lw=1.4,
                      solid_capstyle='round')
        d = math.hypot(b[0], b[1])
        u0, v0 = uv[:, 0].min(), uv[:, 1].min()
        v0 = max(v0, 38.0)  # keep the label inside the image
        lab = (u0, v0 - 34, u0 + 125, v0 - 4)
        free = all(lab[2] < q[0] or lab[0] > q[2] or lab[3] < q[1] or
                   lab[1] > q[3] for q in placed)
        if 0 <= u0 < W and 0 <= v0 < H and free:
            placed.append(lab)
            ax_i.text(u0, v0 - 6, f'{CLASSES[i["bbox_label_3d"]]} {d:.0f} m',
                      color='white', fontsize=7.5, va='bottom',
                      bbox=dict(facecolor='black', alpha=0.55, pad=1.2,
                                lw=0))
        wpx = uv[:, 0].max() - u0
        if smallest is None or wpx < smallest[0]:
            smallest = (wpx, uv)
    # zoom inset on the smallest projected box when it is tiny
    if smallest is not None and smallest[0] < 45:
        uv = smallest[1]
        cu, cv_ = uv[:, 0].mean(), uv[:, 1].mean()
        r = max(40, 1.6 * max(np.ptp(uv[:, 0]), np.ptp(uv[:, 1])))
        # on the side away from the target, along the bottom (sea)
        ins = ax_i.inset_axes([0.02 if cu > W / 2 else 0.73, 0.03, 0.25,
                               0.32])
        ins.imshow(img)
        ins.set_xlim(cu - r * 1.6, cu + r * 1.6)
        ins.set_ylim(cv_ + r, cv_ - r)
        for i in f['instances']:
            if not i['in_fov']:
                continue
            q, z = project(corners(i['bbox_3d']), cam)
            if (z < 1).any():
                continue
            for a, c in EDGES:
                ins.plot(q[[a, c], 0], q[[a, c], 1],
                         color=COLORS[i['bbox_label_3d']], lw=1.4)
        ins.set_xticks([])
        ins.set_yticks([])
        for s in ins.spines.values():
            s.set_edgecolor('white')
            s.set_linewidth(1.5)
        ax_i.indicate_inset_zoom(ins, edgecolor='white', alpha=0.9)

    # ---- BEV
    R = 160
    keep = (np.abs(pts[:, 0]) < R) & (np.abs(pts[:, 1]) < R)
    p = pts[keep]
    # LiDAR x (forward) up, y (port) left
    ax_b.scatter(-p[:, 1], p[:, 0], s=0.6, c='#52514c', lw=0,
                 rasterized=True)
    for rr in (50, 100, 150):
        ax_b.add_patch(plt.Circle((0, 0), rr, fill=False, color='#c9c8c1',
                                  lw=0.6, ls='--'))
        ax_b.text(rr * 0.71 + 2, rr * 0.71, f'{rr} m', color='#7a7972',
                  fontsize=7)
    # camera view wedge from the left camera's horizontal FOV
    K = np.asarray(cam['cam2img'])
    T = np.asarray(cam['lidar2cam'])
    Rc = T[:3, :3]
    for u in (0, W):
        ray = Rc.T @ np.array([(u - K[0, 2]) / K[0, 0], 0, 1.0])
        ray = ray[:2] / np.linalg.norm(ray[:2]) * R * 1.5
        ax_b.plot([0, -ray[1]], [0, ray[0]], color='#7a7972', lw=0.8,
                  ls=':')
    for i in f['instances']:
        b = i['bbox_3d']
        c4 = corners(b)[:4]
        col = COLORS[i['bbox_label_3d']]
        lw = 1.4 if i['in_fov'] else 0.9
        xs, ys = -c4[[0, 1, 2, 3, 0], 1], c4[[0, 1, 2, 3, 0], 0]
        ax_b.plot(xs, ys, color=col, lw=lw)
        # heading tick: centre -> bow
        bx, by = b[0] + math.cos(b[6]) * b[3] / 2, \
            b[1] + math.sin(b[6]) * b[3] / 2
        ax_b.plot([-b[1], -by], [b[0], bx], color=col, lw=lw)
    ax_b.plot(0, 0, marker='^', color='#0b0b0b', ms=7)
    ax_b.set_xlim(-R, R)
    ax_b.set_ylim(-R, R)
    ax_b.set_aspect('equal')
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    for s in ax_b.spines.values():
        s.set_edgecolor('#c9c8c1')
    present = sorted({i['bbox_label_3d'] for i in f['instances']})
    ax_b.legend([Line2D([], [], color=COLORS[k], lw=2) for k in present],
                [CLASSES[k] for k in present], loc='lower right',
                fontsize=8, frameon=True, framealpha=0.9)

    st = frame_stats(f)
    fig.text(0.1 / fw, 0.94,
             f'{title} — {f["scene_name"]}, {f["daynight"]}, '
             f'{st["n"]} boxes ({st["nf"]} in camera view)',
             fontsize=12, color='#0b0b0b')
    fig.text((0.25 + iw) / fw, 0.895, 'LiDAR BEV (±160 m; dotted: camera view; '
             'thin: outside camera view)', fontsize=8.5, color='#52514c')
    fig.text(0.1 / fw, 0.895, 'Left camera (raw' + (
        ', brightened' if f['daynight'] == 'night' else '') +
        '), GT 3D boxes projected',
             fontsize=8.5, color='#52514c')
    fig.savefig(path + '.png', dpi=170)
    fig.savefig(path + '.pdf')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', default=os.path.join(
        ROOT, 'projects', 'Maritime3D', 'figs', 'samples'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    used, sel = set(), {}
    order = [args.split] + [s for s in ('val', 'train') if s != args.split]
    for sp in order:
        frames = pickle.load(open(os.path.join(
            ROOT, 'dataset', 'infos', 'detection',
            f'maritime_infos_{sp}.pkl'), 'rb'))['data_list']
        want = set(TITLES) - set(sel)
        for k, f in select(frames, used, want).items():
            sel[k] = (sp, f)
        if len(sel) == len(TITLES):
            break
    rows = []
    for k in TITLES:
        if k not in sel:
            print('no frame for', k)
            continue
        sp, f = sel[k]
        name = f'{k}_{sp}_{f["scene_name"]}_{f["sample_idx"]}'
        draw(f, TITLES[k], os.path.join(args.out, name))
        st = frame_stats(f)
        rows.append((k, name, sp, f['scene_name'], f['sample_idx'],
                     f['daynight'], st['n'], st['nf'],
                     ', '.join(sorted(st['cls_fov'])), st['far']))
        print(rows[-1])
    with open(os.path.join(args.out, f'index_{args.split}.tsv'), 'w') as fh:
        fh.write('category\tfile\tsplit\tscene\tsample_idx\tdaynight\tboxes\t'
                 'in_fov\tclasses_in_fov\tfarthest_in_fov_m\n')
        for r in rows:
            fh.write('\t'.join(str(x) for x in r) + '\n')


if __name__ == '__main__':
    main()
