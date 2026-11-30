"""PointPillars LCOD fix: coarser pillars (voxel 0.25 m).

The 0.175 x 0.18 m run (lcod_pointpillars) plateaus: loss_cls sticks at
~0.6, only close/dense classes (catamaran, ferry) learn, distant sparse
classes (motorboat @ ~100 m, pile, SUP) never score above 0.2 despite
healthy anchor assignment (per-class positives 10-210 per frame, max IoU
0.4-0.9, verified by monkey-patching Max3DIoUAssigner.assign).

Main structural difference vs the converging maritime-5class-v5 recipe:
v5 pools 0.3125 m pillars (0.098 m^2/pillar) vs 0.0315 m^2 here.  Sparse
far targets spread over ~2.5x more pillars, each with ~1 point, and the
fixed-stride 2D backbone sees ~1.8x fewer metres of context.  Coarsen to
0.25 m (196/0.25=784, 180/0.25=720, both divisible by the 8x backbone
stride), matching the v5 pillar density regime.  Everything else
(anchors, assigners, losses, lr, schedule) is unchanged from
pointpillars_lcod.py.
"""

_base_ = ['./pointpillars_lcod.py']

voxel_size = [0.25, 0.25, 12.0]
grid_size = [784, 720, 1]

model = dict(
    data_preprocessor=dict(
        voxel_layer=dict(voxel_size=voxel_size)),
    voxel_encoder=dict(voxel_size=voxel_size),
    middle_encoder=dict(output_shape=grid_size[:2]))
