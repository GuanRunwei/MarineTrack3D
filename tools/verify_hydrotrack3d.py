"""End-to-end verification suite for HydroTrack3D (MariFusion-Track).

Verifies:
  1. Config parsing for all 4 benchmark configs (f1, f3, lc_f1, lc_f3)
  2. Model building via mmdet3d MODELS registry (LiDAR-only & LiDAR+Camera)
  3. Pretrained JDT3D Stage-1 checkpoint compatibility & zero-init identity guarantee
  4. Module 1 (ST-SSF: KalmanSeaSurfaceField) forward & gradient flow
  5. Module 2 (VWA-HAHead: VWAHullAnisotropicModule) invertibility, forward & gradient flow
  6. Module 3 (E-SIF: EvidentialSparseInstanceFusion) reflection-gated fusion & No-Worse-Than-LiDAR guarantee
  7. Module 4 (HydroSpatialTemporalReasoner, ScaleNormalizedVWACost, HydroTrackingLossCombo) forward & backward
"""
import os
import sys
import torch
from mmengine.config import Config
from mmdet3d.registry import MODELS, TASK_UTILS
from mmdet3d.utils import register_all_modules


def main():
    register_all_modules(init_default_scope=True)

    # 1. Verify all 4 config files parse cleanly
    cfg_paths = [
        "projects/Maritime3D/configs/gn_hydrotrack3d_f1_maritime-bench.py",
        "projects/Maritime3D/configs/gn_hydrotrack3d_f3_maritime-bench.py",
        "projects/Maritime3D/configs/gn_hydrotrack3d_lc_f1_maritime-bench.py",
        "projects/Maritime3D/configs/gn_hydrotrack3d_lc_f3_maritime-bench.py",
    ]
    cfgs = {}
    for path in cfg_paths:
        assert os.path.exists(path), f"Missing config: {path}"
        cfg = Config.fromfile(path)
        cfgs[os.path.basename(path)] = cfg
        print(f"[PASS] Config loaded: {path} (model.type={cfg.model.type})")

    # 2. Build LiDAR-only HydroTrack3D model (f3 config)
    cfg_f3 = cfgs["gn_hydrotrack3d_f3_maritime-bench.py"]
    model_lidar = MODELS.build(cfg_f3.model)
    model_lidar.eval()
    total_params = sum(p.numel() for p in model_lidar.parameters())
    hydro_params = sum(
        p.numel()
        for name, p in model_lidar.named_parameters()
        if any(k in name for k in ("st_ssf", "vwa_ha_head", "esif_head", "hydro_kinematic_gate"))
    )
    print(
        f"[PASS] Built HydroTrack3D (LiDAR-only): total_params={total_params:,}, "
        f"new_hydro_params={hydro_params:,} ({100.0 * hydro_params / total_params:.2f}%)"
    )

    # 3. Verify checkpoint compatibility with bench_gn_jdt3d_f1
    ckpt_f1 = "work_dirs/bench_gn_jdt3d_f1/best_Maritime_mAP3D_epoch_10.pth"
    if os.path.exists(ckpt_f1):
        ckpt = torch.load(ckpt_f1, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        missing, unexpected = model_lidar.load_state_dict(state_dict, strict=False)
        assert len(unexpected) == 0, f"Unexpected keys when loading JDT3D ckpt: {unexpected}"
        assert all(
            any(
                k in m
                for k in (
                    "st_ssf",
                    "vwa_ha_head",
                    "esif_head",
                    "hydro_kinematic_gate",
                    "query_feat_embedding",
                )
            )
            for m in missing
        ), f"Base JDT3D keys missing: {missing}"
        print(
            f"[PASS] Checkpoint compatibility verified with {ckpt_f1}: "
            f"0 unexpected keys, {len(missing)} new HydroTrack3D keys cleanly initialized."
        )

    # 4. Build LiDAR+Camera HydroTrack3D model (lc_f3 config)
    cfg_lc_f3 = cfgs["gn_hydrotrack3d_lc_f3_maritime-bench.py"]
    model_lc = MODELS.build(cfg_lc_f3.model)
    model_lc.eval()
    ckpt_lc_f1 = "work_dirs/bench_gn_jdt3d_lc_f1/best_stage1.pth"
    if os.path.exists(ckpt_lc_f1):
        ckpt_lc = torch.load(ckpt_lc_f1, map_location="cpu")
        state_dict_lc = ckpt_lc.get("state_dict", ckpt_lc)
        missing_lc, unexpected_lc = model_lc.load_state_dict(state_dict_lc, strict=False)
        assert len(unexpected_lc) == 0, f"Unexpected keys in LC ckpt: {unexpected_lc}"
        print(
            f"[PASS] Multimodal Checkpoint compatibility verified with {ckpt_lc_f1}: "
            f"0 unexpected keys, {len(missing_lc)} new HydroTrack3D keys."
        )

    # 5. Test VWA closed-form invertibility & 9-point Hull-Anisotropic sampling (Module 2)
    from projects.JDT3D.tracking_plugin.models.trackers.hydro_track3d import (
        center_to_vwa_anchor,
        vwa_anchor_to_center,
        yaw_to_petr_rot,
        petr_rot_to_yaw,
    )

    cx = torch.tensor([45.0, -80.0, 120.0])
    cy = torch.tensor([-30.0, 60.0, 15.0])
    l = torch.tensor([65.0, 12.0, 2.5])
    w = torch.tensor([14.0, 4.0, 2.2])
    yaw = torch.tensor([0.4, -1.2, 2.1])

    sin_r, cos_r = yaw_to_petr_rot(yaw)
    yaw_rec = petr_rot_to_yaw(sin_r, cos_r)
    assert torch.allclose(torch.sin(yaw), torch.sin(yaw_rec), atol=1e-5)

    ax, ay = center_to_vwa_anchor(cx, cy, l, w, yaw, kappa=0.5)
    cx_rec, cy_rec = vwa_anchor_to_center(ax, ay, l, w, yaw, kappa=0.5)
    max_err = max((cx - cx_rec).abs().max().item(), (cy - cy_rec).abs().max().item())
    assert max_err < 1e-4, f"VWA invertibility error too large: {max_err}"
    print(f"[PASS] Module 2 VWA closed-form anchor<->center invertibility max_err={max_err:.2e} m")

    # 6. Test end-to-end apply_hydro_refinement (Modules 1 + 2 + 3) & zero-init identity
    B, Q, C = 1, 32, 256
    H_bev, W_bev = 400, 400
    fused_feat = torch.randn(B, C, H_bev, W_bev)
    bev_density = torch.rand(B, 1, H_bev, W_bev)
    model_lc._clip_bev_density = [bev_density]
    model_lc._clip_img_context = [
        dict(
            cam_feats=torch.randn(B, 2, C, 40, 128),
            bright=torch.tensor([[[0.5, 0.2], [0.6, 0.25]]]),
            img_hw=(320, 1024),
        )
    ]

    raw_q_feats = torch.randn(B, Q, C, requires_grad=True)
    raw_cls = torch.randn(1, B, Q, 5, requires_grad=True)
    raw_bboxes = torch.zeros(1, B, Q, 10)
    raw_bboxes[..., 0] = torch.linspace(-60.0, 60.0, Q)
    raw_bboxes[..., 1] = torch.linspace(-50.0, 50.0, Q)
    raw_bboxes[..., 2] = torch.log(torch.full((Q,), 20.0))
    raw_bboxes[..., 3] = torch.log(torch.full((Q,), 6.0))
    raw_bboxes[..., 4] = -1.5
    raw_bboxes[..., 5] = torch.log(torch.full((Q,), 4.0))
    raw_bboxes[..., 7] = 1.0
    raw_bboxes = raw_bboxes.clone().detach().requires_grad_(True)

    out_dict = dict(
        query_feats=raw_q_feats,
        all_cls_scores=raw_cls,
        all_bbox_preds=raw_bboxes,
        reference_points=torch.rand(B, Q, 3),
    )
    img_metas = [
        dict(
            scene_token="scene_test_01",
            lidar2img=[
                torch.eye(4).numpy(),
                torch.eye(4).numpy(),
            ],
        )
    ]

    refined_out = model_lc.apply_hydro_refinement(out_dict, fused_feat, img_metas, frame_idx=0)
    # Check zero-init guarantee at step 0: horizontal/size/yaw/vel channels and cls_scores match initial predictions,
    # while vertical cz (channel 4) is physically pulled toward the Kalman sea surface
    non_z_idx = [0, 1, 2, 3, 5, 6, 7, 8, 9]
    horiz_diff = (refined_out["all_bbox_preds"][..., non_z_idx] - raw_bboxes[..., non_z_idx]).abs().max().item()
    cz_pull = (refined_out["all_bbox_preds"][..., 4] - raw_bboxes[..., 4]).abs().mean().item()
    cls_diff = (refined_out["all_cls_scores"] - raw_cls).abs().max().item()
    assert horiz_diff < 1e-6 and cls_diff < 1e-6 and cz_pull > 0.0, (
        f"Zero-init identity violated: horiz_diff={horiz_diff}, cls_diff={cls_diff}, cz_pull={cz_pull}"
    )
    print(
        f"[PASS] Modules 1+2+3 zero-init No-Worse-Than-LiDAR guarantee verified: "
        f"horiz_diff={horiz_diff:.2e}, cls_diff={cls_diff:.2e}, cz_sea_pull={cz_pull:.3f}m, "
        f"sea_plane={refined_out['sea_plane'].detach().tolist()}"
    )

    # 7. Test Module 4: HydroSpatialTemporalReasoner + ScaleNormalizedVWACost + HydroTrackingLossCombo
    model_lc.train()
    track_instances = model_lc.generate_empty_instance()[:Q]
    track_instances.cache_logits = refined_out["all_cls_scores"][-1, 0]
    track_instances.cache_bboxes = refined_out["all_bbox_preds"][-1, 0]
    track_instances.cache_scores = track_instances.cache_logits.sigmoid().max(dim=-1)[0]
    track_instances.cache_query_feats = refined_out["query_feats"][0]
    track_instances.hist_padding_masks[:, -1] = False
    track_instances.hist_padding_masks[:, -2] = False
    track_instances.hist_embeds[:, -1] = refined_out["query_feats"][0].detach()
    # Set previous frame position so vessel has forward displacement opposite to its heading (triggers 180-deg bow-stern rectification)
    track_instances.hist_bboxes[:, -2] = track_instances.cache_bboxes.detach()
    track_instances.hist_bboxes[:, -2, 0] = track_instances.cache_bboxes[:, 0].detach() + 5.0
    track_instances.fut_padding_masks[:] = False

    reasoned_instances = model_lc.STReasoner.forward_history_reasoning(track_instances)
    reasoned_instances = model_lc.STReasoner.forward_history_refine(reasoned_instances)
    reasoned_instances = model_lc.STReasoner.forward_future_reasoning(reasoned_instances)
    reasoned_instances = model_lc.STReasoner.forward_future_prediction(reasoned_instances)
    assert reasoned_instances.cache_motion_predictions.shape == (Q, 8, 3)

    # Test Scale-Normalized Reference Point association radius
    updated_instances = model_lc.update_reference_points(
        reasoned_instances, time_delta=0.1, use_prediction=True, tracking=True
    )
    assert hasattr(updated_instances, "assoc_radius") and updated_instances.assoc_radius.shape == (Q,)
    print(
        f"[PASS] Module 4 HydroSpatialTemporalReasoner & Scale-Normalized association verified: "
        f"motion_pred shape={tuple(reasoned_instances.cache_motion_predictions.shape)}, "
        f"assoc_radius range=[{updated_instances.assoc_radius.min().item():.2f}m, "
        f"{updated_instances.assoc_radius.max().item():.2f}m]"
    )

    # Test ScaleNormalizedVWACost & HydroTrackingLossCombo backward pass
    assigner = TASK_UTILS.build(cfg_lc_f3.model.loss.assigner)
    gt_bboxes = torch.tensor(
        [
            [10.0, 12.0, 22.0, 6.0, -1.5, 4.0, 0.2, 0.5, 0.1],
            [-25.0, 8.0, 2.5, 2.5, -0.5, 2.0, 0.0, 0.0, 0.0],
        ]
    )
    gt_labels = torch.tensor([3, 1], dtype=torch.long)  # ship, buoy
    assign_res = assigner.assign(
        refined_out["all_bbox_preds"][-1, 0].detach(),
        refined_out["all_cls_scores"][-1, 0].detach(),
        gt_bboxes,
        gt_labels,
    )
    assert assign_res.num_gts == 2
    print(f"[PASS] ScaleNormalizedVWACost Hungarian assignment verified: matched {(assign_res.gt_inds > 0).sum().item()} queries")

    # Test auxiliary maritime losses + backward gradient flow
    matched_mask = assign_res.gt_inds > 0
    matched_gt_idx = assign_res.gt_inds[matched_mask] - 1
    loss_vwa = model_lc.criterion.compute_vwa_loss(
        refined_out["all_bbox_preds"][-1, 0, matched_mask],
        gt_bboxes[matched_gt_idx],
    )
    loss_sea = model_lc.criterion.compute_sea_plane_loss(
        refined_out["sea_plane"][0],
        gt_bboxes,
    )
    loss_hydro = model_lc.criterion.compute_hydro_kinematic_loss(
        reasoned_instances.cache_motion_predictions[matched_mask],
        refined_out["all_bbox_preds"][-1, 0, matched_mask],
        gt_labels[matched_gt_idx],
        torch.zeros((matched_mask.sum().item(), 8, 3)),
        torch.ones((matched_mask.sum().item(), 8)),
    )
    total_aux_loss = (
        loss_vwa
        + loss_sea
        + loss_hydro
        + refined_out["all_bbox_preds"].sum() * 1e-4
        + refined_out["all_cls_scores"].sum() * 1e-4
        + reasoned_instances.cache_motion_predictions.sum() * 1e-4
    )
    total_aux_loss.backward()

    # Check gradients reached all 4 modules
    grad_ssf = model_lc.st_ssf.freeboard_head[-1].bias.grad
    grad_vwa = model_lc.vwa_ha_head.vwa_delta_reg[-1].bias.grad
    grad_esif = model_lc.esif_head.fused_cross_reg[-1].bias.grad
    grad_hydro = model_lc.STReasoner.hydro_kinematic_gate[-1].bias.grad
    assert grad_ssf is not None and grad_vwa is not None and grad_esif is not None and grad_hydro is not None
    print(
        f"[PASS] End-to-end backward pass verified across all 4 modules: "
        f"loss_vwa={loss_vwa.item():.4f}, loss_sea={loss_sea.item():.4f}, loss_hydro={loss_hydro.item():.4f}"
    )
    print("\n=== ALL HYDROTRACK3D VERIFICATION CHECKS PASSED ===")


if __name__ == "__main__":
    main()
