"""TransFusion-LC: the image fusion of the original TransFusion paper.

The repository only has TransFusion-L (LiDAR) and BEVFusion (camera features
lifted to BEV and concatenated with the LiDAR BEV). TransFusion-LC fuses the
two modalities differently, at the level of object queries:

1. **Image-guided query initialisation.** The image feature map is collapsed
   along its height (max) to one feature per image column; every BEV cell is
   projected onto the camera (at the water-surface height ``bev_z``) and
   receives the feature of the column it falls in. The result is added to the
   LiDAR BEV feature and a second dense heatmap is predicted from it; the
   proposals are picked from the mean of the two heatmaps and both are
   supervised (``loss_heatmap_img``).
2. **Image fusion decoder layer.** After the LiDAR decoder layer each query
   predicts a box; its 8 corners and centre are projected onto both cameras,
   the image features at these 9 points x N cameras are gathered and the
   query cross-attends to them (a learned "no image evidence" token keeps the
   softmax defined when nothing is visible). A second prediction head then
   refines the box.

Differences to the paper, deliberate: the paper lets each BEV cell attend over
all image columns with a learned positional prior, here the column is looked
up from the calibrated geometry (the ray is known); the paper's spatially
modulated cross-attention over the whole projected box is replaced by 9
sampled points. Both keep the structure LiDAR-first, image-as-refinement.
The image branch is zero-initialised, so training starts from the LiDAR-only
TransFusion-L.
"""
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mmdet3d.registry import MODELS
from mmdet3d.structures import LiDARInstance3DBoxes
from projects.BEVFusion.bevfusion import BEVFusion, TransFusionHead
from projects.BEVFusion.bevfusion.transfusion_head import clip_sigmoid


def _project(pts, lidar2img, img_aug, lidar_aug, stride):
    """Project points of the augmented LiDAR frame to feature-map pixels.

    pts: [B, P, 3]; lidar2img, img_aug: [B, N, 4, 4]; lidar_aug: [B, 4, 4].
    Returns uv [B, N, P, 2] (x = column, y = row of the stride-s feature map)
    and depth [B, N, P], mirroring BaseDepthTransform.
    """
    B, P, _ = pts.shape
    ones = pts.new_ones(B, P, 1)
    p = torch.cat([pts, ones], -1)  # B,P,4
    p = torch.einsum('bij,bpj->bpi', torch.inverse(lidar_aug), p)
    cam = torch.einsum('bnij,bpj->bnpi', lidar2img, p)  # B,N,P,4
    depth = cam[..., 2]
    uv = cam[..., :2] / depth.clamp(min=1e-5).unsqueeze(-1)
    uv = (torch.einsum('bnij,bnpj->bnpi', img_aug[..., :2, :2], uv) +
          img_aug[..., :2, 3].unsqueeze(2))
    return uv / stride, depth


@MODELS.register_module()
class TransFusionLCHead(TransFusionHead):
    """TransFusionHead with image-guided queries and an image fusion layer."""

    def __init__(self,
                 img_channels=256,
                 img_stride=8,
                 bev_z=-1.0,
                 fusion_heads=8,
                 **kwargs):
        super().__init__(**kwargs)
        assert self.num_decoder_layers >= 2, 'LiDAR layer(s) + fusion layer'
        hid = kwargs.get('hidden_channel', 128)
        self.img_stride = img_stride
        self.bev_z = bev_z
        # the last decoder is replaced by the image fusion layer
        self.decoder = self.decoder[:-1]
        self.img_proj = nn.Sequential(
            nn.Conv2d(img_channels, hid, 1), nn.BatchNorm2d(hid), nn.ReLU(),
            nn.Conv2d(hid, hid, 1))
        self.bev_img_conv = nn.Sequential(
            nn.Conv2d(hid, hid, 3, padding=1), nn.BatchNorm2d(hid),
            nn.ReLU(), nn.Conv2d(hid, hid, 1))
        self.heatmap_head_img = nn.Sequential(
            nn.Conv2d(hid, hid, 3, padding=1), nn.BatchNorm2d(hid),
            nn.ReLU(), nn.Conv2d(hid, self.num_classes, 3, padding=1))
        self.pt_embed = nn.Parameter(torch.zeros(2 * 9, hid))
        nn.init.normal_(self.pt_embed, std=0.02)
        self.null_token = nn.Parameter(torch.zeros(1, 1, hid))
        self.fusion_attn = nn.MultiheadAttention(
            hid, fusion_heads, dropout=0.1, batch_first=True)
        self.fusion_norm1 = nn.LayerNorm(hid)
        self.fusion_ffn = nn.Sequential(
            nn.Linear(hid, 2 * hid), nn.ReLU(inplace=True),
            nn.Dropout(0.1), nn.Linear(2 * hid, hid))
        self.fusion_norm2 = nn.LayerNorm(hid)
        # start as LiDAR-only: image terms contribute zero at init
        nn.init.zeros_(self.bev_img_conv[-1].weight)
        nn.init.zeros_(self.bev_img_conv[-1].bias)
        nn.init.zeros_(self.fusion_ffn[-1].weight)
        nn.init.zeros_(self.fusion_ffn[-1].bias)
        self._ctx = None
        self._last_heatmap = None
        voxel = self.test_cfg['voxel_size']
        self._cell = self.test_cfg['out_size_factor']
        self._vox = voxel
        self._pc0 = self.test_cfg['pc_range']
        self._gx = self.test_cfg['grid_size'][0] // self._cell
        self._gy = self.test_cfg['grid_size'][1] // self._cell
        self._bev_xy = None

    # --------------------------------------------------------------- context
    def set_context(self, img_feat, lidar2img, img_aug, lidar_aug):
        """img_feat [B,N,C,H,W]; matrices as in the BEVFusion view transform."""
        self._ctx = dict(
            img_feat=img_feat, lidar2img=lidar2img, img_aug=img_aug,
            lidar_aug=lidar_aug)

    def _grid_to_xy(self, g):
        """grid units (index + 0.5, as bev_pos / 'center') -> metres."""
        x = g[..., 0] * self._cell * self._vox[0] + self._pc0[0]
        y = g[..., 1] * self._cell * self._vox[1] + self._pc0[1]
        return torch.stack([x, y], -1)

    # --------------------------------------------------------------- pieces
    def _bev_image_feature(self, img_proj, bev_pos):
        """[B, C, gx*gy]: image column feature under every BEV cell."""
        c = self._ctx
        B, N, C, H, W = img_proj.shape
        col = img_proj.max(3).values.reshape(B * N, C, 1, W)  # collapse H
        xy = self._grid_to_xy(bev_pos)  # B,P,2
        z = xy.new_full(xy.shape[:2] + (1,), self.bev_z)
        uv, depth = _project(
            torch.cat([xy, z], -1), c['lidar2img'], c['img_aug'],
            c['lidar_aug'], self.img_stride)
        valid = ((depth > 0.5) & (uv[..., 0] >= 0) & (uv[..., 0] <= W - 1) &
                 (uv[..., 1] >= 0) & (uv[..., 1] <= H - 1))
        gx = (uv[..., 0] / max(W - 1, 1)) * 2 - 1  # B,N,P
        grid = torch.stack([gx, torch.zeros_like(gx)], -1).reshape(
            B * N, 1, -1, 2)
        s = F.grid_sample(col, grid, align_corners=True,
                          padding_mode='border')  # BN,C,1,P
        s = s.reshape(B, N, C, -1) * valid.unsqueeze(2).to(s.dtype)
        return s.sum(1)

    def _box_points(self, center, height, dim, rot):
        """9 projection points per query: 8 corners + centre, [B,P,9,3]."""
        B, _, P = center.shape
        xy = self._grid_to_xy(center.permute(0, 2, 1))  # B,P,2
        d = dim.detach().exp().permute(0, 2, 1)  # B,P,3
        zc = height.detach().permute(0, 2, 1)  # B,P,1 gravity centre
        yaw = torch.atan2(rot[:, 0], rot[:, 1]).detach().unsqueeze(-1)
        box = torch.cat([xy.detach(), zc - d[..., 2:3] * 0.5, d, yaw],
                        -1).reshape(-1, 7).float()
        corners = LiDARInstance3DBoxes(box, box_dim=7).corners  # BP,8,3
        ctr = torch.cat([xy.detach(), zc], -1).reshape(-1, 1, 3).float()
        return torch.cat([corners, ctr], 1).reshape(B, P, 9, 3)

    def _fusion_layer(self, query_feat, img_proj, center, height, dim, rot):
        """query_feat [B,C,P] -> refined [B,C,P] with image evidence."""
        c = self._ctx
        B, N, C, H, W = img_proj.shape
        pts = self._box_points(center, height, dim, rot)  # B,P,9,3
        P = pts.shape[1]
        uv, depth = _project(
            pts.reshape(B, P * 9, 3), c['lidar2img'], c['img_aug'],
            c['lidar_aug'], self.img_stride)  # B,N,P*9,2
        valid = ((depth > 0.5) & (uv[..., 0] >= 0) & (uv[..., 0] <= W - 1) &
                 (uv[..., 1] >= 0) & (uv[..., 1] <= H - 1))
        gxy = torch.stack([uv[..., 0] / max(W - 1, 1),
                           uv[..., 1] / max(H - 1, 1)], -1) * 2 - 1
        samp = F.grid_sample(
            img_proj.reshape(B * N, C, H, W),
            gxy.reshape(B * N, 1, P * 9, 2).to(img_proj.dtype),
            align_corners=True, padding_mode='border')  # BN,C,1,P*9
        samp = samp.reshape(B, N, C, P, 9).permute(0, 3, 1, 4, 2)  # B,P,N,9,C
        tok = samp.reshape(B, P, N * 9, C) + self.pt_embed[:N * 9]
        mask = valid.reshape(B, N, P, 9).permute(0, 2, 1, 3).reshape(
            B, P, N * 9)
        tok = tok.reshape(B * P, N * 9, C)
        tok = torch.cat([self.null_token.expand(B * P, 1, C), tok], 1)
        pad = torch.cat([mask.new_ones(B * P, 1),
                         mask.reshape(B * P, N * 9)], 1)
        q = query_feat.permute(0, 2, 1).reshape(B * P, 1, C)
        att, _ = self.fusion_attn(q, tok, tok, key_padding_mask=~pad)
        q = self.fusion_norm1(q + att)
        q = self.fusion_norm2(q + self.fusion_ffn(q))
        return q.reshape(B, P, C).permute(0, 2, 1)

    # --------------------------------------------------------------- forward
    def forward_single(self, inputs, metas):
        assert self._ctx is not None, 'call set_context() first'
        B = inputs.shape[0]
        fusion_feat = self.shared_conv(inputs)
        gx, gy = fusion_feat.shape[-2:]
        flat = fusion_feat.view(B, fusion_feat.shape[1], -1)
        bev_pos = self.bev_pos.repeat(B, 1, 1).to(fusion_feat.device)

        img_feat = self._ctx['img_feat']
        b, n, c, h, w = img_feat.shape
        img_proj = self.img_proj(img_feat.reshape(b * n, c, h, w)).reshape(
            b, n, -1, h, w)
        bev_img = self._bev_image_feature(img_proj, bev_pos)
        bev_img = bev_img.view(B, -1, gx, gy)
        img_bev_feat = fusion_feat + self.bev_img_conv(bev_img)

        with torch.autocast('cuda', enabled=False):
            dense_heatmap = self.heatmap_head(fusion_feat.float())
            dense_heatmap_img = self.heatmap_head_img(img_bev_feat.float())
        heatmap = (dense_heatmap.detach().sigmoid() +
                   dense_heatmap_img.detach().sigmoid()) / 2
        pad = self.nms_kernel_size // 2
        local_max = torch.zeros_like(heatmap)
        local_max[:, :, pad:(-pad), pad:(-pad)] = F.max_pool2d(
            heatmap, kernel_size=self.nms_kernel_size, stride=1, padding=0)
        heatmap = (heatmap * (heatmap == local_max)).view(
            B, heatmap.shape[1], -1)

        top = heatmap.view(B, -1).argsort(
            dim=-1, descending=True)[..., :self.num_proposals]
        top_cls = top // heatmap.shape[-1]
        top_idx = top % heatmap.shape[-1]
        # queries come from the image-enhanced BEV feature
        flat_img = img_bev_feat.reshape(B, img_bev_feat.shape[1], -1)
        query_feat = flat_img.gather(
            index=top_idx[:, None, :].expand(-1, flat_img.shape[1], -1),
            dim=-1)
        self.query_labels = top_cls
        one_hot = F.one_hot(top_cls, num_classes=self.num_classes).permute(
            0, 2, 1)
        query_feat = query_feat + self.class_encoding(one_hot.float())
        query_pos = bev_pos.gather(
            index=top_idx[:, None, :].permute(0, 2, 1).expand(
                -1, -1, bev_pos.shape[-1]), dim=1)

        ret_dicts = []
        for i in range(self.num_decoder_layers):
            if i < len(self.decoder):
                query_feat = self.decoder[i](
                    query_feat, key=flat, query_pos=query_pos,
                    key_pos=bev_pos)
            else:  # image fusion layer, on the previous layer's boxes
                prev = ret_dicts[-1]
                query_feat = self._fusion_layer(
                    query_feat, img_proj, prev['center'], prev['height'],
                    prev['dim'], prev['rot'])
            res = self.prediction_heads[i](query_feat)
            res['center'] = res['center'] + query_pos.permute(0, 2, 1)
            ret_dicts.append(res)
            query_pos = res['center'].detach().clone().permute(0, 2, 1)

        ret_dicts[0]['query_heatmap_score'] = heatmap.gather(
            index=top_idx[:, None, :].expand(-1, self.num_classes, -1), dim=-1)
        ret_dicts[0]['dense_heatmap'] = dense_heatmap
        ret_dicts[0]['dense_heatmap_img'] = dense_heatmap_img
        if self.auxiliary is False:
            return [ret_dicts[-1]]
        out = {}
        skip = ('dense_heatmap', 'dense_heatmap_img', 'query_heatmap_score')
        for k in ret_dicts[0]:
            out[k] = (ret_dicts[0][k] if k in skip else torch.cat(
                [r[k] for r in ret_dicts], dim=-1))
        return [out]

    # ------------------------------------------------------------------ loss
    def get_targets(self, batch_gt_instances_3d, preds_dict):
        out = super().get_targets(batch_gt_instances_3d, preds_dict)
        self._last_heatmap = out[-1]
        return out

    def loss_by_feat(self, preds_dicts, batch_gt_instances_3d, *args,
                     **kwargs):
        loss = super().loss_by_feat(preds_dicts, batch_gt_instances_3d, *args,
                                    **kwargs)
        hm = self._last_heatmap
        loss['loss_heatmap_img'] = self.loss_heatmap(
            clip_sigmoid(preds_dicts[0][0]['dense_heatmap_img']).float(),
            hm.float(), avg_factor=max(hm.eq(1).float().sum().item(), 1))
        return loss


@MODELS.register_module()
class TransFusionLC(BEVFusion):
    """BEVFusion's data path with the TransFusion-LC head: no view transform
    and no ConvFuser, the head receives the LiDAR BEV feature plus the image
    feature map (through ``bbox_head.set_context``)."""

    def extract_feat(self, batch_inputs_dict, batch_input_metas, **kwargs):
        imgs = batch_inputs_dict['imgs'].contiguous()
        l2i, aug, laug = [], [], []
        for meta in batch_input_metas:
            l2i.append(meta['lidar2img'])
            aug.append(meta.get('img_aug_matrix', np.eye(4)))
            laug.append(meta.get('lidar_aug_matrix', np.eye(4)))
        l2i = imgs.new_tensor(np.asarray(l2i))
        aug = imgs.new_tensor(np.asarray(aug))
        laug = imgs.new_tensor(np.asarray(laug))

        B, N, C, H, W = imgs.shape
        x = self.img_neck(self.img_backbone(imgs.view(B * N, C, H, W)))
        if not isinstance(x, torch.Tensor):
            x = x[0]
        x = x.view(B, N, *x.shape[1:])

        if (self.training and self.cam_dropout > 0
                and torch.rand(1).item() < self.cam_dropout):
            x = x * 0.0  # keep the graph: DDP needs grads
        self.bbox_head.set_context(x, l2i, aug, laug)

        pts = self.extract_pts_feat(batch_inputs_dict)
        pts = self.pts_backbone(pts)
        return self.pts_neck(pts)
