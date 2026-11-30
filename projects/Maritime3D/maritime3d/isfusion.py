"""IS-Fusion (CVPR 2024: Multimodal 3D Object Detection via Hierarchical
Scene- and Instance-Level Fusion) adapted to the Maritime3D benchmark.

Follows the official IS-Fusion architecture (https://github.com/yinjunbo/IS-Fusion):
1. **Hierarchical Scene Fusion (HSF)**:
   - *Point-to-Grid*: Projects up to ``num_points_in_pillar`` 3D LiDAR points
     per occupied BEV pillar onto the multi-view camera feature map (stride 8),
     bilinearly samples camera features, sums over cameras and points per
     pillar to form the camera BEV feature ``img_bev_feats``, and fuses it
     with the LiDAR BEV feature ``lidar_feats`` via ``conv_fusion``.
   - *Grid-to-Region*: Applies 2-shift Window + Shifted-Window Multihead
     Self-Attention (``Grid2RegionBlock``, equivalent to ``SSTInputLayerV2`` +
     ``SSTv2`` on the dense BEV grid with sinusoidal intra-window positional
     embeddings) at both Stage 1 (full BEV resolution) and Stage 2 (1/2 BEV
     resolution).
2. **Instance-Guided Fusion (IGF)**:
   - *Instance Candidate Mining*: Predicts an auxiliary instance heatmap
     ``ins_heatmap`` (supervised by ``loss_heatmap_ins``) and selects the top
     ``instance_num`` candidate instances after 3x3 max-pool NMS.
   - *Local Instance Context Aggregation (``InsContextAtt``)*: 2-layer
     Deformable Transformer (instance-to-instance self-attention +
     multi-scale deformable cross-attention around each instance's 2D BEV
     reference point).
   - *Instance-to-Scene Broadcast (``Instane2SceneAtt``)*: Cross-attention from
     all BEV grid cells to the enriched instance tokens followed by spatial
     context aggregation back into the Stage-1 scene feature map.
3. **Detection Backbone & Head**:
   - ``SECONDV2`` (interleaved with Stage-1 and Stage-2 HSF/IGF) + ``SECONDFPN``
   - ``ISFusionHead`` (subclassing ``TransFusionHead`` with 9-DoF
     ``TransFusionPoseBBoxCoder`` and auxiliary ``loss_heatmap_ins``).
"""
import copy
import math
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from mmcv.cnn import ConvModule, build_conv_layer, build_norm_layer
from mmcv.ops.multi_scale_deform_attn import (
    multi_scale_deformable_attn_pytorch)
from mmengine.model import BaseModule

from mmdet3d.registry import MODELS
from projects.BEVFusion.bevfusion import BEVFusion, TransFusionHead
from projects.BEVFusion.bevfusion.transfusion_head import clip_sigmoid
from .transfusion_lc import _project


class PositionEmbeddingLearned(nn.Module):
    """Absolute learned positional embedding."""

    def __init__(self, input_channel: int, num_pos_feats: int = 128):
        super().__init__()
        self.position_embedding_head = nn.Sequential(
            nn.Conv1d(input_channel, num_pos_feats, kernel_size=1),
            nn.BatchNorm1d(num_pos_feats),
            nn.ReLU(inplace=True),
            nn.Conv1d(num_pos_feats, num_pos_feats, kernel_size=1))

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        xyz = xyz.transpose(1, 2).contiguous()
        return self.position_embedding_head(xyz)


def _get_clones(module: nn.Module, n: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


class MSDeformAttnPyTorch(nn.Module):
    """Single/multi-scale deformable attention (pure PyTorch backend for K=200
    instance queries, avoiding custom C++ op compilation issues)."""

    def __init__(self, d_model=128, n_levels=1, n_heads=8, n_points=16):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points

        self.sampling_offsets = nn.Linear(
            d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(
            d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.constant_(self.sampling_offsets.weight.data, 0.0)
        thetas = torch.arange(
            self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.n_heads, 1, 1, 2).repeat(1, self.n_levels, self.n_points, 1)
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid_init.view(-1))
        nn.init.constant_(self.attention_weights.weight.data, 0.0)
        nn.init.constant_(self.attention_weights.bias.data, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight.data)
        nn.init.constant_(self.value_proj.bias.data, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight.data)
        nn.init.constant_(self.output_proj.bias.data, 0.0)

    def forward(self, query, reference_points, input_flatten,
                input_spatial_shapes):
        """
        query: [B, Q, C]
        reference_points: [B, Q, L, 2] in [0, 1]
        input_flatten: [B, H*W, C]
        input_spatial_shapes: [L, 2]
        """
        B, Len_q, _ = query.shape
        _, Len_in, _ = input_flatten.shape
        value = self.value_proj(input_flatten).view(
            B, Len_in, self.n_heads, self.d_model // self.n_heads)
        sampling_offsets = self.sampling_offsets(query).view(
            B, Len_q, self.n_heads, self.n_levels, self.n_points, 2)
        attention_weights = self.attention_weights(query).view(
            B, Len_q, self.n_heads, self.n_levels * self.n_points)
        attention_weights = F.softmax(attention_weights, -1).view(
            B, Len_q, self.n_heads, self.n_levels, self.n_points)
        offset_normalizer = torch.stack(
            [input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]], -1)
        sampling_locations = (
            reference_points[:, :, None, :, None, :] +
            sampling_offsets / offset_normalizer[None, None, None, :, None, :])
        output = multi_scale_deformable_attn_pytorch(
            value, input_spatial_shapes, sampling_locations, attention_weights)
        return self.output_proj(output)


class DeformableTransformerDecoderLayer(nn.Module):
    """IS-Fusion deformable instance context layer (self-attn + MSDeformAttn +
    FFN)."""

    def __init__(self, d_model=128, d_ffn=128, dropout=0.1, n_levels=1,
                 n_heads=8, n_points=16):
        super().__init__()
        self.cross_attn = MSDeformAttnPyTorch(
            d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, d_ffn)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(self, tgt, query_pos, reference_points, src,
                src_spatial_shapes):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, need_weights=False)[0]
        tgt = self.norm2(tgt + self.dropout2(tgt2))

        tgt2 = self.cross_attn(
            self.with_pos_embed(tgt, query_pos),
            reference_points,
            src,
            src_spatial_shapes)
        tgt = self.norm1(tgt + self.dropout1(tgt2))

        tgt2 = self.linear2(self.dropout3(F.relu(self.linear1(tgt))))
        tgt = self.norm3(tgt + self.dropout4(tgt2))
        return tgt


class InsContextAtt(nn.Module):
    """IS-Fusion Instance Context Attention (2 deformable layers)."""

    def __init__(self, num_layers=2, embed_dims=128, bev_size=400,
                 n_points=16):
        super().__init__()
        self.bev_size = bev_size
        layer = DeformableTransformerDecoderLayer(
            d_model=embed_dims,
            d_ffn=embed_dims,
            dropout=0.1,
            n_levels=1,
            n_heads=8,
            n_points=n_points)
        self.layers = _get_clones(layer, num_layers)
        self.query_pos_embed = PositionEmbeddingLearned(2, embed_dims)
        self.key_pos_embed = PositionEmbeddingLearned(2, embed_dims)

    def forward(self, query_feats, query_pos, bev_pos, scene_feats):
        """
        query_feats: [B, C, K]
        query_pos: [B, K, 2]
        bev_pos: [B, H*W, 2]
        scene_feats: [B, C, H, W]
        """
        scene_feats = scene_feats.permute(0, 1, 3, 2).contiguous()
        _, _, h, w = scene_feats.shape
        bev_pos_norm = bev_pos / self.bev_size
        key_pos = self.key_pos_embed(bev_pos_norm).permute(0, 2, 1)

        output = query_feats.transpose(1, 2).contiguous()  # [B, K, C]
        ref_pts = (query_pos / self.bev_size).clamp(0.0, 1.0)
        query_pos_embed = self.query_pos_embed(ref_pts).permute(0, 2, 1)

        src = scene_feats.flatten(2).transpose(1, 2) + key_pos
        spatial_shapes = torch.tensor(
            [[h, w]], dtype=torch.long, device=src.device)

        for layer in self.layers:
            output = layer(output, query_pos_embed, ref_pts[:, :, None], src,
                           spatial_shapes)
        return output.transpose(1, 2).contiguous()  # [B, C, K]


class Instane2SceneAtt(nn.Module):
    """IS-Fusion Instance-to-Scene Attention."""

    def __init__(self, d_model=128, nhead=8, dropout=0.1):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, query_scene, bs, bev_size):
        """
        query: [B, C, H*W]
        key: [B, C, K]
        query_scene: [B, C, H, W]
        """
        q = query.transpose(1, 2).contiguous()  # [B, H*W, C]
        k = key.transpose(1, 2).contiguous()    # [B, K, C]
        q2 = self.multihead_attn(
            query=q, key=k, value=k, need_weights=False)[0]
        q = self.norm(q + self.dropout(q2)).transpose(1, 2).contiguous()

        query_ins = q.reshape(bs, q.shape[1], bev_size, bev_size)
        scale = float(bev_size) ** -0.5
        attention_weights = torch.matmul(
            query_scene.float(), query_ins.float().transpose(2, 3)) * scale
        attention_weights = F.softmax(attention_weights, dim=-1)
        attended_query_ins = torch.matmul(
            attention_weights, query_ins.float()).to(query_scene.dtype)
        return query_scene + attended_query_ins


class WindowShiftEncoderLayer(nn.Module):
    """Single window attention layer inside ``Grid2RegionBlock`` (matching
    ``SSTv2``'s ``EncoderLayer`` on dense BEV regions)."""

    def __init__(self, d_model: int, nhead: int = 8, dropout: float = 0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, d_model)
        self.linear2 = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """x: [N_win, T, C], pos: [1, T, C]."""
        q = k = x + pos
        x2 = self.self_attn(q, k, value=x, need_weights=False)[0]
        x = self.norm1(x + x2)
        x2 = self.linear2(F.gelu(self.linear1(x)))
        x = self.norm2(x + x2)
        return x


class Grid2RegionBlock(nn.Module):
    """Dense implementation of IS-Fusion's ``SSTInputLayerV2`` + ``SSTv2``
    Grid-to-Region transformer (1 block = non-shifted + shifted window
    self-attention with sinusoidal within-window position embeddings)."""

    def __init__(self, in_channels: int, d_model: int, win_size: int = 6,
                 nhead: int = 8, pos_temperature: float = 1000.0):
        super().__init__()
        self.win_size = win_size
        self.d_model = d_model
        self.pos_temperature = pos_temperature
        self.linear0 = (
            nn.Linear(in_channels, d_model)
            if in_channels != d_model else None)
        self.encoder0 = WindowShiftEncoderLayer(d_model, nhead=nhead)
        self.encoder1 = WindowShiftEncoderLayer(d_model, nhead=nhead)
        self.register_buffer(
            '_win_pos', self._build_window_pos(win_size, d_model,
                                               pos_temperature),
            persistent=False)

    @staticmethod
    def _build_window_pos(win_size: int, feat_dim: int,
                          temp: float) -> torch.Tensor:
        wy = torch.arange(win_size, dtype=torch.float32) - win_size / 2.0
        wx = torch.arange(win_size, dtype=torch.float32) - win_size / 2.0
        yy, xx = torch.meshgrid(wy, wx, indexing='ij')
        x = xx.reshape(-1)
        y = yy.reshape(-1)
        pos_len = feat_dim // 2
        inv_freq = torch.arange(pos_len, dtype=torch.float32)
        inv_freq = temp ** (2 * (inv_freq // 2) / pos_len)
        ex = x[:, None] / inv_freq[None, :]
        ey = y[:, None] / inv_freq[None, :]
        ex = torch.stack([ex[:, 0::2].sin(), ex[:, 1::2].cos()],
                         dim=-1).flatten(1)
        ey = torch.stack([ey[:, 0::2].sin(), ey[:, 1::2].cos()],
                         dim=-1).flatten(1)
        return torch.cat([ex, ey], dim=-1).unsqueeze(0)  # [1, ws*ws, C]

    def _run_win_attn(self, x: torch.Tensor,
                      layer: WindowShiftEncoderLayer) -> torch.Tensor:
        """x: [B, H, W, C], H and W divisible by win_size."""
        B, H, W, C = x.shape
        ws = self.win_size
        nh, nw = H // ws, W // ws
        wins = x.view(B, nh, ws, nw, ws, C).permute(
            0, 1, 3, 2, 4, 5).reshape(B * nh * nw, ws * ws, C)
        pos = self._win_pos.to(dtype=wins.dtype, device=wins.device)
        wins = layer(wins, pos)
        return wins.view(B, nh, nw, ws, ws, C).permute(
            0, 1, 3, 2, 4, 5).reshape(B, H, W, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C_in, H, W] -> [B, d_model, H, W]."""
        B, _, H, W = x.shape
        ws = self.win_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        _, _, Hp, Wp = x.shape
        feat = x.permute(0, 2, 3, 1).contiguous()  # [B, Hp, Wp, C]
        if self.linear0 is not None:
            feat = self.linear0(feat)

        # Shift 0: standard windows
        feat = self._run_win_attn(feat, self.encoder0)
        # Shift 1: shifted windows by ws // 2
        shift = ws // 2
        feat_s = torch.roll(feat, shifts=(-shift, -shift), dims=(1, 2))
        feat_s = self._run_win_attn(feat_s, self.encoder1)
        feat = torch.roll(feat_s, shifts=(shift, shift), dims=(1, 2))

        out = feat.permute(0, 3, 1, 2).contiguous()
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :H, :W].contiguous()
        return out


@MODELS.register_module()
class ISFusionSECONDV2(BaseModule):
    """IS-Fusion ``SECONDV2`` backbone supporting staged execution."""

    def __init__(self,
                 in_channels=128,
                 out_channels=[128, 256],
                 layer_nums=[5, 5],
                 layer_strides=[1, 2],
                 norm_cfg=dict(type='GN', num_groups=32, eps=1e-3),
                 conv_cfg=dict(type='Conv2d', bias=False),
                 init_cfg=dict(type='Kaiming', layer='Conv2d')):
        super().__init__(init_cfg=init_cfg)
        in_filters = [in_channels, *out_channels[:-1]]
        blocks = []
        self.ds_layer = None
        for i, layer_num in enumerate(layer_nums):
            if layer_strides[i] == 2:
                self.ds_layer = nn.Sequential(
                    build_conv_layer(
                        conv_cfg, in_filters[i], out_channels[i], 3,
                        stride=layer_strides[i], padding=1),
                    build_norm_layer(norm_cfg, out_channels[i])[1],
                    nn.ReLU(inplace=True))
                block = []
            else:
                block = [
                    build_conv_layer(
                        conv_cfg, in_filters[i], out_channels[i], 3,
                        stride=layer_strides[i], padding=1),
                    build_norm_layer(norm_cfg, out_channels[i])[1],
                    nn.ReLU(inplace=True),
                ]
            for _ in range(layer_num):
                block.extend([
                    build_conv_layer(
                        conv_cfg, out_channels[i], out_channels[i], 3,
                        padding=1),
                    build_norm_layer(norm_cfg, out_channels[i])[1],
                    nn.ReLU(inplace=True),
                ])
            blocks.append(nn.Sequential(*block))
        self.blocks = nn.ModuleList(blocks)

    def forward_stage1(self, x: torch.Tensor):
        s1 = self.blocks[0](x)
        ds = self.ds_layer(s1)
        return ds, s1

    def forward_stage2(self, x: torch.Tensor):
        return self.blocks[1](x)

    def forward(self, x: torch.Tensor):
        s1 = self.blocks[0](x)
        s2 = self.blocks[1](self.ds_layer(s1))
        return (s1, s2)


@MODELS.register_module()
class ISFusionEncoder(BaseModule):
    """Hierarchical Scene Fusion (HSF) + Instance-Guided Fusion (IGF)."""

    def __init__(self,
                 embed_dims: int = 256,
                 lidar_channels: int = 512,
                 num_classes: int = 5,
                 bev_size: int = 400,
                 num_points_in_pillar: int = 10,
                 instance_num: int = 200,
                 win_size: int = 6,
                 img_stride: int = 8,
                 point_cloud_range: List[float] = [
                     -160.0, -160.0, -8.0, 160.0, 160.0, 24.0],
                 voxel_size: List[float] = [0.1, 0.1, 0.4],
                 out_size_factor: int = 8,
                 norm_cfg: dict = dict(type='GN', num_groups=32, eps=1e-3),
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.embed_dims = embed_dims
        self.lidar_channels = lidar_channels
        self.num_classes = num_classes
        self.bev_size = bev_size
        self.num_points_in_pillar = num_points_in_pillar
        self.instance_num = instance_num
        self.nms_kernel_size = 3
        self.img_stride = img_stride
        self.pc_range = point_cloud_range
        self.pillar_dx = voxel_size[0] * out_size_factor
        self.pillar_dy = voxel_size[1] * out_size_factor

        c_half = embed_dims // 2   # 128
        c_quar = embed_dims // 4   # 64
        gn_quar = (
            dict(type='GN', num_groups=min(16, c_quar), eps=1e-3)
            if norm_cfg.get('type') == 'GN' else norm_cfg)

        self.conv_fusion = ConvModule(
            embed_dims + lidar_channels,
            c_half,
            kernel_size=3,
            padding=1,
            conv_cfg=dict(type='Conv2d'),
            norm_cfg=norm_cfg)

        self.grid2region_att = nn.ModuleList([
            Grid2RegionBlock(c_half, c_half, win_size=win_size, nhead=8),
            Grid2RegionBlock(embed_dims, embed_dims, win_size=win_size,
                             nhead=8),
        ])

        self.register_buffer(
            'bev_pos', self._create_2d_grid(bev_size, bev_size),
            persistent=False)

        self.conv_ins = ConvModule(
            c_half, c_half, kernel_size=3, padding=1,
            conv_cfg=dict(type='Conv2d'), norm_cfg=norm_cfg)
        self.conv_scene = ConvModule(
            c_half, c_half, kernel_size=3, padding=1,
            conv_cfg=dict(type='Conv2d'), norm_cfg=norm_cfg)
        self.conv_heatmap = ConvModule(
            c_half, c_half, kernel_size=3, padding=1,
            conv_cfg=dict(type='Conv2d'), norm_cfg=norm_cfg)
        self.heatmap_head_1 = ConvModule(
            c_half, c_quar, kernel_size=3, padding=1,
            conv_cfg=dict(type='Conv2d'), norm_cfg=gn_quar)
        self.heatmap_head_2 = ConvModule(
            c_quar, c_quar, kernel_size=3, padding=1,
            conv_cfg=dict(type='Conv2d'), norm_cfg=gn_quar)
        self.heatmap_head_3 = nn.Conv2d(
            c_quar, num_classes, kernel_size=3, stride=1, padding=1)
        nn.init.constant_(self.heatmap_head_3.bias, -2.19)

        self.instance_att = InsContextAtt(
            num_layers=2, embed_dims=c_half, bev_size=bev_size, n_points=16)
        self.instance_to_scene_att = Instane2SceneAtt(d_model=c_half)

    @staticmethod
    def _create_2d_grid(x_size: int, y_size: int) -> torch.Tensor:
        batch_x, batch_y = torch.meshgrid(
            torch.linspace(0, x_size - 1, x_size),
            torch.linspace(0, y_size - 1, y_size),
            indexing='ij')
        batch_x = batch_x + 0.5
        batch_y = batch_y + 0.5
        coord_base = torch.cat([batch_x[None], batch_y[None]], dim=0)[None]
        return coord_base.view(1, 2, -1).permute(0, 2, 1).contiguous()

    def point_to_bev_img(self, points: List[torch.Tensor],
                         img_feat: torch.Tensor,
                         lidar2img: torch.Tensor,
                         img_aug: torch.Tensor,
                         lidar_aug: torch.Tensor) -> torch.Tensor:
        """Project up to ``num_points_in_pillar`` 3D points per pillar into
        camera views, sample ``img_feat`` [B, N, C, H, W], and scatter-sum into
        the BEV grid [B, C, gy, gx]."""
        B, N, C, H, W = img_feat.shape
        gx = gy = self.bev_size
        x0, y0, z0, x1, y1, z1 = self.pc_range
        decorated = img_feat.new_zeros((B, C, gy * gx))

        for b in range(B):
            pts = points[b][:, :3].float()
            valid_3d = ((pts[:, 0] >= x0) & (pts[:, 0] < x1) &
                        (pts[:, 1] >= y0) & (pts[:, 1] < y1) &
                        (pts[:, 2] >= z0) & (pts[:, 2] < z1))
            pts = pts[valid_3d]
            if pts.shape[0] == 0:
                continue
            ix = ((pts[:, 0] - x0) / self.pillar_dx).long().clamp(0, gx - 1)
            iy = ((pts[:, 1] - y0) / self.pillar_dy).long().clamp(0, gy - 1)
            pid = iy * gx + ix

            # Keep at most num_points_in_pillar points per BEV pillar
            perm = torch.argsort(pid)
            pid_s = pid[perm]
            _, counts = torch.unique_consecutive(pid_s, return_counts=True)
            starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
            rank = (torch.arange(pid_s.numel(), device=pid.device) -
                    torch.repeat_interleave(starts, counts))
            keep = perm[rank < self.num_points_in_pillar]

            pts_k = pts[keep].unsqueeze(0)  # [1, P, 3]
            pid_k = pid[keep]               # [P]
            P = pts_k.shape[1]

            uv, depth = _project(
                pts_k, lidar2img[b:b + 1], img_aug[b:b + 1],
                lidar_aug[b:b + 1], self.img_stride)  # [1, N, P, 2]
            vis = ((depth > 0.1) & (uv[..., 0] >= 0) & (uv[..., 0] <= W - 1) &
                   (uv[..., 1] >= 0) & (uv[..., 1] <= H - 1))  # [1, N, P]
            gxy = torch.stack([
                (uv[..., 0] / max(W - 1, 1)) * 2 - 1,
                (uv[..., 1] / max(H - 1, 1)) * 2 - 1,
            ], dim=-1).reshape(N, 1, P, 2).to(img_feat.dtype)

            samp = F.grid_sample(
                img_feat[b], gxy, align_corners=True,
                padding_mode='zeros')  # [N, C, 1, P]
            samp = samp.squeeze(2) * vis[0].unsqueeze(1).to(samp.dtype)
            pillar_pt_feat = samp.sum(dim=0)  # [C, P]
            decorated[b].index_add_(1, pid_k, pillar_pt_feat)

        return decorated.view(B, C, gy, gx)

    def instance_fusion(self, bev_feats: torch.Tensor,
                        scene_feats: torch.Tensor):
        bs = bev_feats.shape[0]
        bev_pos = self.bev_pos.repeat(bs, 1, 1).to(bev_feats.device)
        out = bev_feats.permute(0, 1, 3, 2).contiguous()

        with torch.autocast('cuda', enabled=False):
            ins_hm = self.conv_heatmap(out.detach().float())
            ins_hm = self.heatmap_head_1(ins_hm)
            ins_hm = self.heatmap_head_2(ins_hm)
            ins_heatmap = self.heatmap_head_3(ins_hm)

        heatmap = ins_heatmap.detach().sigmoid()
        pad = self.nms_kernel_size // 2
        local_max = torch.zeros_like(heatmap)
        local_max[:, :, pad:(-pad), pad:(-pad)] = F.max_pool2d(
            heatmap, kernel_size=self.nms_kernel_size, stride=1, padding=0)
        heatmap = (heatmap * (heatmap == local_max)).view(
            bs, heatmap.shape[1], -1)

        top_proposals = heatmap.view(bs, -1).argsort(
            dim=-1, descending=True)[..., :self.instance_num]
        top_idx = top_proposals % heatmap.shape[-1]

        query_pos = bev_pos.gather(
            index=top_idx[:, None, :].permute(0, 2, 1).expand(
                -1, -1, bev_pos.shape[-1]),
            dim=1)
        query_pos_new = torch.stack(
            [query_pos[..., 1], query_pos[..., 0]], dim=-1)

        x_scene = self.conv_scene(
            bev_feats.permute(0, 1, 3, 2).contiguous())
        x_scene_flat = x_scene.view(bs, x_scene.shape[1], -1)
        x_ins = x_scene_flat.gather(
            index=top_idx[:, None, :].expand(-1, x_scene.shape[1], -1),
            dim=-1)

        x_ins = self.instance_att(x_ins, query_pos_new, bev_pos, x_scene)
        bev_ins = self.conv_ins(bev_feats).flatten(2, 3)
        if self.training and bev_ins.requires_grad:
            return_features = checkpoint(
                self.instance_to_scene_att,
                bev_ins, x_ins, scene_feats, bs, self.bev_size,
                use_reentrant=False)
        else:
            return_features = self.instance_to_scene_att(
                bev_ins, x_ins, scene_feats, bs, self.bev_size)
        return return_features, ins_heatmap

    def forward(self, points: List[torch.Tensor], img_feat: torch.Tensor,
                lidar_feats: torch.Tensor, lidar2img: torch.Tensor,
                img_aug: torch.Tensor, lidar_aug: torch.Tensor,
                pts_backbone: ISFusionSECONDV2, cam_drop: bool = False):
        img_bev_feats = self.point_to_bev_img(
            points, img_feat, lidar2img, img_aug, lidar_aug)
        if cam_drop:
            img_bev_feats = img_bev_feats * 0.0 + img_feat.sum() * 0.0

        bev_feats = self.conv_fusion(
            torch.cat([img_bev_feats, lidar_feats], dim=1))

        if self.training and bev_feats.requires_grad:
            x1 = checkpoint(
                self.grid2region_att[0], bev_feats, use_reentrant=False)
            x1, ins_hm = self.instance_fusion(bev_feats, x1)
            ds, s1_feat = checkpoint(
                pts_backbone.forward_stage1, x1, use_reentrant=False)
            x2 = checkpoint(
                self.grid2region_att[1], ds, use_reentrant=False)
            s2_feat = checkpoint(
                pts_backbone.forward_stage2, x2, use_reentrant=False)
        else:
            x1 = self.grid2region_att[0](bev_feats)
            x1, ins_hm = self.instance_fusion(bev_feats, x1)
            ds, s1_feat = pts_backbone.forward_stage1(x1)
            x2 = self.grid2region_att[1](ds)
            s2_feat = pts_backbone.forward_stage2(x2)
        return [s1_feat, s2_feat], ins_hm


@MODELS.register_module()
class ISFusionHead(TransFusionHead):
    """TransFusionHead that also supervises ``ins_heatmap`` from IS-Fusion's
    Instance-Guided Fusion module (`loss_heatmap_ins`)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ins_heatmap = None
        self._last_heatmap = None

    def set_ins_heatmap(self, ins_heatmap: Optional[torch.Tensor]):
        self._ins_heatmap = ins_heatmap

    def get_targets(self, batch_gt_instances_3d, preds_dict):
        out = super().get_targets(batch_gt_instances_3d, preds_dict)
        self._last_heatmap = out[-1]
        return out

    def loss_by_feat(self, preds_dicts, batch_gt_instances_3d, *args,
                     **kwargs):
        loss = super().loss_by_feat(preds_dicts, batch_gt_instances_3d, *args,
                                    **kwargs)
        if self._ins_heatmap is not None and self._last_heatmap is not None:
            hm = self._last_heatmap
            loss['loss_heatmap_ins'] = self.loss_heatmap(
                clip_sigmoid(self._ins_heatmap).float(),
                hm.float(),
                avg_factor=max(hm.eq(1).float().sum().item(), 1))
        return loss


@MODELS.register_module()
class ISFusion(BEVFusion):
    """IS-Fusion detector built on top of the Maritime3D / BEVFusion pipeline
    with full 9-DoF box regression support."""

    def __init__(self, isfusion_encoder: dict, **kwargs):
        if torch.cuda.is_available():
            try:
                torch.cuda.set_per_process_memory_fraction(0.40)
            except Exception:
                pass
        super().__init__(**kwargs)
        self.isfusion_encoder = MODELS.build(isfusion_encoder)

    def extract_feat(self, batch_inputs_dict, batch_input_metas, **kwargs):
        imgs = batch_inputs_dict['imgs'].contiguous()
        points = batch_inputs_dict['points']
        l2i, aug, laug = [], [], []
        for meta in batch_input_metas:
            l2i.append(meta['lidar2img'])
            aug.append(meta.get('img_aug_matrix', np.eye(4)))
            laug.append(meta.get('lidar_aug_matrix', np.eye(4)))
        l2i = imgs.new_tensor(np.asarray(l2i))
        aug = imgs.new_tensor(np.asarray(aug))
        laug = imgs.new_tensor(np.asarray(laug))

        B, N, C, H, W = imgs.shape
        img_feats = self.img_neck(
            self.img_backbone(imgs.view(B * N, C, H, W)))
        if not isinstance(img_feats, torch.Tensor):
            img_feats = img_feats[0]
        _, Ci, Hi, Wi = img_feats.shape
        img_feats = img_feats.view(B, N, Ci, Hi, Wi)

        cam_drop = (self.training and self.cam_dropout > 0
                    and torch.rand(1).item() < self.cam_dropout)
        lidar_feats = self.extract_pts_feat(batch_inputs_dict)

        stage_feats, ins_hm = self.isfusion_encoder(
            points, img_feats, lidar_feats, l2i, aug, laug,
            self.pts_backbone, cam_drop=cam_drop)
        self.bbox_head.set_ins_heatmap(ins_hm)
        return self.pts_neck(stage_feats)
