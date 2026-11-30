import math

import torch
import torch.nn.functional as F
from mmcv.ops.multi_scale_deform_attn import (
    MultiScaleDeformableAttnFunction, multi_scale_deformable_attn_pytorch)
from torch import nn


class LocalTemporalTransformer(nn.Module):
    """Single-level local BEV attention with persistent temporal updates.

    Args:
        embed_dims (int): Feature channel dimension. Default: 256.
        num_heads (int): Number of attention heads. Default: 8.
        num_points (int): Number of sampling locations shared by all heads for
            each query. Default: 8.
        ffn_dims (int): Hidden dimension of the query feed-forward network.
            Default: 1024.
        dropout (float): Dropout probability. Default: 0.1.
        pc_range (sequence[float], optional): Metric BEV range in
            ``[xmin, ymin, zmin, xmax, ymax, zmax]`` order. It is required for
            non-empty inputs so that metric sizes and uncertainties can be
            converted to normalized BEV offsets.
    """

    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 num_points=8,
                 ffn_dims=1024,
                 dropout=0.1,
                 pc_range=None):
        super().__init__()
        if embed_dims <= 0 or num_heads <= 0 or num_points <= 0:
            raise ValueError('embed_dims, num_heads and num_points must be positive')
        if embed_dims % num_heads != 0:
            raise ValueError('embed_dims must be divisible by num_heads')
        if ffn_dims <= 0:
            raise ValueError('ffn_dims must be positive')

        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_points = num_points
        self.im2col_step = 64

        if pc_range is not None:
            pc_range = torch.as_tensor(pc_range, dtype=torch.float32).detach()
            if pc_range.numel() != 6:
                raise ValueError('pc_range must contain exactly six values')
            pc_range = pc_range.reshape(6).clone()
            if not torch.isfinite(pc_range).all():
                raise ValueError('pc_range must contain only finite values')
            if (pc_range[3:] <= pc_range[:3]).any():
                raise ValueError('pc_range maxima must be greater than minima')
        self.register_buffer('pc_range', pc_range)

        self.sampling_offsets = nn.Linear(embed_dims, num_points * 2)
        self.attention_weights = nn.Linear(embed_dims,
                                           num_heads * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)

        self.std_scale = nn.Parameter(
            torch.tensor(math.log(math.expm1(1.0))))
        self.age_scale = nn.Parameter(
            torch.tensor(math.log(math.expm1(0.1))))

        self.gru_cell = nn.GRUCell(embed_dims, embed_dims)
        self.birth_proj = nn.Linear(embed_dims, embed_dims)

        self.self_attention = nn.MultiheadAttention(
            embed_dims, num_heads, dropout=dropout, batch_first=True)
        self.self_attention_norm = nn.LayerNorm(embed_dims)
        self.ffn_norm = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_dims), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(ffn_dims, embed_dims))
        self.dropout = nn.Dropout(dropout)

        self._init_sampling_offsets()

    def _init_sampling_offsets(self):
        point_indices = torch.arange(self.num_points, dtype=torch.float32)
        angles = point_indices * (2 * math.pi / self.num_points)
        offsets = 0.5 * torch.stack((angles.cos(), angles.sin()), dim=-1)
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(offsets.reshape(-1))

    def forward(self,
                bev,
                query_features,
                reference_xy,
                box_sizes,
                yaw,
                position_std,
                age,
                is_track,
                track_states=None):
        """Update birth and track queries from one BEV feature level.

        Args:
            bev (Tensor): BEV features with shape ``[B, C, H, W]``.
            query_features (Tensor): Birth BEV features or initial track
                features with shape ``[B, N, C]``.
            reference_xy (Tensor): Normalized BEV centers with shape
                ``[B, N, 2]`` in xy order.
            box_sizes (Tensor): Metric length and width with shape
                ``[B, N, 2]``.
            yaw (Tensor): BEV heading in radians with shape ``[B, N]``.
            position_std (Tensor): Metric positional standard deviations with
                shape ``[B, N, 2]``.
            age (Tensor): Consecutive unreliably observed frame counts with
                shape ``[B, N]``.
            is_track (BoolTensor): Track/birth routing mask with shape
                ``[B, N]``. True selects the GRU track update.
            track_states (Tensor, optional): Persistent states with shape
                ``[B, N, C]``. If None, ``query_features`` is used as the GRU
                state.

        Returns:
            dict: ``query_features`` has shape ``[B, N, C]``;
            ``observation_features`` has shape ``[B, N, C]``;
            ``sampling_locations`` has shape ``[B, N, K, 2]`` and contains
            normalized xy coordinates shared across heads;
            ``attention_weights`` has shape ``[B, N, num_heads, K]`` and is
            normalized over K independently for every head. Sampling
            coordinates are not clipped, allowing zero-padded out-of-BEV
            observations and preserving gradients near the boundary.
        """
        if bev.dim() != 4 or bev.size(1) != self.embed_dims:
            raise ValueError('bev must have shape [B, embed_dims, H, W]')
        batch_size, _, height, width = bev.shape
        if (query_features.dim() != 3
                or query_features.size(0) != batch_size
                or query_features.size(2) != self.embed_dims):
            raise ValueError(
                'query_features must have shape [B, N, embed_dims]')
        num_queries = query_features.size(1)

        expected_shapes = {
            'reference_xy': (batch_size, num_queries, 2),
            'box_sizes': (batch_size, num_queries, 2),
            'yaw': (batch_size, num_queries),
            'position_std': (batch_size, num_queries, 2),
            'age': (batch_size, num_queries),
            'is_track': (batch_size, num_queries),
        }
        for name, tensor in (('reference_xy', reference_xy),
                             ('box_sizes', box_sizes), ('yaw', yaw),
                             ('position_std', position_std), ('age', age),
                             ('is_track', is_track)):
            if tuple(tensor.shape) != expected_shapes[name]:
                raise ValueError(f'{name} has an invalid shape')
        if is_track.dtype != torch.bool:
            raise TypeError('is_track must be a boolean tensor')
        if track_states is not None and tuple(
                track_states.shape) != tuple(query_features.shape):
            raise ValueError(
                'track_states must have the same shape as query_features')

        if num_queries == 0:
            return dict(
                query_features=query_features,
                observation_features=query_features,
                sampling_locations=query_features.new_empty(
                    batch_size, 0, self.num_points, 2),
                attention_weights=query_features.new_empty(
                    batch_size, 0, self.num_heads, self.num_points))
        if self.pc_range is None:
            raise ValueError(
                'pc_range is required to scale metric sampling offsets')

        sampling_offsets = torch.tanh(
            self.sampling_offsets(query_features)).view(
                batch_size, num_queries, self.num_points, 2)
        uncertainty_scale = F.softplus(self.std_scale)
        age_scale = F.softplus(self.age_scale)
        metric_scale = (box_sizes.clamp_min(0) + uncertainty_scale *
                        position_std.clamp_min(0))
        metric_scale = metric_scale * (
            1 + age_scale * age.clamp_min(0)).unsqueeze(-1)
        local_offsets = sampling_offsets * metric_scale.unsqueeze(2)

        cos_yaw = yaw.cos().unsqueeze(-1)
        sin_yaw = yaw.sin().unsqueeze(-1)
        rotated_offsets = torch.stack(
            (cos_yaw * local_offsets[..., 0] -
             sin_yaw * local_offsets[..., 1],
             sin_yaw * local_offsets[..., 0] +
             cos_yaw * local_offsets[..., 1]),
            dim=-1)
        pc_range = self.pc_range.to(device=bev.device,
                                    dtype=rotated_offsets.dtype)
        bev_extent = pc_range[3:5] - pc_range[:2]
        sampling_locations = reference_xy.unsqueeze(2) + (
            rotated_offsets / bev_extent.view(1, 1, 1, 2))

        attention_weights = self.attention_weights(query_features).view(
            batch_size, num_queries, self.num_heads,
            self.num_points).softmax(-1)
        value = self.value_proj(bev.flatten(2).transpose(1, 2)).view(
            batch_size, height * width, self.num_heads,
            self.embed_dims // self.num_heads)
        spatial_shapes = torch.tensor([[height, width]],
                                      dtype=torch.long,
                                      device=bev.device)
        level_start_index = torch.zeros(1,
                                        dtype=torch.long,
                                        device=bev.device)
        op_sampling_locations = sampling_locations[:, :, None, None, :, :].expand(
            -1, -1, self.num_heads, -1, -1, -1).contiguous()
        op_attention_weights = attention_weights.unsqueeze(3).contiguous()

        if value.is_cuda:
            local_features = MultiScaleDeformableAttnFunction.apply(
                value, spatial_shapes, level_start_index,
                op_sampling_locations, op_attention_weights, self.im2col_step)
        else:
            local_features = multi_scale_deformable_attn_pytorch(
                value, spatial_shapes, op_sampling_locations,
                op_attention_weights)
        observation_features = query_features + self.dropout(
            self.output_proj(local_features))

        if track_states is None:
            track_states = query_features
        track_features = self.gru_cell(
            observation_features.reshape(-1, self.embed_dims),
            track_states.reshape(-1, self.embed_dims)).view(
                batch_size, num_queries, self.embed_dims)
        birth_features = self.birth_proj(observation_features)
        temporal_features = torch.where(is_track.unsqueeze(-1),
                                        track_features, birth_features)

        normed_features = self.self_attention_norm(temporal_features)
        attended_features = self.self_attention(
            normed_features,
            normed_features,
            normed_features,
            need_weights=False)[0]
        temporal_features = temporal_features + self.dropout(
            attended_features)
        output_features = temporal_features + self.dropout(
            self.ffn(self.ffn_norm(temporal_features)))

        return dict(
            query_features=output_features,
            observation_features=observation_features,
            sampling_locations=sampling_locations,
            attention_weights=attention_weights)
