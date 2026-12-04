"""Coordinate-aware channel-window token flow model."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(values: torch.Tensor, dim: int) -> torch.Tensor:
    if dim % 2:
        raise ValueError("embedding dimension must be even")
    positions = values[..., None]
    scales = torch.exp(
        torch.arange(0, dim, 2, device=values.device, dtype=values.dtype)
        * (-math.log(10000.0) / dim)
    )
    angles = positions * scales
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


def apply_4d_rotary_embedding(
    values: torch.Tensor,
    positions: torch.Tensor,
    theta: float = 10000.0,
) -> torch.Tensor:
    """Rotate attention features independently by electrode xyz and coarse time."""
    head_dim = values.shape[-1]
    rotary_dim = (head_dim // 8) * 8
    if rotary_dim == 0:
        raise ValueError("attention head dimension must be at least 8 for 4D RoPE")
    if positions.shape[-1] != 4:
        raise ValueError("4D RoPE positions must end with (x, y, z, time)")

    axis_dim = rotary_dim // 4
    pair_count = axis_dim // 2
    result = values.clone()
    frequencies = torch.arange(pair_count, device=values.device, dtype=torch.float32)
    frequencies = theta ** (-frequencies / max(pair_count, 1))
    for axis in range(4):
        start = axis * axis_dim
        end = start + axis_dim
        component = values[..., start:end].float().reshape(
            *values.shape[:-1], pair_count, 2
        )
        angle = positions[..., axis].float().unsqueeze(1).unsqueeze(-1)
        angle = angle * frequencies.view(1, 1, 1, pair_count)
        even, odd = component.unbind(dim=-1)
        rotated = torch.stack(
            (even * angle.cos() - odd * angle.sin(),
             even * angle.sin() + odd * angle.cos()),
            dim=-1,
        ).flatten(-2)
        result[..., start:end] = rotated.to(dtype=values.dtype)
    return result


class RotaryAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden dimension must be divisible by attention heads")
        if hidden // heads < 8:
            raise ValueError("each attention head needs at least 8 features for 4D RoPE")
        self.heads = heads
        self.head_dim = hidden // heads
        self.dropout = float(dropout)
        self.query = nn.Linear(hidden, hidden)
        self.key_value = nn.Linear(hidden, 2 * hidden)
        self.output = nn.Linear(hidden, hidden)

    def forward(
        self,
        query: torch.Tensor,
        query_positions: torch.Tensor,
        context: torch.Tensor,
        context_positions: torch.Tensor,
        context_valid: torch.Tensor,
    ) -> torch.Tensor:
        batch, query_length, hidden = query.shape
        context_length = context.shape[1]
        q = self.query(query).reshape(
            batch, query_length, self.heads, self.head_dim
        ).transpose(1, 2)
        key_value = self.key_value(context).reshape(
            batch, context_length, 2, self.heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        k, v = key_value.unbind(dim=0)
        q = apply_4d_rotary_embedding(q, query_positions)
        k = apply_4d_rotary_embedding(k, context_positions)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=context_valid[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, query_length, hidden)
        return self.output(attended)


class TokenEncoderBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float):
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden)
        self.attention = RotaryAttention(hidden, heads, dropout)
        self.feedforward_norm = nn.LayerNorm(hidden)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
            nn.Dropout(dropout),
        )

    def forward(self, tokens, positions, valid):
        normalized = self.attention_norm(tokens)
        tokens = tokens + self.attention(
            normalized, positions, normalized, positions, valid
        )
        tokens = tokens + self.feedforward(self.feedforward_norm(tokens))
        return tokens * valid.unsqueeze(-1)


class TokenDecoderBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float):
        super().__init__()
        self.self_norm = nn.LayerNorm(hidden)
        self.self_attention = RotaryAttention(hidden, heads, dropout)
        self.cross_query_norm = nn.LayerNorm(hidden)
        self.cross_context_norm = nn.LayerNorm(hidden)
        self.cross_attention = RotaryAttention(hidden, heads, dropout)
        self.feedforward_norm = nn.LayerNorm(hidden)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
            nn.Dropout(dropout),
        )

    def forward(self, tokens, positions, valid, condition, condition_valid):
        normalized = self.self_norm(tokens)
        tokens = tokens + self.self_attention(
            normalized, positions, normalized, positions, valid
        )
        tokens = tokens + self.cross_attention(
            self.cross_query_norm(tokens),
            positions,
            self.cross_context_norm(condition),
            positions,
            condition_valid,
        )
        tokens = tokens + self.feedforward(self.feedforward_norm(tokens))
        return tokens * valid.unsqueeze(-1)


class ChannelTokenFlow(nn.Module):
    """Rectified flow over coordinate-aware channel-window EEG tokens."""

    def __init__(
        self,
        patch_size: int,
        hidden: int = 128,
        layers: int = 4,
        heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        if patch_size <= 0:
            raise ValueError("patch_size must be positive")
        if layers <= 0:
            raise ValueError("layers must be positive")
        if hidden % 2:
            raise ValueError("hidden dimension must be even for the flow-time embedding")
        if hidden % heads:
            raise ValueError("hidden dimension must be divisible by attention heads")
        if hidden // heads < 8:
            raise ValueError("each attention head needs at least 8 features for 4D RoPE")
        self.patch_size = int(patch_size)
        self.hidden = hidden
        self.condition_embed = nn.Sequential(
            nn.Linear(2 * patch_size, hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )
        self.state_embed = nn.Sequential(
            nn.Linear(patch_size, hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )
        self.mask_embed = nn.Embedding(4, hidden)
        self.time_embed = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.encoder = nn.ModuleList(
            [TokenEncoderBlock(hidden, heads, dropout) for _ in range(layers)]
        )
        self.decoder = nn.ModuleList(
            [TokenDecoderBlock(hidden, heads, dropout) for _ in range(layers)]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, patch_size),
        )

    def _patches(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        batch, channels, samples = x.shape
        if samples % self.patch_size:
            raise ValueError("window length must be divisible by patch_size")
        patches = samples // self.patch_size
        x = x.reshape(batch, channels, patches, self.patch_size)
        x = x.permute(0, 2, 1, 3).reshape(
            batch, patches * channels, self.patch_size
        )
        return x, patches

    def _token_positions(
        self,
        positions: torch.Tensor | None,
        batch: int,
        channels: int,
        patches: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if positions is None:
            raise ValueError(
                "channel-token architecture requires 3D electrode coordinates"
            )
        if positions.ndim == 2:
            positions = positions.unsqueeze(0).expand(batch, -1, -1)
        if positions.shape != (batch, channels, 3):
            raise ValueError("positions must have shape (batch, channels, 3)")
        if not torch.isfinite(positions).all():
            raise ValueError("electrode coordinates must be finite")
        positions = positions.to(device=device, dtype=dtype)

        # Dataset coordinates are unit-normalized; map each spatial axis to
        # the same 0..50 bin range used by the paper's 4D RoPE.
        spatial = (positions + 1.0) * 25.0
        spatial = spatial[:, None, :, :].expand(-1, patches, -1, -1)
        time = torch.arange(patches, device=device, dtype=dtype)
        time = time.view(1, patches, 1, 1).expand(batch, -1, channels, -1)
        coordinates = torch.cat((spatial, time), dim=-1)
        return coordinates.reshape(batch, patches * channels, 4)

    def forward(
        self,
        x_t: torch.Tensor,
        x_cond: torch.Tensor,
        cond_mask: torch.Tensor,
        target_mask: torch.Tensor,
        flow_time: torch.Tensor,
        positions: torch.Tensor | None = None,
        node_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_tokens, patches = self._patches(x_t)
        cond_tokens, _ = self._patches(x_cond)
        mask_tokens, _ = self._patches(cond_mask)
        target_tokens, _ = self._patches(target_mask)
        batch, channels, _ = x_t.shape
        token_positions = self._token_positions(
            positions, batch, channels, patches, x_t.device, x_t.dtype
        )
        if node_mask is None:
            node_valid = torch.ones(
                batch, channels, device=x_t.device, dtype=torch.bool
            )
        else:
            node_valid = node_mask.to(device=x_t.device).bool()
            if node_valid.shape != (batch, channels):
                raise ValueError("node_mask must have shape (batch, channels)")
        token_valid = node_valid[:, None, :].expand(-1, patches, -1).reshape(
            batch, patches * channels
        )

        visible = mask_tokens.sum(dim=-1) > 0
        targeted = target_tokens.sum(dim=-1) > 0
        mask_state = visible.long() + 2 * targeted.long()
        condition_input = torch.cat((cond_tokens, mask_tokens), dim=-1)
        condition = self.condition_embed(condition_input)
        condition = condition + self.mask_embed(visible.long())
        condition = condition * token_valid.unsqueeze(-1)
        for layer in self.encoder:
            condition = layer(condition, token_positions, token_valid)

        noisy = self.state_embed(x_tokens) + self.mask_embed(mask_state)
        time_features = self.time_embed(
            sinusoidal_embedding(flow_time.to(dtype=x_t.dtype), self.hidden)
        )
        noisy = noisy + time_features[:, None, :]
        noisy = noisy * token_valid.unsqueeze(-1)
        for layer in self.decoder:
            noisy = layer(noisy, token_positions, token_valid, condition, token_valid)

        velocity = self.out_proj(noisy) * token_valid.unsqueeze(-1)
        return self._unpatch(velocity, channels)

    def _unpatch(self, tokens: torch.Tensor, channels: int) -> torch.Tensor:
        batch, length, patch_size = tokens.shape
        patches = length // channels
        tokens = tokens.reshape(batch, patches, channels, patch_size)
        return tokens.permute(0, 2, 1, 3).reshape(
            batch, channels, patches * patch_size
        )

    def loss(
        self,
        x_true: torch.Tensor,
        cond_mask: torch.Tensor,
        target_mask: torch.Tensor,
        timestamps: torch.Tensor | None = None,
        node_mask: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        return_components: bool = False,
        source: torch.Tensor | None = None,
        preservation_weight: float = 0.1,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch = x_true.shape[0]
        x_cond = x_true * cond_mask
        x0 = torch.randn_like(x_true) if source is None else source
        if x0.shape != x_true.shape:
            raise ValueError("source must have the same shape as x_true")
        flow_time = torch.rand(
            batch,
            device=x_true.device,
            dtype=x_true.dtype,
            generator=generator,
        )
        t = flow_time[:, None, None]
        x_t = (1.0 - t) * x0 + t * x_true
        target_velocity = x_true - x0
        predicted_velocity = self.forward(
            x_t, x_cond, cond_mask, target_mask, flow_time, positions, node_mask
        )
        target = target_mask.to(dtype=x_true.dtype)
        denom = target.sum().clamp_min(1.0)
        flow_loss = (((predicted_velocity - target_velocity) * target) ** 2).sum() / denom
        endpoint = x_t + (1.0 - t) * predicted_velocity
        cond_denom = cond_mask.sum().clamp_min(1.0)
        preservation_loss = (((endpoint - x_true) * cond_mask) ** 2).sum() / cond_denom
        total = flow_loss + preservation_weight * preservation_loss
        components = {
            "flow_loss": flow_loss,
            "preservation_loss": preservation_loss,
            "residual_loss": x_true.new_zeros(()),
            "smm_regularization": x_true.new_zeros(()),
        }
        return (total, components) if return_components else total

    @torch.no_grad()
    def impute(
        self,
        x_true: torch.Tensor,
        cond_mask: torch.Tensor,
        n_steps: int = 20,
        timestamps: torch.Tensor | None = None,
        node_mask: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        source: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if n_steps < 1:
            raise ValueError("n_steps must be positive")
        x_cond = x_true * cond_mask
        target_mask = 1.0 - cond_mask
        if node_mask is not None:
            target_mask = target_mask * node_mask[:, :, None]
        if source is None:
            x = torch.randn_like(x_true)
        else:
            if source.shape != x_true.shape:
                raise ValueError("source must have the same shape as x_true")
            x = source.clone()
        for step in range(n_steps):
            flow_time = torch.full(
                (x.shape[0],),
                step / n_steps,
                device=x.device,
                dtype=x.dtype,
            )
            velocity = self.forward(
                x, x_cond, cond_mask, target_mask, flow_time, positions, node_mask
            )
            x = x + velocity * (1.0 / n_steps)
        result = torch.where(cond_mask > 0, x_cond, x)
        if node_mask is not None:
            result = result * node_mask[:, :, None]
        return result
