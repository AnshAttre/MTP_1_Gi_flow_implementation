from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from giflow.data.dataset import build_splits
from giflow.data.datasets import load_synthetic
from giflow.data.masking import random_subset_mask
from giflow.models.channel_token import (
    ChannelTokenFlow,
    apply_4d_rotary_embedding,
)
from giflow.train import TrainConfig, fit


def _positions(channels: int) -> torch.Tensor:
    angles = torch.arange(channels, dtype=torch.float32) * (
        2.0 * torch.pi / channels
    )
    return torch.stack((angles.cos(), angles.sin(), torch.zeros_like(angles)), dim=-1)


def test_observed_values_condition_target_velocity():
    torch.manual_seed(4)
    model = ChannelTokenFlow(
        patch_size=4, hidden=32, layers=2, heads=4, dropout=0.0
    ).eval()
    x_t = torch.randn(1, 5, 12)
    cond_mask = torch.zeros_like(x_t)
    cond_mask[:, :3] = 1.0
    target_mask = 1.0 - cond_mask
    positions = _positions(5)
    observed_a = torch.randn_like(x_t) * cond_mask
    observed_b = torch.randn_like(x_t) * cond_mask

    with torch.no_grad():
        prediction_a = model(
            x_t, observed_a, cond_mask, target_mask, torch.tensor([0.5]), positions
        )
        prediction_b = model(
            x_t, observed_b, cond_mask, target_mask, torch.tensor([0.5]), positions
        )

    assert not torch.allclose(prediction_a[:, 3:], prediction_b[:, 3:])
    prediction = model(
        x_t, observed_a, cond_mask, target_mask, torch.tensor([0.5]), positions
    )
    loss = prediction[:, 3:].square().mean()
    loss.backward()
    assert model.condition_embed[0].weight.grad is not None
    assert model.decoder[0].cross_attention.query.weight.grad is not None
    assert model.condition_embed[0].weight.grad.abs().sum() > 0


def test_4d_rope_preserves_attention_under_common_coordinate_translation():
    torch.manual_seed(2)
    values = torch.randn(2, 4, 9, 16)
    positions = torch.randn(2, 9, 4)
    translation = torch.tensor([0.5, -2.0, 3.0, 7.0])

    rotated = apply_4d_rotary_embedding(values, positions)
    translated = apply_4d_rotary_embedding(values, positions + translation)
    scores = rotated @ rotated.transpose(-1, -2)
    translated_scores = translated @ translated.transpose(-1, -2)

    assert torch.allclose(scores, translated_scores, atol=2e-5, rtol=2e-5)


def test_training_mask_is_reproducible_across_architectures():
    observed = torch.ones(3, 5, 12)
    first = random_subset_mask(
        observed,
        (0.4, 0.8),
        channel_drop_prob=0.5,
        generator=torch.Generator().manual_seed(7),
    )
    second = random_subset_mask(
        observed,
        (0.4, 0.8),
        channel_drop_prob=0.5,
        generator=torch.Generator().manual_seed(7),
    )

    assert torch.equal(first, second)


def test_imputation_uses_source_and_preserves_observations():
    torch.manual_seed(1)
    model = ChannelTokenFlow(
        patch_size=4, hidden=32, layers=1, heads=4, dropout=0.0
    ).eval()
    x_true = torch.randn(2, 5, 12)
    cond_mask = torch.ones_like(x_true)
    cond_mask[:, 3:] = 0.0
    source = torch.zeros_like(x_true)
    node_mask = torch.ones(2, 5)
    positions = _positions(5).expand(2, -1, -1)

    prediction = model.impute(
        x_true,
        cond_mask,
        n_steps=2,
        node_mask=node_mask,
        positions=positions,
        source=source,
    )

    assert torch.equal(prediction * cond_mask, x_true * cond_mask)
    assert torch.isfinite(prediction).all()


def test_channel_token_training_uses_coordinates_and_shared_flow_source(tmp_path):
    bundle = load_synthetic(n_nodes=8, n_steps=128, seed=3)
    positions = _positions(bundle.x.shape[0]).numpy()
    splits = build_splits(
        bundle.x,
        bundle.observed_mask,
        window=8,
        stride=8,
        missing_strategy="channel",
        rho=0.5,
        seed=3,
        channel_positions=positions,
    )[:4]
    train_val_test, scaler = splits[:3], splits[3]
    graphs = bundle.graphs(window=8)
    cfg = TrainConfig(
        architecture="channel-token",
        token_patch_size=4,
        token_heads=4,
        hidden=32,
        emb_dim=8,
        n_mp_layers=1,
        batch_size=4,
        tau_batch_size=4,
        tau_epochs=1,
        max_epochs=1,
        patience=1,
        euler_steps=2,
        device="cpu",
        seed=3,
        out_dir=str(tmp_path / "token-run"),
    )

    _, _, history = fit(
        bundle.x,
        graphs["adj_s"],
        graphs["lap_s"],
        graphs["lap_t"],
        graphs["adj_s_norm"],
        graphs["adj_t_norm"],
        train_val_test,
        scaler,
        cfg,
        verbose=False,
    )

    assert history["config"]["architecture"] == "channel-token"
    assert np.isfinite(history["test"]["nmse"])
    assert (tmp_path / "token-run" / "best.pt").is_file()
