"""Training / evaluation loop for GiFlow (Appendix C.3 protocol).

Adam, max 300 epochs, early stopping on validation NMSE with patience 10,
EMA of the weights with decay 0.9999, Euler solver with 20 steps.
The filtering factors are optimised first (Problem 5) on the training split and
then frozen for training and inference.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .data.dataset import make_loaders
from .data.masking import random_subset_mask
from .metrics import MetricAccumulator
from .models.channel_token import ChannelTokenFlow
from .models.giflow import EMA, GiFlow
from .models.prior import optimize_filtering_factors


@dataclass
class TrainConfig:
    # optimisation (search spaces from Appendix C.3)
    lr: float = 1e-3                  # {0.005, 0.001, 0.0005}
    weight_decay: float = 5e-5        # {0, 5e-4, 5e-5, 5e-3}
    dropout: float = 0.1              # {0, 0.1, 0.2, 0.3}
    n_mp_layers: int = 4              # {2, 4, 6, 8}
    hidden: int = 64                  # {32, 64, 128}
    emb_dim: int = 32
    k_hops: int = 2
    alpha_tau: float = 0.01           # {0.1, 0.01, 0.001, 0.0001}
    batch_size: int = 32
    max_epochs: int = 300
    patience: int = 10
    ema_decay: float = 0.9999
    euler_steps: int = 20
    grad_clip: float = 1.0
    preservation_weight: float = 0.1
    clamp_observed_each_step: bool = False
    # prior
    tau_s_init: float = 1.0
    tau_t_init: float = 1.0
    tau_epochs: int = 100
    tau_lr: float = 0.05
    tau_batch_size: int = 64
    prior_mode: str = "exact"
    prior_order: int = 10
    prior_renormalize: bool = False
    prior_source: str = "heat"            # "fp": feature-propagation source
    blend_fp: bool = False                # also report w*model + (1-w)*FP, w fit on val
    blend_with: str = "fp"                # "source": blend with the flow source X_0 instead
    tta_steps: int = 0                    # >0: per-participant test-time adaptation steps
    tta_lr: float = 1e-4
    max_tau: float | None = 10.0
    min_tau_s: float = 0.0
    min_tau_t: float = 0.0
    normalized_laplacian: bool = False
    # variants
    gaussian_prior: bool = False          # FM-Gauss
    learn_spatial_prior: bool = True      # False -> TFM (temporal-only prior)
    learn_temporal_prior: bool = True     # False -> GFM (spatial-only prior)
    use_spatial_attention: bool = True
    use_temporal_attention: bool = True
    use_propagation: bool = True
    use_srg_guidance: bool = False
    srg_lambda_res: float = 1.0
    architecture: str = "giflow"
    token_patch_size: int = 25
    srg_lambda_smm: float = 0.01
    # training-time extra masking so the model predicts instead of copying
    train_keep_range: tuple = (0.3, 0.9)
    train_channel_drop_prob: float = 0.0
    train_layout_prob: float = 0.0        # per window: hide exactly the eval electrodes
    regression_control: bool = False      # same network as a one-step residual regressor
    adapt_cov_temp: float = 0.0           # >0: per-participant covariance source at test
    token_heads: int = 4
    # misc
    seed: int = 0
    device: str = "cpu"
    num_workers: int = 0
    log_every: int = 1
    eval_every: int = 1
    val_every_steps: int = 0              # >0: validate every N steps and at step 0
    out_dir: str = "runs/default"
    threads: int | None = None


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _timestamps(batch, device):
    ts = batch.get("timestamps")
    return None if ts is None else ts.to(device)


def _blend_reference(model, x_obs, cond_mask, reference: str = "fp"):
    """Non-learned estimate the flow output is blended with: FP, or the flow
    source X_0 (e.g. the fitted heat/FP/KNN mixture). Keeps visible entries."""
    x_cond = x_obs * cond_mask
    if reference == "cov":
        from .data.montage import covariance_interpolate

        return covariance_interpolate(model.cov_k, x_cond, cond_mask)
    if reference == "spline":
        from .data.montage import spline_interpolate

        return spline_interpolate(model.spline_g, x_cond, cond_mask)
    if reference == "source":
        return cond_mask * x_obs + (1.0 - cond_mask) * model.source_sample(x_cond, cond_mask)
    return model.feature_propagation(x_cond, cond_mask)


class FPBlend(torch.nn.Module):
    """Imputer returning w * model + (1 - w) * reference (FP by default).

    Both terms keep the visible entries, so the blend does too.
    """

    def __init__(self, model, weight: float, reference: str = "fp"):
        super().__init__()
        self.model = model
        self.weight = float(weight)
        self.reference = reference

    @torch.no_grad()
    def impute(self, x_obs, cond_mask, node_mask=None, **kw):
        pred = self.model.impute(x_obs, cond_mask, node_mask=node_mask, **kw)
        ref = _blend_reference(self.model, x_obs, cond_mask, self.reference)
        if node_mask is not None:
            ref = ref * node_mask[:, :, None]
        return self.weight * pred + (1.0 - self.weight) * ref


@torch.no_grad()
def fit_blend_weight(model, loader, cfg: TrainConfig, device: str) -> float:
    """Least-squares w for w * model + (1 - w) * FP on the eval entries, in [0, 1].

    Fit on the validation split only, so the test split stays untouched.
    """
    model.eval()
    num, den = 0.0, 0.0
    for batch in loader:
        x_true = batch["x_true"].to(device)
        cond = batch["cond_mask"].to(device)
        ev = batch["eval_mask"].to(device)
        node_mask = batch["node_mask"].to(device)
        pred = model.impute(
            x_true, cond, n_steps=cfg.euler_steps,
            timestamps=_timestamps(batch, device), node_mask=node_mask,
        )
        fp = _blend_reference(model, x_true, cond, cfg.blend_with)
        d = (pred - fp) * ev
        num += float((d * (x_true - fp)).sum())
        den += float((d * d).sum())
    return min(max(num / den, 0.0), 1.0) if den > 0 else 1.0


def optimize_source_mixture(
    model, loader, cfg: TrainConfig, device: str, generator=None,
    epochs: int = 10, lr: float = 0.05, verbose: bool = True,
) -> dict:
    """Fit the per-electrode source weights by minimising the transport cost
    E||X_1 - X_0||^2 on hidden entries (Theorem 3.2), with the heat-kernel
    factors already fixed. Electrodes are hidden as in flow training, so every
    electrode gets a weight, not only the evaluation ones."""
    opt = torch.optim.Adam([model.mix_logits], lr=lr)
    history = []
    for epoch in range(epochs):
        tot, nb = 0.0, 0
        for batch in loader:
            x_true = batch["x_true"].to(device)
            base = batch["cond_mask"].to(device)
            cond = random_subset_mask(
                base, (1.0, 1.0),
                channel_drop_prob=max(cfg.train_channel_drop_prob, 0.5),
                generator=generator,
            )
            hidden = base - cond
            if float(hidden.sum()) == 0:
                continue
            x0 = model.source_mixture(x_true * cond, cond)
            loss = (((x0 - x_true) * hidden) ** 2).sum() / hidden.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        history.append(tot / max(nb, 1))
        if verbose:
            print("  mix-opt epoch %2d  hidden MSE %.4f" % (epoch, history[-1]))
    weights = model.mixture_weights().detach().cpu()
    return {
        "history": history,
        "mean_weights": dict(zip(model.mix_sources, weights.mean(0).tolist())),
        "weights": weights.tolist(),
    }


def score_ensemble(models, splits, scaler, cfg: TrainConfig, device: str,
                   dataset_names=None) -> dict:
    """Test metrics of the mean imputation over `models`, plus its FP blend."""
    from .adapt import EnsembleImputer

    _, val_loader, test_loader = make_loaders(
        splits[0], splits[1], splits[2], cfg.batch_size, cfg.num_workers
    )
    ensemble = EnsembleImputer(models)
    out = {"test": evaluate(ensemble, test_loader, scaler, cfg, device, dataset_names)}
    if cfg.blend_fp:
        weight = fit_blend_weight(ensemble, val_loader, cfg, device)
        out["blend_weight"] = weight
        out["test_blend"] = evaluate(
            FPBlend(ensemble, weight, cfg.blend_with), test_loader, scaler, cfg, device,
            dataset_names,
        )
    return out


@torch.no_grad()
def evaluate(
    model,
    loader,
    scaler,
    cfg: TrainConfig,
    device: str,
    dataset_names=None,
    source_model=None,
) -> dict:
    """Impute the loader's windows and score on the eval mask, in original units."""
    model.eval()
    joint = isinstance(scaler, (list, tuple))
    accumulators = [MetricAccumulator() for _ in scaler] if joint else [MetricAccumulator()]
    subject_accumulators = [dict() for _ in accumulators]
    for batch in loader:
        x_true = batch["x_true"].to(device)
        cond = batch["cond_mask"].to(device)
        ev = batch["eval_mask"].to(device)
        node_mask = batch["node_mask"].to(device)
        positions = batch.get("channel_positions")
        positions = None if positions is None else positions.to(device)
        if cfg.architecture == "channel-token":
            if source_model is None:
                raise ValueError(
                    "channel-token evaluation requires the configured GiFlow source model"
                )
            source = source_model.source_sample(x_true * cond, cond, node_mask)
            pred = model.impute(
                x_true, cond, n_steps=cfg.euler_steps,
                timestamps=_timestamps(batch, device), node_mask=node_mask,
                positions=positions, source=source,
            )
        else:
            pred = model.impute(
                x_true, cond, n_steps=cfg.euler_steps,
                timestamps=_timestamps(batch, device), node_mask=node_mask,
            )
        group_ids = batch.get("group_id")
        if not joint:
            pred_original = scaler.inverse_transform(pred)
            truth_original = scaler.inverse_transform(x_true)
            accumulators[0].update(pred_original, truth_original, ev)
            if group_ids is not None:
                for index, group_id in enumerate(group_ids):
                    accumulator = subject_accumulators[0].setdefault(
                        str(group_id), MetricAccumulator()
                    )
                    accumulator.update(
                        pred_original[index], truth_original[index], ev[index]
                    )
            continue
        ids = batch["dataset_id"].to(device)
        for dataset_id in torch.unique(ids).tolist():
            selected = ids == dataset_id
            dataset_scaler = scaler[dataset_id]
            pred_original = dataset_scaler.inverse_transform(pred[selected])
            truth_original = dataset_scaler.inverse_transform(x_true[selected])
            accumulators[dataset_id].update(
                pred_original, truth_original, ev[selected],
            )
            if group_ids is not None:
                for index in torch.nonzero(selected, as_tuple=False).flatten().tolist():
                    group_id = str(group_ids[index])
                    accumulator = subject_accumulators[dataset_id].setdefault(
                        group_id, MetricAccumulator()
                    )
                    accumulator.update(
                        dataset_scaler.inverse_transform(pred[index]),
                        dataset_scaler.inverse_transform(x_true[index]),
                        ev[index],
                    )
    results = [acc.compute() for acc in accumulators]
    keys = ("pcc", "nmse", "psnr", "snr", "mae", "rmse", "mape")
    names = dataset_names or [str(i) for i in range(len(results))]
    per_subject = {}
    subject_summary = {}
    for dataset_id, groups in enumerate(subject_accumulators):
        if not groups:
            continue
        group_results = {
            group_id: accumulator.compute()
            for group_id, accumulator in sorted(groups.items())
        }
        label = names[dataset_id]
        per_subject[label] = group_results
        subject_summary[label] = {
            key: {
                "mean": float(np.nanmean([metrics[key] for metrics in group_results.values()])),
                "std": float(np.nanstd([metrics[key] for metrics in group_results.values()])),
            }
            for key in keys
        }
        subject_summary[label]["n_subjects"] = len(group_results)
    if not joint:
        if per_subject:
            results[0]["per_subject"] = next(iter(per_subject.values()))
            results[0]["subject_summary"] = next(iter(subject_summary.values()))
        return results[0]
    aggregate = {
        key: float(np.nanmean([result[key] for result in results])) for key in keys
    }
    aggregate["n"] = sum(result["n"] for result in results)
    aggregate["per_dataset"] = dict(zip(names, results))
    if per_subject:
        aggregate["per_subject"] = per_subject
        aggregate["subject_summary"] = subject_summary
    return aggregate


def fit(
    x,
    adj_s,
    lap_s,
    lap_t,
    adj_s_norm,
    adj_t_norm,
    splits,
    scaler,
    cfg: TrainConfig,
    n_timestamp_classes: tuple = (),
    dataset_names: tuple = (),
    verbose: bool = True,
    spline_positions=None,
    cov_matrix=None,
    subject_covs=None,
):
    """Run the full pipeline: tau optimisation, then flow-matching training.

    `spline_positions` (N, 3) adds the spherical spline to the source mixture;
    `cov_matrix` (N, N) adds the training-covariance (kriging) estimate.
    """
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    set_seed(cfg.seed)
    device = cfg.device
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds = splits
    train_loader, val_loader, test_loader = make_loaders(
        train_ds, val_ds, test_ds, cfg.batch_size, cfg.num_workers, seed=cfg.seed
    )

    def make_source_model():
        return GiFlow(
            adj_s=adj_s,
            lap_s=lap_s,
            lap_t=lap_t,
            adj_s_norm=adj_s_norm,
            adj_t_norm=adj_t_norm,
            hidden=cfg.hidden,
            emb_dim=cfg.emb_dim,
            n_mp_layers=cfg.n_mp_layers,
            k_hops=cfg.k_hops,
            dropout=cfg.dropout,
            tau_s=cfg.tau_s_init,
            tau_t=cfg.tau_t_init,
            prior_mode=cfg.prior_mode,
            prior_order=cfg.prior_order,
            learn_spatial_prior=cfg.learn_spatial_prior,
            learn_temporal_prior=cfg.learn_temporal_prior,
            prior_renormalize=cfg.prior_renormalize,
            prior_source=cfg.prior_source,
            spline_positions=spline_positions,
            cov_matrix=cov_matrix,
            max_tau=cfg.max_tau,
            min_tau_s=cfg.min_tau_s,
            min_tau_t=cfg.min_tau_t,
            gaussian_prior=cfg.gaussian_prior,
            max_len=max(
                512,
                train_ds.window if hasattr(train_ds, "window")
                else train_ds.datasets[0].window,
            ),
            n_timestamp_classes=n_timestamp_classes,
            use_spatial_attention=cfg.use_spatial_attention,
            use_temporal_attention=cfg.use_temporal_attention,
            use_propagation=cfg.use_propagation,
            clamp_observed_each_step=cfg.clamp_observed_each_step,
            use_srg_guidance=cfg.use_srg_guidance,
            srg_lambda_res=cfg.srg_lambda_res,
            srg_lambda_smm=cfg.srg_lambda_smm,
        )

    if cfg.architecture == "channel-token":
        if cfg.hidden % cfg.token_heads or cfg.hidden // cfg.token_heads < 8:
            raise ValueError(
                "channel-token requires hidden to be divisible by token_heads "
                "and at least 8 features per head"
            )
        datasets = getattr(train_ds, "datasets", [train_ds])
        for dataset in datasets:
            if not len(dataset) or "channel_positions" not in dataset[0]:
                raise ValueError(
                    "channel-token architecture requires 3D coordinates for every EEG dataset"
                )
        model = ChannelTokenFlow(
            patch_size=cfg.token_patch_size,
            hidden=cfg.hidden,
            layers=cfg.n_mp_layers,
            heads=cfg.token_heads,
            dropout=cfg.dropout,
        ).to(device)
        source_model = make_source_model().to(device)
    else:
        model = make_source_model().to(device)
        source_model = model
        model.regression = cfg.regression_control

    history = {
        "tau": None, "epochs": [], "config": asdict(cfg),
        "dataset_names": list(dataset_names),
    }

    # ---------------------------------------------------------- Stage 1: tau
    if not cfg.gaussian_prior:
        tau_loader, _, _ = make_loaders(
            train_ds, val_ds, test_ds, cfg.tau_batch_size, cfg.num_workers,
            seed=cfg.seed,
        )
        if verbose:
            print("[stage 1] optimising filtering factors (Problem 5)")
        t0 = time.time()
        tau_res = optimize_filtering_factors(
            source_model.prior,
            tau_loader,
            alpha_tau=cfg.alpha_tau,
            epochs=cfg.tau_epochs,
            lr=cfg.tau_lr,
            device=device,
            verbose=verbose,
        )
        tau_res["seconds"] = time.time() - t0
        history["tau"] = tau_res
        if verbose:
            print(
                "[stage 1] done in %.1fs  tau_s=%.4f tau_t=%.4f"
                % (tau_res["seconds"], tau_res["tau_s"], tau_res["tau_t"])
            )
    # freeze the factors for training and inference
    if cfg.architecture == "channel-token":
        for p in source_model.prior.parameters():
            p.requires_grad_(False)
    else:
        for p in model.prior.parameters():
            p.requires_grad_(False)
    if cfg.prior_source == "mix":
        if verbose:
            print("[stage 1b] fitting per-electrode source mixture (%s)"
              % " / ".join(source_model.mix_sources))
        mix_loader, _, _ = make_loaders(
            train_ds, val_ds, test_ds, cfg.tau_batch_size, cfg.num_workers,
            seed=cfg.seed,
        )
        mix_gen = torch.Generator(device=device).manual_seed(cfg.seed + 1)
        mix_res = optimize_source_mixture(
            source_model, mix_loader, cfg, device, generator=mix_gen, verbose=verbose
        )
        source_model.mix_logits.requires_grad_(False)
        history["source_mixture"] = mix_res
        if verbose:
            print("[stage 1b] mean weights %s" % {
                k: round(v, 3) for k, v in mix_res["mean_weights"].items()})
    if cfg.architecture == "channel-token":
        source_model.eval()
        for p in source_model.parameters():
                p.requires_grad_(False)

    # ------------------------------------------- transport cost (Theorem 3.2)
    if cfg.architecture != "channel-token":
        with torch.no_grad():
            tc, ntc = 0.0, 0
            for batch in val_loader:
                xt = batch["x_true"].to(device)
                cm = batch["cond_mask"].to(device)
                node_mask = batch["node_mask"].to(device)
                x0 = model.source_sample(xt * cm, cm, node_mask)
                tc += float(model.prior.transport_cost(xt, x0).detach())
                ntc += 1
            history["transport_cost"] = tc / max(ntc, 1)
        if verbose:
            print("[info] transport cost E||X_1 - X_0||^2 = %.2f" % history["transport_cost"])
    if verbose:
        print("[info] trainable params: %d" % count_params(model))

    # ------------------------------------------------------- Stage 2: flow FM
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = EMA(model, cfg.ema_decay)

    best = {"nmse": float("inf"), "epoch": -1}
    bad = 0
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    ckpt = out_dir / "best.pt"
    t_start = time.time()
    flow_gen = torch.Generator(device=device).manual_seed(cfg.seed + 2)

    def validate(epoch, step):
        nonlocal best, bad
        val = evaluate(
            ema.module(), val_loader, scaler, cfg, device,
            dataset_names=history.get("dataset_names"),
            source_model=source_model if cfg.architecture == "channel-token" else None,
        )
        if val["nmse"] < best["nmse"] - 1e-6:
            best = {"nmse": val["nmse"], "epoch": epoch, "step": step}
            torch.save(ema.module().state_dict(), ckpt)
            bad = 0
        else:
            bad += 1
        return val

    step = 0
    if cfg.val_every_steps:
        # step 0 scores the untrained flow, i.e. close to its source
        history["step_vals"] = [{"step": 0, "nmse": validate(-1, 0)["nmse"]}]
        if verbose:
            print("step %6d | val NMSE %.4f (before training)" % (0, history["step_vals"][0]["nmse"]))

    for epoch in range(cfg.max_epochs):
        model.train()
        tot, flow_tot, preservation_tot, residual_tot, smm_tot, nb = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        te0 = time.time()
        for batch in train_loader:
            x_true = batch["x_true"].to(device)
            obs = batch["observed_mask"].to(device)
            cond_full = batch["cond_mask"].to(device)
            node_mask = batch["node_mask"].to(device)
            cond = random_subset_mask(
                cond_full,
                cfg.train_keep_range,
                channel_drop_prob=cfg.train_channel_drop_prob,
                generator=gen,
            )
            if cfg.train_layout_prob > 0:
                # "mask" keeps the eval layout even when the eval entries are revealed
                layout = batch["mask"].to(device) * cond_full
                pick = (torch.rand(cond.shape[0], 1, 1, device=device, generator=gen)
                        < cfg.train_layout_prob).float()
                cond = pick * layout + (1.0 - pick) * cond
            target = cond_full - cond
            if float(target.sum()) == 0:
                target = cond_full
            positions = batch.get("channel_positions")
            positions = None if positions is None else positions.to(device)
            if isinstance(model, ChannelTokenFlow):
                with torch.no_grad():
                    source = source_model.source_sample(
                        x_true * cond, cond, node_mask
                    )
                loss, components = model.loss(
                    x_true, cond, target, positions=positions,
                    node_mask=node_mask, return_components=True,
                    source=source,
                    preservation_weight=cfg.preservation_weight,
                    generator=flow_gen,
                )
            else:
                loss, components = model.loss(
                    x_true, cond, target,
                    _timestamps(batch, device),
                    preservation_weight=cfg.preservation_weight,
                    return_components=True, node_mask=node_mask,
                    generator=flow_gen,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            ema.update(model)
            step += 1
            tot += float(loss.detach())
            flow_tot += float(components["flow_loss"].detach())
            preservation_tot += float(components["preservation_loss"].detach())
            residual_tot += float(components["residual_loss"].detach())
            smm_tot += float(components["smm_regularization"].detach())
            nb += 1
            if cfg.val_every_steps and step % cfg.val_every_steps == 0:
                v = validate(epoch, step)
                history["step_vals"].append({"step": step, "nmse": v["nmse"]})
                model.train()
                if verbose:
                    print("step %6d | val NMSE %.4f | patience %d/%d"
                          % (step, v["nmse"], bad, cfg.patience))
                if bad >= cfg.patience:
                    break
        train_loss = tot / max(nb, 1)
        flow_loss = flow_tot / max(nb, 1)
        preservation_loss = preservation_tot / max(nb, 1)
        epoch_time = time.time() - te0

        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "flow_loss": flow_loss,
            "preservation_loss": preservation_loss,
            "residual_loss": residual_tot / max(nb, 1),
            "smm_regularization": smm_tot / max(nb, 1),
            "seconds": epoch_time,
        }
        if not cfg.val_every_steps and (epoch + 1) % cfg.eval_every == 0:
            rec["val"] = validate(epoch, step)
        history["epochs"].append(rec)
        if verbose and (epoch % cfg.log_every == 0):
            v = rec.get("val", {})
            print(
                "epoch %3d | loss %.4f | val NMSE %s | %.1fs | patience %d/%d"
                % (
                    epoch,
                    train_loss,
                    ("%.4f" % v["nmse"]) if v else "-",
                    epoch_time,
                    bad,
                    cfg.patience,
                )
            )
        if bad >= cfg.patience:
            if verbose:
                print("[early stop] no val improvement for %d %s"
                      % (cfg.patience, "checks" if cfg.val_every_steps else "epochs"))
            break

    history["train_seconds"] = time.time() - t_start
    history["best"] = best

    # --------------------------------------------------------------- test
    eval_model = ema.module()
    if ckpt.exists():
        eval_model.load_state_dict(torch.load(ckpt, map_location=device))
    t0 = time.time()
    test = evaluate(
        eval_model, test_loader, scaler, cfg, device,
        dataset_names=history.get("dataset_names"),
        source_model=source_model if cfg.architecture == "channel-token" else None,
    )
    history["test"] = test
    history["test_seconds"] = time.time() - t0
    if verbose:
        print(
                "[test] PCC %.4f  NMSE %.4f  PSNR %.2f dB  SNR %.2f dB  (n=%d, %.1fs)"
                % (test["pcc"], test["nmse"], test["psnr"], test["snr"],
                    test["n"], history["test_seconds"])
        )
    if cfg.blend_fp and cfg.architecture != "channel-token":
        weight = fit_blend_weight(eval_model, val_loader, cfg, device)
        blend = evaluate(
            FPBlend(eval_model, weight, cfg.blend_with), test_loader, scaler, cfg, device,
            dataset_names=history.get("dataset_names"),
        )
        history["blend_weight"] = weight
        history["test_blend"] = blend
        if verbose:
            print(
                "[test blend w=%.3f] PCC %.4f  NMSE %.4f  PSNR %.2f dB  SNR %.2f dB"
                % (weight, blend["pcc"], blend["nmse"], blend["psnr"], blend["snr"])
            )
    if (cfg.tta_steps > 0 and cfg.architecture != "channel-token"
            and not isinstance(scaler, (list, tuple))):
        from .adapt import evaluate_tta

        t0 = time.time()
        tta = evaluate_tta(
            eval_model, test_ds, scaler, cfg, device, history.get("blend_weight")
        )
        history["test_tta"] = tta["model"]
        if "blend" in tta:
            history["test_tta_blend"] = tta["blend"]
        if verbose:
            for name, res in tta.items():
                print(
                    "[test TTA %s, %d steps] PCC %.4f  NMSE %.4f  PSNR %.2f dB  SNR %.2f dB  (%.0fs)"
                    % (name, cfg.tta_steps, res["pcc"], res["nmse"], res["psnr"], res["snr"],
                       time.time() - t0)
                )
    if cfg.adapt_cov_temp > 0 and subject_covs and hasattr(eval_model, "cov_k"):
        from .adapt import evaluate_adapted_cov

        for split_name, ds in (("val", val_ds), ("test", test_ds)):
            res = evaluate_adapted_cov(
                eval_model, ds, scaler, cfg, device, subject_covs, cfg.adapt_cov_temp,
                history.get("blend_weight"),
            )
            for name, metrics in res.items():
                key = "%s_adaptcov%s" % (split_name, "" if name == "model" else "_" + name)
                history[key] = metrics
                if verbose:
                    print("[%s adapted cov, %s] PCC %.4f  NMSE %.4f  PSNR %.2f dB  SNR %.2f dB"
                          % (split_name, name, metrics["pcc"], metrics["nmse"],
                             metrics["psnr"], metrics["snr"]))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2, default=str))
    return model, eval_model, history
