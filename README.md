# GiFlow — Spatiotemporal Imputation with Graph-Informed Flow Matching

A from-scratch PyTorch implementation of **GiFlow** (Zhang, Einizade, Giraldo, Fink —
*Spatiotemporal Imputation with Graph-Informed Flow Matching*, ICML 2026,
arXiv:2606.06682), built by reading the paper only. No `torch-geometric` dependency —
the GNN layers are dense-adjacency implementations, which is fine at these graph sizes.

> **Status:** implementation complete and tested; results are *not* yet reproducing the
> paper's numbers. See [Current results](#current-results) and
> [Known problem: the filtering factors degenerate](#known-problem-the-filtering-factors-degenerate).

---

## What GiFlow does

Standard diffusion-based imputers start from a problem-agnostic Gaussian prior. GiFlow
instead builds a **graph-informed prior** by heat-kernel filtering the *observable*
signal over the spatial and temporal graphs, which puts the flow's source distribution
much closer to the target and so shortens the transport path:

```
X_tau = exp(-tau_eta L_eta) (X_1 * M) exp(-tau_xi L_xi)          # Eq. (4)
phi_t = (1 - t) X_tau + t X_1                                     # Eq. (9)  linear path
u_t   = X_1 - X_tau                                               # Eq. (10) target field
L     = E_t || M * ( v_t(X_t; theta, M, L) - X_1 + X_tau ) ||^2   # Sec. 3.2
```

`(tau_eta, tau_xi)` are *learned* by minimising Problem (5) on the training split, then
frozen. Sampling is a deterministic Euler integration from `X_tau` to `t = 1`.

## Implementation architecture

The first diagram shows the data path and the separate fitting, training, and
imputation stages. For SEED-IV, the spatial graph is built from training data;
channel masking makes whole-electrode recovery the evaluation task.

```mermaid
flowchart TD
  A[Dataset loader<br/>SEED-IV, sensor data, or synthetic] --> B[Window signals and split by time]
  B --> C[Fit normalization on training data]
  B --> D[Build spatial graph and Laplacian]
  B --> E[Build temporal graph and Laplacian]
  C --> F[Training windows]
  D --> G[GiFlow model]
  E --> G

  subgraph Train[Training]
    F --> H[Sample conditioning and target masks<br/>optional channel dropout]
    H --> I[Stage 1: optimize tau_s and tau_t]
    I --> J[Freeze graph-informed prior]
    H --> K[Stage 2: flow-matching training]
    J --> K
    K --> L[EMA weights and validation]
    L --> M[Early stopping and best checkpoint]
  end

  subgraph Infer[Imputation and evaluation]
    N[Evaluation window] --> O[Hide entries for task<br/>point, block, or whole channel]
    O --> P[Observed values and conditioning mask]
    P --> Q[Graph-informed prior: X_0]
    Q --> R[Euler integration of learned vector field]
    R --> S[Restore observed values]
    S --> T[Score hidden targets<br/>MAE, RMSE, MAPE]
  end

  M --> R
  G -. supplies prior and vector field .-> Q
  G -. supplies vector field .-> R
  D --> G
  E --> G
```

Inside the vector field, the current signal, observed signal, and mask are
projected to hidden features. Spatial and temporal attention are optional
branches; their outputs are fused with the flow-time embedding before
spatiotemporal propagation and the output head predict the velocity.

```mermaid
flowchart LR
  A[Current state X_t] --> D[Input projection]
  B[Observed signal X_cond] --> D
  C[Conditioning mask M] --> D
  D --> E[Hidden features]
  E --> F[Spatial attention]
  E --> G[Temporal attention]
  E --> H[Feature branch]
  I[Flow time t] --> J[Time embedding]
  F --> K[Concatenate and fuse]
  G --> K
  H --> K
  J --> K
  K --> L[Spatiotemporal message propagation]
  L --> N[Output MLP]
  N --> O[Predicted velocity v_theta]
```

## Paper → code map

| Paper | Code |
|---|---|
| Eq. (4) spatiotemporal filtering | `giflow/models/prior.py::GraphInformedPrior.forward` |
| Problem (5) adaptive `tau` | `giflow/models/prior.py::optimize_filtering_factors` |
| Eq. (6) Taylor truncation | `HeatKernel.matrix(mode="taylor")` |
| Prop. 3.1 truncation bound | `prior.py::truncation_bound` (verified in tests) |
| Thm. 3.2 transport cost | `GraphInformedPrior.transport_cost` |
| Eq. (9)/(10) path + field | `giflow/models/giflow.py::GiFlow.loss` |
| Eq. (11) spatial attention | `giflow/models/layers.py::SpatialAttention` |
| Eq. (12)/(13) temporal attention | `layers.py::TemporalAttention` |
| Eq. (14) ST propagation | `layers.py::SpatioTemporalPropagation` |
| Eq. (15) output head | `giflow/models/vector_field.py` |
| Euler sampling, 20 steps | `GiFlow.impute` |
| Coordinate-aware token flow | `giflow/models/channel_token.py::ChannelTokenFlow` |
| Point / block missing (Sec. 4) | `giflow/data/masking.py` |
| Synthetic data (Sec. 4.1) | `giflow/data/synthetic.py` |
| Appendix C.3 protocol | `giflow/train.py` |
| Baselines (Appendix C.2) | `giflow/baselines.py` |

GNN layers follow the papers GiFlow cites: `GraphConv` = Morris et al. (2019),
`SGConv` = Wu et al. (2019).

## SRGDiff-Inspired Flow Training

SRGDiff is a diffusion model: it corrupts a VAE latent with Gaussian noise and
trains a denoiser to predict that noise, with residual-direction and
step-aware-modulation losses. GiFlow is not a diffusion model, so this project
does **not** copy the 1000-step DDIM noise-prediction objective. The
`srg_flow` variant adapts the two useful conditioning ideas to GiFlow's
continuous flow-matching path:

```text
X_0 = graph-informed source from the visible signal
X_t = (1 - t) X_0 + t X_1
u   = X_1 - X_0                         # flow-matching target velocity
v   = GiFlowVectorField(X_t, condition, t)
r   = ResidualDirection(X_t, condition, t)
v'  = gamma_t * (v + lambda_res * r) + beta_t
```

The residual module is trained toward the correction `u - stop_gradient(v)`.
The step-aware module predicts `gamma_t` and `beta_t`; a penalty keeps them near
the identity calibration `(1, 0)`. The total loss adds this residual regression
and modulation penalty to the normal masked flow-velocity loss and observed
value-preservation loss. At inference the same corrected velocity is integrated
with GiFlow's Euler solver. The graph-informed source/prior and its filtering
factor optimization remain GiFlow-specific; there is no VAE stage in this
adaptation. It is SRGDiff-inspired, not a reproduction of SRGDiff.

Use `--variant srg_flow`; `--srg-lambda-res` and `--srg-lambda-smm` default to
the paper's 1.0 and 0.01 weighting values. The original `giflow` variant stays
available as the control.

## Coordinate-Aware Token Flow

The `channel-token` architecture replaces the GCN/message-passing velocity
backbone with a Transformer over continuous channel-time EEG patches. It does
not use an LLM or discrete word tokens. At 200 Hz, the default 25-sample patch
is 125 ms; tokens are serialized in coarse-time-then-channel order.

An encoder receives observed patch values together with the per-sample
conditioning mask. A separate flow decoder self-attends over the current noisy
state, then cross-attends to the encoded observations. Both paths apply 4D RoPE
to attention queries and keys using the electrode's 3D scalp coordinates and
the patch's coarse-time index. Coordinates stay attached to missing electrodes.
Datasets must provide standard 3D electrode coordinates; preprocessing and
normalization remain on the existing data path.

For an architecture-only comparison, both variants use the same flow-matching
loss, masks, seeded data-loader order, sampled flow times, and GiFlow source.
The token model uses a frozen GiFlow source model with the same prior settings
and filtering-factor fit as the GCN control. Example held-out-subject runs on
the same bounded data selection, preprocessing, three seeds, and source:

```bash
common=(
  --dataset seed4 --seed-root data/seed4/eeg_raw_data
  --split-mode subject --max-windows-per-subject 3000
  --window 100 --stride 100 --missing channel --rho 0.5
  --train-channel-drop-prob 0.5 --train-keep-range 1 1
  --lr 0.0001 --weight-decay 0.0005 --dropout 0.3
  --hidden 64 --layers 4 --tau-epochs 20 --euler-steps 10
  --epochs 50 --patience 8 --batch-size 32
  --device cuda --seeds 3 --seed0 0
)
python scripts/run.py "${common[@]}" --variant giflow \
  --out runs/paired_giflow
python scripts/run.py "${common[@]}" --variant channel-token \
  --token-patch-size 25 --token-heads 4 --out runs/paired_channel_token
```

The selected training layout is fixed per seed in evaluation; each run records
per-participant NMSE, making paired differences and seed variability visible.
Use identical command options for both runs; only architecture and output path
should differ. These scores should only be compared with baselines computed
from the same data path and split, not with results that use different
preprocessing or recording sources.

### RTX 4050 pilot (seed 0)

A bounded one-seed pilot used 1,000 windows per participant, the held-out
participants 7 / 10 / 15, and the raw-MAT loader path (no added band-pass or
resampling). Both runs used the same masks, split, source, and training options.
They early-stopped after five epochs without validation improvement; the best
validation checkpoint for each was at its first check (epoch 0).

| Model | Pooled NMSE | PCC | Subject-mean NMSE | Notes |
|---|---:|---:|---:|---|
| GiFlow GCN control | 0.9435 | 0.3031 | 0.8805 | |
| Coordinate-aware token flow | 0.9574 | 0.2245 | 0.9274 | 495,193 trainable parameters vs. 164,225 |
| KNN baseline | 0.8623 | 0.3739 | — | Same split and evaluation masks |

This pilot does **not** show an improvement from the token architecture: it
slightly trails the GCN control and both learned models trail KNN. Since the
best checkpoints occurred at the initial validation check, treat this as a
training/tuning diagnostic, not a conclusive architecture comparison. The
single seed and unfiltered raw-MAT path also limit generalization. A fair
follow-up should first address optimization/validation behavior, then run
multiple seeds and compare per-subject metrics under the intended preprocessing.

## Metrics

Evaluation scores artificially hidden entries only. The primary metrics are
pooled PCC, `NMSE = sum((prediction - target)^2) / sum(target^2)`, and
`PSNR = 20 log10(target_range / RMSE)`. PSNR uses the min-to-max range of the
scored reference values. The paper reports SNR rather than PSNR, so the runner
also reports `SNR = 10 log10(sum(target^2) / sum(error^2))`. MAE/RMSE/MAPE are
retained for continuity with earlier runs. Validation checkpoints now minimize
NMSE. Joint runs report per-dataset pooled values and their macro-average; when
participant IDs are available, `history.json` also contains per-participant
metrics and mean/std summaries within each dataset. Prefer those participant
summaries for subject-held-out paper tables. EEG-FID, frequency-domain/topomap errors, and downstream classification
are not computed: those require an EEGNet feature model, electrode-coordinate
interpolation, and task-specific labels/protocols that are not part of this
imputation training pipeline.

## Joint Datasets And Channel Alignment

`--datasets` accepts multiple dataset names. Each dataset is split and
standardized independently, then its windows are mixed in the same training
loader. `--seed-roots` supplies one root per `seed4` entry. SEED-IV channels are
aligned by canonical electrode names; absent channels are padded with zeros and
marked unobserved. Graphs are remapped into that shared node space and averaged
only over datasets containing each channel pair. Datasets without channel
metadata receive dataset-scoped node names, so unrelated channel index 0 values
are never silently treated as the same electrode. Joint training samples each
dataset with equal probability. The graph prior automatically
renormalizes its masked filtering when a source has padded channels, preventing
those absent nodes from acting like observed zero-valued electrodes.
Evaluation masks use canonical channel-name ordering when channel metadata is
available, so a fixed seed produces the same per-electrode mask after channel
reordering or union padding. This is required for controlled joint-versus-
individual comparisons.

SEED-IV MATLAB files with 62-channel trial arrays (including subject-prefixed
variables such as `tyc_eeg1`, `cz_eeg1`, and `mz_eeg1`) are supported; trial
and file boundaries are preserved. `--max-windows-per-subject` samples windows evenly across a
participant's recordings without retaining all MATLAB arrays in memory.
Participant IDs are read from filenames such as `10_20151014.mat`, enabling
the fixed held-out SEED-IV subjects used by `--split-mode subject`. For
different sampling rates or incompatible timestamp features, preprocess/
resample first and use compatible timestamp fields before joint training.
`--max-recordings`, `--max-windows-per-subject`, and `--max-windows` support
bounded runs.

Use `--split-mode subject` for participant-disjoint test sets or
`--split-mode window` for the separate within-dataset sequential-window
evaluation. These protocols are reported separately; window-level results
must not be described as participant-independent generalization. The runner
supports point, block, shared-stream outage, and whole-channel masks
(`--missing point|block|stream|channel`), plus spatial and temporal `tau`
floors (`--min-tau-s`, `--min-tau-t`). The temporal floor is an experimental
control, not a selected optimum until a validation sweep is complete.

## Layout

```
giflow/
  data/   graph.py  masking.py  synthetic.py  dataset.py  datasets.py
  models/ prior.py  layers.py   vector_field.py  giflow.py
  train.py  metrics.py  baselines.py
scripts/  run.py  benchmark.py
tests/    test_giflow.py
```

## Install

```bash
python -m pip install -r requirements.txt
```

CPU-only PyTorch is enough (see [Hardware](#hardware-notes)).

## Usage

```bash
# smoke test (~1 min)
python scripts/run.py --dataset synthetic --nodes 20 --steps 200 \
    --epochs 3 --tau-epochs 5 --euler-steps 5 --hidden 32 --layers 2

# paper-scale synthetic, Table 1 setting
python scripts/run.py --dataset synthetic --nodes 50 --steps 3000 --sigma 0.1 \
    --missing point --rho 0.2 --threads 12

# real datasets (files must be in data/ first, see below)
python scripts/run.py --dataset air36 --missing block --rho 0.2
python scripts/run.py --dataset aqi    --missing point --rho 0.2
python scripts/run.py --dataset pems08 --missing point --rho 0.2

# 5 trials, as the paper reports (seeds 0..4)
python scripts/run.py --dataset synthetic --seeds 5

# whole-electrode recovery: hide half the channels (SEED-IV-style)
python scripts/run.py --dataset seed4 --missing channel --rho 0.5 \
  --train-channel-drop-prob 0.5 --min-tau-s 0.25 \
  --clamp-observed-each-step

# joint raw DEAP + raw SEED-IV; set the MATLAB root explicitly when
# data/seed4 also contains processed/packed recordings
python scripts/run.py --datasets deap seed4 --seed-root data/seed4/eeg_raw_data \
  --split-mode subject --missing channel --rho 0.5 \
  --max-windows-per-subject 25 --device cuda

# ablations (Tables 4 and 5)
python scripts/run.py --variant fm_gauss          # Gaussian prior
python scripts/run.py --variant srg_flow          # SRGDiff-inspired residual-guided flow
python scripts/run.py --variant gfm               # spatial-only prior
python scripts/run.py --variant tfm               # temporal-only prior
python scripts/run.py --variant no_spatial_attn
python scripts/run.py --variant no_temporal_attn
python scripts/run.py --variant no_st_attn
python scripts/run.py --variant no_propagation

# joint EEG training with canonical channel alignment
python scripts/run.py --datasets seed4 seed4 \
  --seed-roots data/seed4/eeg_raw_reconstructed_l2/1 data/seed4/eeg_raw_reconstructed_l2/2 \
  --max-recordings 100 --window 100 --stride 100 --missing channel --rho 0.5 \
  --variant srg_flow --device cuda --out runs/seed4_joint_srg

# raw joint DEAP-RAW + SEED-IV; held-out participants, bounded GPU pilot
python scripts/run.py --datasets deap seed4 \
  --seed-root data/seed4/eeg_raw_data --split-mode subject \
  --max-windows-per-subject 200 --max-windows 4000 \
  --window 100 --stride 100 --missing channel --rho 0.5 \
  --device cuda --out runs/deap_seed4_subject_channel50_giflow

# plot dataset-specific NMSE/PCC for matched model runs and their baselines
python scripts/plot_comparison.py \
  --run-dirs runs/deap_seed4_subject_channel50_giflow \
  --out paper/figures/channel50_comparison.png

# correctness tests, and a timing benchmark for your machine
python tests/test_giflow.py
python tests/test_multidataset.py
python scripts/benchmark.py --threads 12
```

Useful flags: `--max-windows` (cap the dataset), `--stride` (thin overlapping windows),
`--euler-steps`, `--max-tau`, `--min-tau-s`, `--normalized-laplacian`,
`--prior-renormalize`, `--train-channel-drop-prob`, `--clamp-observed-each-step`,
`--threads`, `--skip-baselines`.

## Datasets

Synthetic works out of the box. The three real datasets are **not** included — put the
files in `data/` and the loaders will pick them up:

| Dataset | N | Timesteps | File(s) expected in `data/` | Source |
|---|---|---|---|---|
| Air-36 | 36 | 8760 (1 h) | `small36.h5` | GRIN release (`Graph-Machine-Learning-Group/grin`) |
| AQI | 437 | 8760 (1 h) | `full437.h5` | same |
| PeMS08 | 170 | 17856 (5 min) | `PEMS08.npz` (+ `distance08.csv`) | ASTGNN / STSGCN releases |

Optional real station distances: `air36_dist.npy` / `aqi_dist.npy`. Without them the
spatial graph falls back to a Gaussian kernel on the value profile, which is a weaker
graph than the paper's distance-based one.

### SEED-IV (EEG) - extra, not in the paper

SEED-IV is an EEG emotion dataset: 62 electrodes at 250 Hz. It fits the same setting
with **electrodes as graph nodes**, so the task becomes reconstructing dropped channels
or corrupted stretches of signal. Preprocessed layout expected:

```
<root>/<session>/<subject>/X_prc1.npy      # (n_windows, 62, 1000)
<root>/<session>/<subject>/labels.npy      # (n_windows,) emotion 0..3
```

Two differences from the paper's datasets, handled in `giflow/data/seed_iv.py`:

- A raw window is 1000 samples. Temporal attention is O(R^2) per node, so 1000 is not
  usable directly - windows are re-cut to `--window` (100 is a reasonable start).
- There is no station-distance graph, so the electrode graph is built from the
  correlation between channels **over the training portion only**, to keep the test
  split out of the graph. Pass 10-20 montage coordinates instead if you have them.

```bash
# slim the 5.5 GB download to a single .npz (float32, drops PNGs/.mat duplicates)
python scripts/pack_seed_iv.py --root ~/Downloads/seed4 --out data/seed_iv_all.npz
python scripts/pack_seed_iv.py --root ~/Downloads/seed4 --subjects 12_20150804     --out data/seed_iv_one.npz          # ~80 MB, one subject

python scripts/run.py --dataset seed4 --seed-root data/seed_iv_one.npz     --window 100 --stride 100 --missing point --rho 0.2
python scripts/run.py --dataset seed4 --seed-root ~/Downloads/seed4     --subjects 12_20150804 --window 100 --stride 100      # straight from the raw tree
```

On the full subject (3160 windows, `--window 100`, point missing 20%, T4 GPU) the
factors settle at **`tau_t = 0.94`** -- inside the paper's Fig. 3 range, so the
`tau_xi -> bound` runaway seen on the synthetic random walk does *not* happen on EEG,
because the signal is high-frequency enough that temporal averaging hurts alignment.

But **`tau_s` collapses to 0.005**, i.e. the spatial half of the prior is switched off
entirely and the "graph-informed" prior becomes purely temporal. So the degeneracy is not
avoided on EEG, it just moves from the temporal factor to the spatial one. Under 20%
scattered point missing each channel still retains 80% of its own samples, so temporal
context dominates and Problem (5) has little reason to spend on spatial smoothing --
`--missing block` is the setting where the spatial term should have to earn its keep.

(An earlier note here claimed EEG avoided the degeneracy; that was measured on a
40-window smoke test and does not hold at full size.)

## Current results

Synthetic, N=50, R=3000, sigma=0.1, point missing rho=20%, **seed 0 only, no
hyperparameter tuning**, early-stopped at epoch 24 (best epoch 16):

| Method | MAE | RMSE | MAPE |
|---|---|---|---|
| Mean-S | 25.86 | 31.73 | 114.3% |
| Mean-T | 1.001 | 1.303 | 17.1% |
| **Linear** | **0.396** | **0.512** | **5.7%** |
| KNN | 16.90 | 21.91 | 193.0% |
| FP | 17.27 | 22.30 | 206.7% |
| GiFlow (this code) | 1.072 | 1.446 | 12.0% |
| GiFlow (paper, Table 1) | 0.23 | 0.30 | 6.65% |

So **linear interpolation currently beats this implementation**, and the paper's number
is ~4.7x better than what this reproduces. Cause below. A bounded joint EEG run is now
recorded below; multiple seeds, the hyperparameter search, and ablations remain pending.

What *does* check out:

- Heat kernel matches `scipy.linalg.expm` to ~1e-7; rows sum to 1; symmetric.
- Proposition 3.1's truncation bound holds in every case tested (in float64 — at K=20
  float32 roundoff is larger than the bound itself).
- Theorem 3.2's direction is clear: transport cost **98.2** for the graph-informed prior
  vs **~2540** for a Gaussian prior on the same batch, a ~26x reduction.
- Imputation preserves observed entries exactly; 1-step Euler equals `prior + v_0`.
- Point and block missing hit their target rate exactly; block masks are contiguous.

### SEED-IV, one subject, Kaggle T4

3160 windows of 62 channels x 100 samples, point missing 20%, seed 0, defaults:

| Method | MAE | RMSE | MAPE |
|---|---|---|---|
| Mean-S | 0.569 | 0.761 | 173.6% |
| Mean-T | 0.391 | 0.573 | 129.5% |
| **Linear** | **0.120** | **0.180** | **48.2%** |
| KNN | 0.373 | 0.513 | 143.7% |
| FP | 0.377 | 0.520 | 117.7% |
| GiFlow (this code) | 0.146 | 0.206 | 55.6% |

11.9 s/epoch on a T4 (vs ~35 s/epoch on the laptop CPU), 5.3 min to early stop.

Linear interpolation still wins, and the training curve says why: **best validation MAE
lands at epoch 1 (0.1385) and then rises monotonically** for ten straight epochs while
the train loss keeps falling 0.033 -> 0.013. That is immediate overfitting -- 164k
parameters against 2212 training windows -- not a model that has converged. Levers, in
order of expected effect: use all 17 subject-sessions instead of one (~37k windows),
lower `--lr`, raise `--dropout` / `--weight-decay`, shrink `--hidden` / `--layers`, and
run the Appendix C.3 search. Also note point missing is linear interpolation's best case;
the paper's own Table 3 shows Linear degrading from 11.02 to 33.03 MAE on Air-36 when the
pattern switches to block missing, so `--missing block` is the fairer comparison.

### Joint Reconstructed EEG Pair, RTX 4050

`eeg_raw_reconstructed` and `eeg_raw_reconstructed_l2` each contain 2,142 matched
62-channel trials. These are reconstruction variants of the same recordings, not
independent cohorts. The run used seed 0, 4,000 uniformly thinned windows per source,
50% whole-channel masking, and 0.5 training channel dropout; each source contributed
2,800 train, 400 validation, and 800 test windows. The reported test scores cover
4.96 million hidden values total.

| Model | Euler steps | Best epoch | PCC | NMSE | PSNR (dB) | SNR (dB) | MAE | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GiFlow control | 20 | 21 | 0.7976 | 0.3674 | 40.52 | 4.35 | 4.324 | 10.648 |
| SRG-flow | 5 | 5 | 0.7996 | 0.5476 | 38.79 | 2.62 | 6.947 | 12.999 |

The training runs originally used different Euler settings for validation, so their
headline rows are not a controlled architectural comparison. Both saved checkpoints
were then re-evaluated on the same test batches at matched settings:

| Model | Euler steps | PCC | NMSE | PSNR (dB) | SNR (dB) | MAE | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| GiFlow control | 5 | 0.7968 | 0.3658 | 40.54 | 4.37 | 4.305 | 10.624 |
| SRG-flow | 5 | 0.7996 | 0.5476 | 38.79 | 2.62 | 6.947 | 12.999 |
| GiFlow control | 20 | 0.7976 | 0.3674 | 40.52 | 4.35 | 4.324 | 10.648 |
| SRG-flow | 20 | 0.8014 | 0.6909 | 37.78 | 1.61 | 8.211 | 14.602 |

On these checkpoints, the original GiFlow objective performs better on NMSE, PSNR,
SNR, MAE, and RMSE at both inference settings; SRG-flow's PCC is only about 0.003
higher. This points toward sticking with the original training method for now. However,
the checkpoints were selected using different validation Euler counts (20 for GiFlow,
5 for SRG-flow), so a final claim still needs retraining and early stopping under one
shared setting and multiple seeds. Both runs also drive `tau_t` close to zero, so the
prior-fitting issue remains. PSNR uses the peak-to-peak range of scored targets and is
sensitive to outliers.

## Known problem: the filtering factors degenerate

On this synthetic data Problem (5) drives

```
tau_s -> 0.0018   (essentially no spatial filtering)
tau_t -> 9.985    (pinned at the max_tau=10 bound)
```

`tau_t` runs to its bound because **Eq. (5)'s smoothness term
`tr(X_tau^T L_eta X_tau)` only involves the spatial Laplacian** — nothing in the
objective penalises large `tau_xi`. And the alignment term `||X_1 - X_tau||^2` is
genuinely minimised by heavy temporal averaging here, because the synthetic signal is a
slow random walk whose within-window mean is close to every sample in the window.

The result is a prior that is nearly flat in time and unfiltered in space — the opposite
of "graph-informed" — so the vector field has to regenerate all local temporal detail,
and linear interpolation (which exploits exactly that local continuity) wins. The paper
reports `tau` in the 0.6–1.2 range (Fig. 3), which this does not reproduce.

Note this is a property of Eq. (5) *as written* plus this particular signal, not
obviously an implementation bug — on real PM2.5 data, with strong diurnal structure, the
alignment term should bound `tau_xi` at a moderate value. Things to try:

1. `--max-tau 1.5` to force the paper's reported range.
2. `--prior-renormalize` — divides by the identically filtered mask, removing the
   shrinkage bias that zeros at missing entries introduce (a deviation from Eq. (4)).
3. `--normalized-laplacian` — with `L = D - A` and average degree ~6, `tau_s ~ 1` already
   collapses the spatial kernel to a global average, so the paper's `tau` range only
   looks sensible for a normalised Laplacian. A sweep is in the repo history.
4. Run the Appendix C.3 hyperparameter search; only defaults have been used so far.

## Training on Kaggle (free GPU)

CPU-only training is the bottleneck here, not memory. `kaggle/giflow_seed_iv.ipynb` is a
ready notebook that clones this repo, finds the uploaded data, runs the tests, trains on
CUDA and plots the curves.

```bash
python kaggle/make_notebook.py     # regenerate the notebook after editing the cells
```

Steps:

1. Pack the data locally (`scripts/pack_seed_iv.py`, above) - one subject is ~80 MB, all
   17 subject-sessions ~1.3 GB.
2. Upload it at kaggle.com/datasets -> **New Dataset**.
3. New Notebook -> **File -> Upload Notebook** -> `kaggle/giflow_seed_iv.ipynb`.
4. Notebook settings: **Accelerator = GPU T4 x2**, **Internet = On** (needed for the clone).
5. **+ Add Input -> Datasets** -> your upload, then set `SEED_NPZ` in the config cell to
   the path the "find the data" cell prints.
6. **Save Version -> Run All** so it runs detached - interactive sessions are killed
   after ~20 min idle.

Caveats: ~30 GPU-hours/week quota, 9 h max per session; `/kaggle/working` is the only
writable path (~20 GB) and is what gets kept as output; T4 x2 exposes two GPUs but this
code uses one (no DataParallel wired in), so a second GPU only helps for running two
variants side by side.

## Hardware notes

Measured on the development machine — Intel Core i7-13700H (14 cores / 20 threads),
15.7 GB RAM, Intel Iris Xe integrated graphics, **no CUDA GPU**, `torch 2.12.0+cpu`:

| | |
|---|---|
| Model size | 163,841 trainable parameters |
| `tau` optimisation (30 epochs) | 23 s |
| Training epoch, synthetic N=50 | ~30–40 s steady state |
| Full run to early stop (25 epochs) | 65 min |
| Test pass (595 windows, 20 Euler steps) | 36 s |
| Peak RSS | ~0.73 GB |

The per-epoch validation pass runs the full 20-step Euler solver and costs about as much
as the training steps themselves. To cut wall-clock: `--euler-steps 5` (the paper's
Table 9 shows 5 steps loses very little), `--stride` > 1, `--max-windows`, or evaluate
less often. Run `python scripts/benchmark.py` to get projections for your own machine
and for the larger AQI (N=437) and PeMS08 (N=17856 steps) shapes.

## Deviations from the paper, and why

- **EMA warmup.** The paper's EMA decay is 0.9999. With warmup disabled the shadow
  weights sit at initialisation for thousands of steps, so early stopping fires on a
  frozen model. `min(decay, (1+step)/(10+step))` ramps it in.
- **Bounded `tau`.** Eq. (5) leaves `tau_xi` unbounded (see above), so a
  `max_tau`-scaled sigmoid is used by default. `--max-tau 0` restores the unbounded
  softplus.
- **Exact heat kernel by default.** Eq. (6) truncates the Taylor series; an
  eigendecomposition is exact, differentiable in `tau`, and cheap at these sizes.
  `--prior-mode taylor` uses the truncated form. Note the truncation is only usable for
  small `tau * spectral_radius` — at `tau = 1` with `L = D - A` the K=12 error is larger
  than the signal.
- **Training-time extra masking.** Written literally, the loss conditions on `X_1 * M`
  and is scored on the same `M`, which is trivially satisfiable. Following PriSTI/GRIN
  practice, a random subset of the visible entries is hidden each step and the loss is
  scored on what was hidden (`--train-keep-range`).
- **MAPE guard.** Targets with `|x| < 1e-2` are skipped, otherwise the ratio explodes.
- Window stride, batch size and the graph binarisation threshold for the synthetic set
  are not specified in the paper; defaults are stride 1, batch 32, threshold 0.1.

## License / attribution

Implementation code here is mine. The method, and all equation numbering referenced
above, are from the GiFlow paper (arXiv:2606.06682); the authors' own code is at
`github.com/zepengzhang/GiFlow`. The PDF is not redistributed in this repo.
