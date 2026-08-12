# Variational Generative Modeling for Forecasting Protein Diffusion from Molecular Dynamics

Reference implementation for the BCB '26 paper of the same name. The code
learns the lateral diffusion of seven PIEZO1 channels in a lipid bilayer
directly from coarse-grained molecular dynamics trajectories, and forecasts
future configurations as samples from a learned distribution over physical
states rather than as deterministic extrapolations.

Paper: https://doi.org/10.1145/3807503.3819451

Phuong Cam Thai\*, Mario Hidalgo-Soria\* and Jacob Ede Levine\* contributed
equally, and their order is random. Yun Lyna Luo (luoy@westernu.edu) and Sai
Chandra Kosaraju (skosaraju@cpp.edu) are the corresponding authors.

```
@inproceedings{thai2026var,
  author    = {Thai, Phuong Cam and Hidalgo-Soria, Mario and Levine, Jacob Ede
               and Wen, Chen Yun and Luo, Yun Lyna and Kosaraju, Sai Chandra},
  title     = {Variational Generative Modeling for Forecasting Protein
               Diffusion from Molecular Dynamics},
  booktitle = {17th ACM International Conference on Bioinformatics,
               Computational Biology and Health Informatics (BCB '26)},
  year      = {2026},
  doi       = {10.1145/3807503.3819451}
}
```

## Overview

A trajectory window of protein centroid positions is encoded into a stochastic
latent variable `z` that stands in for the unobservable physical state, and an
autoregressive decoder conditioned only on `z` generates the future. Physical
realism comes from periodic boundary wrapping, displacement clipping, and a
composite ELBO loss with steric repulsion and center-of-geometry drift terms.

Five models are reported. They share the encoder rasterization, the
autoregressive prediction structure and the periodic boundary handling, and
differ in one component each:

| `--model-type` | Paper name  | Difference from the base model                                     |
|----------------|-------------|--------------------------------------------------------------------|
| `var`          | VAR         | Base model: CNN-LSTM encoder, diagonal Gaussian latent, GRU decoder |
| `var_mulstm`   | VAR-MuLSTM  | Three LSTMs read the window at rates 1, 5 and 10; states concatenated |
| `var_dls`      | VAR-DLS     | Decoder emits a mean and variance per protein per step and samples  |
| `var_gmm`      | VAR-GMM     | Latent is a K-component full-covariance Gaussian mixture (K = 7)    |
| `var_sde`      | VAR-SDE     | Mixture latent, non-recurrent MLP decoder, latent redrawn each step  |

Four comparison models are included:

| Where                      | Role                                                           |
|----------------------------|----------------------------------------------------------------|
| `model_cnn_ar.py`          | CNN baseline, the frozen reference implementation              |
| `--model-type gat`         | GAT baseline, graph attention replaces the CNN raster, xy only |
| `baselines/graphormer3d`   | Graphormer-3D, ported from the official repository             |
| `baselines/score_dynamics` | Score Dynamics, vendored from LLNL graphite                    |

## Installation

```bash
conda create -n vardiff python=3.11
conda activate vardiff
pip install -r requirements.txt
```

The Score Dynamics baseline additionally needs PyTorch Geometric and the
graphite package:

```bash
pip install torch-geometric
pip install git+https://github.com/LLNL/graphite.git
```

Nothing else in the repository depends on either, including Graphormer-3D,
which is a self-contained port.

## Data

`data/unwrapped_output1.csv` holds replica 1: 7 PIEZO1 channels diffusing in a
membrane of 371,133 lipids, simulated with LAMMPS under a solvent-free
coarse-grained model. Frames are 50 fs with a 500 ps stride. Coordinates are
in Angstrom, in a periodic box of edge 3440.3 A (344.03 nm).

The loader keeps frames 4762 to 11103 inclusive (6342 frames) and takes the
centroid xy of each protein, giving arrays of shape `(T, 7, 2)`.

## Usage

Train, roll out, and score:

```bash
python train.py --model-type var --max-epochs 1000
python eval.py  --model-type var --ckpt outputs/var/best.ckpt --pred-frames 20000
python analyze.py --npz outputs/rollout_pred_gt.npz
```

Training runs in z-normalized coordinates by default, so `eval.py` needs the
same `--normalize` setting the checkpoint was trained with. It rolls out in
that space and converts back to Angstrom before saving, so predictions and
ground truth are always scored on the same scale.

`analyze.py` prints the anomalous exponent, the Van Hove variance and the
non-Gaussian parameter at each lag, for every position array in the file:

```
array       frames             alpha         s2@100      s2@500     s2@1000     s2@2000
------------------------------------------------------------------------------------------
gt            6342     1.107 +/-0.010      4024.33    19854.32    39491.29    99294.92
```

Variances are in Angstrom^2; divide by 100 for the nm^2 of Table 1.

VAR-SDE is trained on longer rollouts and evaluated by chunked rollout, where
the encoder is re-applied every `--future-len` frames while the latent is
redrawn at every step in between:

```bash
python train.py --model-type var_sde --future-len 100
python eval.py  --model-type var_sde --future-len 100
```

The external baselines share the evaluation path. Prepare their input once,
then train and score:

```bash
python baselines/prepare_data.py

cd baselines/graphormer3d
python train.py --seed 0 --out-dir outputs/seed0
python eval.py --ckpt outputs/seed0/best.ckpt --out-dir outputs/seed0
cd ../..

python analyze.py --npz baselines/graphormer3d/outputs/seed0/rollout_pred_gt.npz
```

Both baselines write `pred` and `gt` as the same `(T, N, 2)` xy arrays the VAR
family writes, so `analyze.py` scores them without special-casing.

## Repository layout

```
var_model/            model components and the Lightning orchestrator
  encoders.py         CNN-LSTM, multi-rate CNN-LSTM, GAT-LSTM
  latents.py          diagonal Gaussian and full-covariance Gaussian mixture
  decoders.py         autoregressive GRU, stochastic GRU, MLP
  losses.py           the six loss terms
  metrics.py          TAMSD, Van Hove, non-Gaussian parameter, Gaussian fit
  trajectory_model.py orchestrator, training step, loss composition
  registry.py         name to class registries
  factories.py        name to configured model
  voxelizer.py        differentiable Gaussian rasterization
  pbc.py              periodic boundary helpers
train.py              training entrypoint
eval.py               autoregressive and chunked rollout
analyze.py            transport metrics for any model's output
animate.py            renders a rollout to video
dataset.py            sliding-window dataset over the CSV
model_cnn_ar.py       CNN baseline, frozen reference
baselines/            Graphormer-3D and Score Dynamics
tests/                component and metric tests
```

## Adding a variant

Components are swapped by name. Implement the contract in `encoders.py`,
`latents.py` or `decoders.py`, register the class, and add a factory:

```python
@register_model("my_variant")
def build_my_variant(**overrides):
    cfg = {**_V1_DEFAULTS, **overrides}
    return _model(cfg, _encoder_cfg(cfg), latent_cfg, decoder_cfg)
```

Then train with `--model-type my_variant`.

## Tests

```bash
pytest tests/ -q
```

The metric tests check numbers rather than shapes: free Brownian motion must
return an exponent of 1 and a non-Gaussian parameter of 0, ballistic drift must
return 2, and unwrapping must invert periodic wrapping. The variant tests pin
the mechanism that defines each model, since a shape check passes even when the
distinguishing component is miswired.

## Notes on reproduction

`var` reproduces the frozen `model_cnn_ar.ProteinTrajectoryVAE` exactly: same
submodule construction order, so the same RNG draw under a fixed seed, and
bit-equal forward outputs. The test suite checks all 30 weight tensors.

Metrics were validated against processes with analytic answers and against the
published MD row of Table 1. On the 6342-frame slice above, the ground truth
returns an anomalous exponent of 1.107 +/- 0.010 against the reported 1.09, and
a fitted Van Hove variance of 40.2 nm^2 at a lag of 100 frames against the
reported 42.49.

Two estimators of the Van Hove variance are reported. `sigma2` is the width of
the Gaussian of Eq. 17 fitted to the measured curve, which is the quantity in
Table 1. `sigma2_moment` is the sample variance of the displacements. They
agree while displacements are Gaussian and separate once they are not, which is
itself the effect being measured.

## License

MIT, see `LICENSE`.

Graphormer-3D is adapted from https://github.com/microsoft/Graphormer (MIT,
Copyright Microsoft Corporation). Score Dynamics is adapted from
https://github.com/LLNL/graphite (MIT, Copyright 2022 Tim Hsu). Both are
described in the paper's Supplementary Section S4, along with the
modifications made for this system.

## Acknowledgments

Supported by NIH R01 HL179692 (Y.L.L.) and a Cal Poly Pomona seed fund
(S.C.K.).
