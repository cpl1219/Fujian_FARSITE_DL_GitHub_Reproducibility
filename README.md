# Fujian FARSITE Coupling and Deep Learning Reproducibility Package

This repository contains the processed data, model implementation, experiment
configuration, trained checkpoints, and tabular results for a paired comparison
of original FARSITE and wind-fire-coupled FARSITE labels in Fujian Province,
China.

The primary learning model is an integrated two-stream network with a ConvLSTM
dynamic encoder, a static/environmental encoder, spatial-channel gated
alignment, multi-head cross-attention fusion, and a U-Net decoder. The two
training variants use identical scenarios, splits, inputs, optimization, and
evaluation settings; only the simulator used to generate the fire-mask labels
differs.

## Repository status

- The 600 processed simulated scenarios used for training and evaluation are
  included: 300 original-FARSITE cases and 300 coupled-FARSITE cases.
- The 59 processed external real-fire cases used by the diagnostic pilot are
  included.
- The two seed-42 primary-model checkpoints and the reported simulated-domain
  result tables are included.
- Raw geospatial rasters and full perimeter archives are not tracked because
  they total more than 3 GB. Their sizes and SHA-256 hashes are recorded in
  `data/raw_data_inventory/raw_assets_sha256.csv` for deposition in Zenodo or
  another archival repository.
- `results/external_pilot_legacy/` contains the earlier ConvLSTM+U-Net pilot,
  not the integrated primary model. It is retained for provenance and must not
  be presented as primary-model external validation.
- The simulator source is a provenance snapshot. The exact executable/commit
  that generated the coupled outputs still requires final verification before
  the repository is cited as a fully reproducible simulator build.

## Layout

```text
configs/                 Portable experiment settings
data/processed/          NPZ samples for baseline, coupled, and real pilot data
data/manifests/          Scenario metadata and split records
data/simulation_inputs/  FARSITE input and ignition files for 300 scenarios
data/raw_data_inventory/ Checksums for large assets stored outside Git
models/                  Primary integrated-model checkpoints
results/simulation/      Paired simulator and stratified burned-area tables
results/main_model/      Primary-model metrics and training histories
results/external_pilot_legacy/  Diagnostic legacy external results
figures/                 Selected result figures in PNG and PDF
scripts/                 Preprocessing, training, evaluation, and verification
simulator/               FARSITE source snapshot and provenance warning
docs/                    Dataset and reproducibility documentation
```

## Installation

The NPZ files and PyTorch checkpoints are configured for Git LFS.

```bash
git lfs install
git clone <repository-url>
cd fujian-farsite-coupled-dl
git lfs pull
conda env create -f environment.yml
conda activate fujian-fire-dl
python scripts/verify_package.py
```

For CUDA training, install the PyTorch build appropriate for the local NVIDIA
driver if the environment resolver selects a CPU-only build.

## Evaluate the supplied checkpoints

```bash
python scripts/evaluate_integrated_model.py
```

Add `--make-figures` to regenerate the primary result figures after evaluation.

## Re-train the paired models

```bash
python scripts/train_integrated_model.py --train-variant baseline --seed 42 --tagged-output --epochs 100 --batch-size 8 --patience 20
python scripts/train_integrated_model.py --train-variant coupled --seed 42 --tagged-output --epochs 100 --batch-size 8 --patience 20
python scripts/evaluate_integrated_model.py --make-figures
```

Equivalent one-command workflows are provided in `run_reproduction.ps1` and
`run_reproduction.sh`.

## Reported same-source test results

| Training/evaluation labels | F1 | IoU | AUPRC | Area MAE (ha) |
|---|---:|---:|---:|---:|
| Original FARSITE | 0.766 | 0.620 | 0.825 | 30.43 |
| Coupled FARSITE | 0.877 | 0.780 | 0.934 | 3.75 |

These are same-source simulated-domain results. They do not establish that the
coupled simulator is universally more realistic, and they should not be
interpreted as conclusive real-fire transfer performance.

## Data and citation

See `docs/DATASET.md` for the NPZ schema and `docs/REPRODUCIBILITY.md` for the
complete experiment protocol. Before public release, replace the repository and
archive placeholders in `docs/DATA_AVAILABILITY_TEMPLATE.md`, add the final
article citation, and select explicit software and data licenses.

