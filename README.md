# Crop Transfer Reliability

Code accompanying **Class Discrimination and Predictive Reliability Can Diverge
in Cross-Regional Crop Mapping**.

The project evaluates class recognition, probability quality, and selective risk
for a Latvia-pretrained temporal Transformer adapted to Estonia and Portugal.
The main comparison covers six objectives, three label budgets (1%, 5%, 10%),
five geographic rotations, and three optimization seeds. It also includes a
count-matched random control for Estonia and exploratory analysis scripts.

## Repository contents

- `eurocrops_reliability/src/`: data packing, temporal model, training objectives,
  metrics, regional splits, resampling, and prediction analysis.
- `eurocrops_reliability/scripts/`: experiment launchers, matrix auditing,
  summary/source-data export, prior-adjustment analysis, and random-forest analysis.
- `eurocrops_reliability/tests/`: scientific package and analysis regression tests.
- `scripts/`: manuscript figure generation and figure audit scripts.
- `data_and_checkpoint_manifest.json`: dataset/checkpoint checksums and historical
  execution-environment information.

This is a **code-only release**. Datasets, locked target split files, model
checkpoints, prediction arrays, and manuscript figure source data are not
included. No new experiment results are implied by publishing these scripts.
Internal submission-workspace tests and remote approval-log tests are omitted.

## Installation

Python 3.10 or newer is required. Install a PyTorch build suitable for the local
CPU/CUDA environment, then install the package and test/plotting dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

For the core package only:

```bash
python -m pip install -e ./eurocrops_reliability
```

## Tests

Run from the repository root after installation:

```bash
python -m pytest eurocrops_reliability/tests -q
```

Model and training tests require PyTorch. The analysis tests exercise synthetic
inputs and do not require downloading the experimental dataset.

## Dataset and exact-reproduction inputs

Download **EuroCropsML version 7** from
<https://doi.org/10.5281/zenodo.12168505> and verify the archive checksums in
`data_and_checkpoint_manifest.json`.

Exact reproduction of the reported target-stage results also requires the
identified Latvia source checkpoint and the locked, budgeted regional split
files. These are not distributed here. Generated example splits must not be
treated as the exact locked experimental splits. The historical source-training
configuration is not fully verified; training a new source model need not
reproduce the recorded checkpoint hash.

The figure scripts expect the original `manuscript/source_data/` layout and,
where applicable, `release_inputs/` summary files. They are provided as code;
the required source-data files are not bundled.

## Running experiments

The package-level [README](eurocrops_reliability/README.md) documents packing,
training, summarization, and export commands. All data locations must point to
the user's own downloaded/prepared inputs. Shell launchers use Bash and a
PyTorch environment; configure their paths before launching GPU experiments.
See [reproduction notes](docs/REPRODUCING.md) for the locked evaluation policy
and expected audit counts.

For example, after providing the required inputs, configure the main launcher
from the repository root:

```bash
SOURCE_SPLIT=/path/to/latvia/region_split.json \
SOURCE_CHECKPOINT=/path/to/latvia/source_best.pt \
PACKED=/path/to/packed_lv_ee_common \
TARGET_SPLIT_ROOT=/path/to/budgeted_spatial_folds \
RUN_ROOT=/path/to/new/estonia-runs \
TARGET=estonia GPUS="0" \
bash eurocrops_reliability/scripts/run_strong_baselines_locked.sh
```

Set `DRY_RUN=1` to print the planned tasks without starting training. The
launcher locates the package directory automatically; `PROJECT` can override it.
For Portugal, set `TARGET=portugal` and provide its packed cache and locked splits.

## Scope and interpretation

The main study uses one source checkpoint, one architecture, one year, and two
target countries. Adaptation and validation labels are separately budgeted.
Validation macro-F1 selects checkpoints; validation NLL fits temperature.
Probability quality, calibration, and confidence ranking are distinct outcomes.
The supplementary prior-adjustment script does not establish that its analysis
was executed on the original real-logit archive.

## Licence

A software licence has not yet been selected. See `LICENSE_PENDING.txt`.
EuroCropsML and other external inputs retain their own licences.
