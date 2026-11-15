# EuroCropsML Cross-Region Reliability

This project reproduces the EuroCropsML temporal Transformer and evaluates
few-label cross-region crop adaptation under locked, geography-independent
protocols in Estonia and Portugal. The analysis jointly reports discrimination,
probability quality and selective-prediction reliability, and includes an exact
count-matched parcel-random control for Estonia.

## Research setup

- Input release: EuroCropsML version 7, Zenodo DOI
  `10.5281/zenodo.12168505` (archive checksums are recorded in the repository-root
  `data_and_checkpoint_manifest.json`).
- Source domain: Latvia 2021.
- Development target: Estonia 2021.
- Pre-specified external target: Portugal 2021, locked before primary loss evaluation.
- Main closed-set task: the crop classes present in all five Estonian NUTS-3
  regions.
- Target label budgets: 1%, 5%, and 10%, applied independently to both the
  target training-region pool and the geographically separate validation
  region. Sampling is stratified with at least one label per observed class;
  all remaining validation parcels are recorded as `val_unlabeled` and are not
  used for checkpoint selection or calibration.
- Evaluation: five rotating geographic folds. One NUTS-3 region is used for
  testing, the next for validation, and the remaining three for adaptation.
- Baseline: the official one-layer temporal Transformer configuration
  (`d_model=128`, four heads, feed-forward width 264), supervised on the source
  and then fine-tuned on the labeled target subset.
- Final methods: cross-entropy, inverse-square-root weighting, Balanced
  Softmax, effective-number weighting (`beta=0.9999`), focal loss (`gamma=2`),
  and Dirichlet Prior Augmentation (`alpha=3`, `tau=0.5`). Target-domain runs
  use a random target head, batch size 16, a 300-epoch ceiling, a 150-epoch
  minimum, and patience 50.

The official EuroCropsML few-shot split randomly distributes Estonian parcels
between train, validation, and test. This project audits that spatial mixing,
uses disjoint NUTS-3 regions for the principal evaluation, and constructs a
matched random control that preserves the exact parcel universe and classwise
member counts of every spatial fold.

## Commands

Run the commands below from the `eurocrops_reliability/` directory after
installing the package from the repository root.

Create geographic target folds:

```bash
python -m eurocrops_reliability.splits \
  --official-all /path/to/split/latvia_vs_estonia/finetune/region_split_all.json \
  --output-dir artifacts/spatial_folds \
  --random-control-dir artifacts/random_control
```

Run one baseline fold after the dataset is available:

```bash
python -m eurocrops_reliability.packing \
  --archive /path/to/preprocess.zip \
  --split /path/to/split/latvia_vs_estonia/pretrain/region_split.json \
          artifacts/spatial_folds/fold-EE001/ratio-0.01.json \
  --output-dir /path/to/packed-cache

python -m eurocrops_reliability.train \
  --packed-root /path/to/packed-cache \
  --source-split /path/to/split/latvia_vs_estonia/pretrain/region_split.json \
  --target-split artifacts/spatial_folds/fold-EE001/ratio-0.01.json \
  --output-dir runs/EE001-r001-seed0 \
  --device cuda:0
```

Create the locked auxiliary protocols:

```bash
python scripts/create_portugal_external_protocol.py --help
python scripts/create_matched_random_controls.py --help
```

Configure the input paths described in the root README before running
the four additional training objectives for one country. `GPUS` may list any
available CUDA devices; every task writes a separate log and return-code file.

```bash
TARGET=estonia \
GPUS="0 1 2 3 4 5 6 7" \
RUN_ROOT=/path/to/runs/estonia-strong-baselines-locked-v1 \
bash scripts/run_strong_baselines_locked.sh

TARGET=portugal \
GPUS="0 1 2 3 4 5 6 7" \
RUN_ROOT=/path/to/runs/portugal-strong-baselines-locked-v1 \
bash scripts/run_strong_baselines_locked.sh
```

The two new matrices contain 180 runs per country (four methods, three label
budgets, five folds and three seeds). Together with the audited cross-entropy
and inverse-square-root matrices, the final spatial benchmark contains 540
runs. After all files pass the completion audit, generate the locked summary:

```bash
PYTHONPATH=src python scripts/summarize_strong_baselines.py \
  --runs-root /path/to/runs \
  --project-root /path/to/eurocrops_reliability \
  --output /path/to/locked_summary.json
```

After the joint audit succeeds, export deposit-ready figure and table source data:

```bash
python scripts/export_manuscript_source_data.py \
  --input /path/to/locked_summary.json \
  --output-dir /path/to/manuscript/source_data/strong_baselines
```

The exporter refuses an incomplete design or failed batch gate. It writes tidy
group summaries, paired CE comparisons, fold effects, rankings, all 540
run-level metric records, 1,620 artifact checksum records, a data dictionary,
README and checksum manifest. The metric exports include the six primary
temperature-scaled metrics plus uncalibrated ECE, NLL, AURC and Brier
sensitivity values from the same test logits.

Render the same audited JSON into manuscript and supplementary tables plus a
machine-readable claim ledger:

```bash
python scripts/render_strong_baseline_manuscript_tables.py \
  --input /path/to/locked_summary.json \
  --output-dir /path/to/manuscript/generated/strong_baselines
```

The renderer also creates a dedicated uncalibrated reliability sensitivity
table. The primary claim ledger labels an effect as improved or worsened only when the entire
fold-first hierarchical 95% interval lies in the corresponding metric-aware
direction; all intervals crossing zero remain explicitly uncertain.

Before launching Portugal, run `summarize_strong_baselines.py` with
`--targets estonia` to
enforce a 270-run Estonia-only gate (90 audited CE/inverse-square-root runs plus
180 new strong-baseline runs). The command must report 270 readable models,
validation predictions and test predictions, 180 successful strong-baseline
return codes, and a zero batch return code.

The summarizer rejects incomplete matrices and configuration drift, verifies
split-derived counts and the source checkpoint, and reports paired hierarchical
bootstrap intervals, ranks and cellwise wins for macro-F1, accuracy, ECE, NLL,
AURC and Brier score, together with uncalibrated reliability sensitivities.

Run the relevant regression suite with:

```bash
PYTHONPATH=src python -m pytest \
  tests/test_strong_baseline_summary.py \
  tests/test_matrix_analysis.py \
  tests/test_resampling.py \
  tests/test_splits.py \
  tests/test_prediction_analysis.py \
  tests/test_external_protocol.py -q
```

## Historical screening gate

The method extension is selected only after the baseline diagnostics are
available:

1. If relative phenology shift predicts errors, add dual calendar/peak-relative
   temporal encoding.
2. If high-confidence errors dominate, add validation-region calibration and
   uncertainty-aware pseudo-label filtering.
3. If rare/shared classes collapse, add class-balanced target prototypes.

These screening branches were exploratory. The submission matrices use only
the six locked final methods and do not select a method from test outcomes.
