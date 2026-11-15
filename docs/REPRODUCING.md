# Reproduction notes

## Locked study design

The spatial benchmark contains 540 runs: two target countries, six objectives,
three budgets, five region rotations, and three optimization seeds. Estonia's
matched-random comparison contains 90 runs for cross-entropy and inverse-square-
root weighting under the same budgets, folds, and seeds.

The six objectives are cross-entropy, inverse-square-root weighting, Balanced
Softmax, effective-number weighting (beta=0.9999), focal loss (gamma=2), and
Dirichlet Prior Augmentation (alpha=3, tau=0.5).

Adaptation and validation labels are sampled separately. Validation macro-F1
selects a target checkpoint. The same checkpoint supplies raw probabilities and
probabilities scaled by validation-NLL-fitted temperature. Test labels must not
select checkpoints, temperatures, or hyperparameters.

## Required inputs

Use the dataset version and checksums in `data_and_checkpoint_manifest.json`.
Provide the official Latvia source split, the identified source checkpoint,
packed observations, and the exact locked target split JSON files. The code
repository does not include these inputs. Historical unbudgeted local split
files are not substitutes for the locked budgeted splits.

The source checkpoint SHA-256 is
`916548e2caae9e1de2097dc05066b6fe99a1bea6dc5df1decf4eca2c2c42be58`.
Source-pretraining details are incomplete; exact target-stage reproduction
depends on this checkpoint rather than an assumed equivalent newly trained one.

## Workflow

1. Prepare and verify inputs, then pack arrays with
   `python -m eurocrops_reliability.packing --help`.
2. Configure the paths in the experiment launchers and run the desired locked
   matrix. Launching a full matrix requires substantial GPU time.
3. Audit and summarize runs with `summarize_strong_baselines.py` and
   `summarize_matched_random.py`. Their `--help` describes explicit path inputs.
4. Export source data with `export_manuscript_source_data.py` and render tables
   with `render_strong_baseline_manuscript_tables.py`.
5. With the original figure-source inputs available under the expected layout,
   use `scripts/build_rs_figures.py` for the expanded manuscript figure workflow.
   `scripts/build_submission_figures.py` contains the earlier base figure workflow.

## Expected audit gates

- Estonia spatial matrix: 270 audited runs.
- Portugal spatial matrix: 270 audited runs.
- Joint spatial benchmark: 540 audited runs.
- Estonia matched-random matrix: 90 audited runs.
- Each target run requires finite metrics, a target checkpoint, and readable
  validation/test predictions with split-derived counts.

## Release boundaries

This checkout contains the current scientific Python and shell sources, with
standalone documentation. It excludes raw observations, weights, prediction
arrays, split archives, internal remote-execution records, and manuscript drafts.
No training was launched as part of preparing this code release. The published
package does not include the author's private submission-finalization tooling.
