# Reproduction guide

[Original commands run in the prepared directory · 原工程命令在还原目录执行](layout.md)

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · [Figures and analyses](../README.md#figures-and-analyses) · **Reproduction guide** · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

The source tables contain study estimates. The examples use generated inputs and do not reproduce participant forecasts.

## Software verification

The [quick-start commands](../README.md#getting-started) exercise the tested portable code paths. Unit tests cover participant grouping, causal windows, paired interventions and score alignment. The generated readout example uses disjoint calibration and evaluation participants. The generated direct-state example checks that the target and control bases are orthogonal, each edit has the same per-state norm, and the targeted change alters the fitted reader. These checks use no clinical data or model checkpoints.

## Map the manuscript to the released materials

Figure numbers refer only to the [manuscript identified in this snapshot](../README.md). Later revisions can differ.

| Figure | What can be checked | Additional material needed |
| --- | --- | --- |
| 1 · Conceptual framework | [Methods](methods.md) describe the intervention and scoring logic. | Original diagram source for the exact layout. |
| 2 · Input, readout and forecast | [Reader utilities](../scripts/dev_representation_metrics.py) and [forecast scoring](../src/virtual_disembodiment/prediction_scores.py). | Condition-specific states, predictions, frozen roles and matched windows. |
| 3 · Relative readout changes | Inspect the diagnostic reader and [generated demonstration](../examples/check_readout.py). | Original arm-specific errors and participant matching. |
| 4 · Readout recovery | The [development summary](../src/virtual_disembodiment/development_summary.py) accepts already scored losses for directed attenuation. | Restricted per-person, per-seed losses to independently check the reported 12.59% reduction. |
| 5 · Calibration and sensitivity | Reader calibration code is available. | Original calibration inputs, sensitivity runs and panel source data. |
| 6 · Direct-state attenuation | [Redraw four public aggregates](../src/visualization/plot_contrasts.py) or recompute contrasts from authorized losses. | Original matched records and model checkpoints for an independent end-to-end rerun. |

The [direct-state source table](../data/panels/eeg_subspace_effects.csv) includes the four pairwise effect and interval rows from the completed development summary, without participant records. Its aggregate parent summary has SHA-256 `c6ed8a8e50f3c4628d54bbe6fd77ef8f1e352cc0cd38ca11cdbec1fc206aaea3`. The [archived subspace source](../scripts/dev_eeg_subspace.py) has SHA-256 `d6b506ffd877e5238941668c84ea340162e39b9d6776c0d9bca68b8bd1bf1d21`.

A complete raw-recording reproduction would additionally require the admitted source waves, the original participant roles, preprocessing and forcing bindings, the matched-window manifest, the authorized five frozen checkpoints and the evaluation arrays. The public code is not an entry point for the protected test. Participant-level figure panels are outside this snapshot.

### Redraw the public aggregate contrasts

Run `python -m examples.plot_contrasts contrasts.svg` from the repository root. This standard-library command accepts a new output path, checks that each control appears once per metric, and plots the reported point estimates and intervals. The [preview](../figures/previews/contrast-check.svg) uses original units for MAE and millionths for 1-s CRPS. Each effect subtracts its specified control from the targeted condition. This is a derived view of the aggregate table. It cannot recover participant-level variance.

### Recheck paired development statistics with approved inputs

The commands below require existing, authorized development data. Keep these CSVs outside the repository. Use the five actual seed labels from the frozen run in place of `A B C D E`. The independent resampling seed `42` is an example.

```bash
python -m virtual_disembodiment.development_summary readout /secure/readout_seeds.csv --seeds A B C D E --bootstrap-seed 42
python -m virtual_disembodiment.development_summary state /secure/state_losses.csv --seeds A B C D E --bootstrap-seed 42
```

Both inputs are UTF-8 CSVs with a header. Use the matched development subset only. Each row describes one participant, one model seed and one measurement condition. The common columns are `subset` (always `matched`), `person` (opaque text), `seed`, `windows` (participant window count), `condition` and `loss` (nonnegative participant mean for that seed). Verify membership and exact window keys against the approved input manifest before exporting. The summary checks completeness, paired counts and uniqueness. Counts alone cannot certify window identity.

| Mode | Additional fields and conditions | Estimator |
| --- | --- | --- |
| `readout` | Selects `target=current_eeg` and `condition=directed`. Requires `readout=fixed` and `readout=refit` with diagnostic MAE. | For each participant, average the five seeds separately for fixed and refitted readers. Compute 100 × (fixed − refit) / fixed, then average the 16 percentages. Use 10,000 participant bootstrap draws. |
| `state` | Provide `metric=current_eeg_standardized_mae` and `metric=1s_eeg_crps`, each with `condition=targeted`, `matched_random` and `no_edit`. | Average seeds per participant and condition. Subtract each control separately from targeted. Average paired differences across participants. Use 20,000 participant bootstrap draws. |

Each command prints aggregate JSON. Reported intervals use the 2.5th and 97.5th percentiles of independent participant resamples. Comparing rounded point estimates with the manuscript is meaningful only with the original matched inputs. Exact recreation of the historical interval endpoints also requires the original ordering and resampling state. [Unit tests](../tests/native/test_development_summary.py) use generated losses, with unequal denominators that expose a ratio of group means.

For an exact readout interval check, add `--replay-readout` to the first command, use the original analysis seed for `--bootstrap-seed`, and preserve the original lexicographic participant order. The report used one NumPy random stream. Before calculating current EEG recovery it drew 18 arm intervals (three targets × three conditions × two readers) and 15 paired seed intervals (three targets × five seeds), each with 10,000 resamples of 16 participants. This option advances the stream by those draws. It does not verify the earlier contrasts or infer the seed. Leave it off for independent resampling or for state interventions.

### Check forecast scoring without loading a model

Run `python -m examples.check_forecast`. The [example](../examples/check_forecast.py) writes two temporary generated NPZ files and verifies the Gaussian CRPS against a closed-form value. It accepts reordered rows and rejects a shifted forecast origin. This checks the scoring code only.

To check the single reported gain from a previously authorized validation summary, run `python -m examples.check_forecast --summary /secure/validation.json`. The file must contain `horizons_s` [1, 5, 15], `weights` [0.2, 0.3, 0.5], `minimum_relative_gain` 0.05, `protected_test_opened` false, two full-precision triples (`coupled_horizon_crps`, `neural_history_horizon_crps`) and the saved fractional gain `coupled_relative_improvement_over_neural_history`. Check the source receipt and common cohort before use. The command compares the weighted gain to the archived gain within 1e−10. This arithmetic check cannot certify eligibility, window alignment, or any other validation criteria.

[Prediction arrays](../src/virtual_disembodiment/prediction_scores.py) use the following fields for N windows.

| Key | Shape and meaning |
| --- | --- |
| `participant_id`, `recording_id` | (N,) nonempty text without outer whitespace |
| `forecast_origin_sec`, `observation_cutoff_sec` | (N,) nonnegative integer seconds, cutoff at or before origin |
| `supplied_forcing_mg` | (N, 15, 2) common specified dosing schedule |
| `neural_mean`, `neural_scale`, `observed_neural` | (N, 15, 16) means, positive scales and observed standardized EEG targets |
| `neural_target_mask` | (N, 15, 16) Boolean validity mask with at least one valid feature at each primary horizon |

The key is participant, recording and forecast origin. The paired arrays must agree on every key, cutoff, dosing schedule, mask and valid observed target. Average valid features at each horizon and weight 1, 5 and 15 s by 0.2, 0.3 and 0.5. Average windows within people, then seeds within people, then people equally. The [validation comparison](../src/virtual_disembodiment/fidelity_gate.py) uses 1 − coupled CRPS / preselected neural-history CRPS on the common eligible cohort. The original analysis did not meet 5%. Verifying that finding requires the frozen validation scores or arrays with their receipts. A 1-s intervention contrast cannot substitute for the validation comparison.

## Body input contrasts

Run `python -m examples.plot_body body.svg` with Matplotlib 3.6 or later. Use a new output name. The [seven aggregate contrasts](../data/panels/body_contrasts.csv) come from the information profile and weighted forecast summaries. Each row compares genuine body input with a reference in the matched sample of 16 participants. The weighted scores cover 1, 5 and 15 seconds across 1,437 matched windows.

The script checks the difference of means before drawing the archived 95% intervals. It does not resample participants. Slow body MAE decreased by 0.28601 while current EEG MAE increased by 0.01254. Weighted forecast CRPS increased by 0.00183 relative to EEG alone. All three forecast intervals include zero. The figure is an independent redraw.
