# Figures and analyses

[README](../README.md)

Figures 1–6 show the original artwork. Independent scripts redraw group summaries. Individual trajectories require authorized inputs.


## Figure 1

[Figure 1](../figures/main/Figure_1.png) · [Plot script](../src/visualization/overview.py)

**Computational framework**

Conceptual overview only.

[methods.md](methods.md)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 1A | Input conditions | — | [draw()](../src/visualization/overview.py#L10) |
| 1B | State representation | — | [draw()](../src/visualization/overview.py#L10) |
| 1C | History perturbation | — | [draw()](../src/visualization/overview.py#L10) |
| 1D | Predictive tests | — | [draw()](../src/visualization/overview.py#L10) |

## Figure 2

[Figure 2](../figures/main/Figure_2.png) · [Plot script](../src/visualization/plot_body.py)

**Readout and forecast errors**

load() separates MAE and weighted CRPS among 16 matched participants. Horizon-specific records are separate.

[body_contrasts.csv](../data/panels/body_contrasts.csv)

[plot_body.py](../src/visualization/plot_body.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 2A | MAE, four targets vs EEG | [body_contrasts.csv](../data/panels/body_contrasts.csv) | [load()](../src/visualization/plot_body.py#L19) |
| 2B | 16 matched participants, 15 horizons, three comparators | [forecast_steps.csv](../data/panels/forecast_steps.csv) | [refits.py](../src/visualization/refits.py) |
| 2C | Weighted CRPS, 1/5/15 s, three controls | [body_contrasts.csv](../data/panels/body_contrasts.csv) | [load()](../src/visualization/plot_body.py#L19) |
| 2D | CKA and RSA, 15 eligible participants. Refitting requires representations | [geometry_timecourse.csv](../data/panels/geometry_timecourse.csv) | [geometry()](../scripts/dev_representation_metrics.py#L39) |

## Figure 3

[Figure 3](../figures/main/Figure_3.png) · Artwork only

**Relative readout errors**

Requires within-person baselines. Group means cannot recover individual ratios.

[dev_representation_metrics.py](../scripts/dev_representation_metrics.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 3A | current_eeg · percent_delta, percent_lo, percent_hi | [information_profile.csv](../data/panels/information_profile.csv) | [compare()](../scripts/check_matched.py#L10) |
| 3B | history_eeg · percent_delta, percent_lo, percent_hi | [information_profile.csv](../data/panels/information_profile.csv) | [compare()](../scripts/check_matched.py#L10) |
| 3C | dosing_history · percent_delta, percent_lo, percent_hi | [information_profile.csv](../data/panels/information_profile.csv) | [compare()](../scripts/check_matched.py#L10) |
| 3D | body_slow · percent_delta, percent_lo, percent_hi | [information_profile.csv](../data/panels/information_profile.csv) | [compare()](../scripts/check_matched.py#L10) |

## Figure 4

[Figure 4](../figures/main/Figure_4.png) · [Plot script](../src/visualization/refits.py)

**Condition-matched refitting**

The [independent preview](../figures/previews/refit4.svg) averages the 16-participant MAE in each condition across seeds 3101–3105. Only [refit_means.csv](../data/panels/refit_means.csv) supplies the points. The [pre-plot checks](../src/visualization/refits.py#L15) use [refit_tests.csv](../data/panels/refit_tests.csv) to check four contrasts and apply Holm correction to the stored P values. A separate [matched-record audit](../scripts/check_matched.py#L10) compares [readout_arms.csv](../data/panels/readout_arms.csv) against authorised records. Panels 4C–D require paired losses.

[development_summary.py](../src/virtual_disembodiment/development_summary.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 4A | current_eeg · fixed vs refit | [refit_means.csv](../data/panels/refit_means.csv) | [render()](../src/visualization/refits.py#L69) |
| 4B | history_eeg · fixed vs refit | [refit_means.csv](../data/panels/refit_means.csv) | [render()](../src/visualization/refits.py#L69) |
| 4C | Participant interactions | [Input schema](recovery.md) | [check_recovery.py](../scripts/check_recovery.py) |
| 4D | Paired interval and sensitivity | [Input schema](recovery.md) | [check_recovery.py](../scripts/check_recovery.py) |

## Figure 5

[Figure 5](../figures/main/Figure_5.png) · [Plot script](../src/visualization/refits.py)

**Sensitivity and calibration**

The [seed preview](../figures/previews/refit5.svg) uses the fixed minus refitted MAE in refit_means.csv for each seed, under both random and directed perturbations. The directed values are checked against [seed_consistency.csv](../data/panels/seed_consistency.csv). Individual distributions and leave-one-out estimates require participant losses.

[development_summary.py](../src/virtual_disembodiment/development_summary.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 5A | Individual slow-body changes withheld | — | — |
| 5B | Directed recovery by seed, 3101–3105 | [refit_means.csv](../data/panels/refit_means.csv) | [render()](../src/visualization/refits.py#L69) · [check()](../src/visualization/refits.py#L15) |
| 5C | Positive overall and across all five seeds | [recovery_counts.csv](../data/panels/recovery_counts.csv) | [compare()](../scripts/check_matched.py#L10) |
| 5D | Leave-one-out estimates require individual losses | — | — |

## Figure 6

[Figure 6](../figures/main/Figure_6.png) · [Plot script](../src/visualization/plot_contrasts.py)

**State attenuation**

render() compares targeted attenuation with matched random edits and no edit for MAE and CRPS.

[eeg_subspace_effects.csv](../data/panels/eeg_subspace_effects.csv)

[plot_contrasts.py](../src/visualization/plot_contrasts.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 6A | Current EEG MAE vs random and no edit | [eeg_subspace_effects.csv](../data/panels/eeg_subspace_effects.csv) | [render()](../src/visualization/plot_contrasts.py#L34) |
| 6B | One-second CRPS vs random and no edit | [eeg_subspace_effects.csv](../data/panels/eeg_subspace_effects.csv) | [render()](../src/visualization/plot_contrasts.py#L34) |
| 6C | Individual changes unavailable | — | — |
| 6D | Individual changes unavailable | — | — |

[Code provenance and independent redraws](recovery.md)
