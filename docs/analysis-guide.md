# Study details and supplementary results

[README](../README.md) · [Panel data](panel-guide.md) · [Commands](native-commands.md)

Figures 1–6 show the original artwork. Independent scripts redraw group summaries. Individual trajectories require authorized inputs.

[Retrospective training and the five development figures](../docs/archived-workflow.md)

Mean absolute error (MAE) measures readout error. The continuous ranked probability score (CRPS) measures probabilistic forecast error. The 12.59% reduction pertains to the readout. The CRPS interval includes zero, and we did not test equivalence.

The [direct-state source table](../data/panels/eeg_subspace_effects.csv) covers 16 participants, 1,437 matched windows and five frozen model seeds. Seeds are averaged within participants before paired participant-level effects and intervals are computed.

![Direct-state comparison against matched random and no edit, with reported 95% intervals](../figures/main/Figure_6.png)

This [derived chart](../src/visualization/plot_contrasts.py) displays the four public estimates and intervals. The 1-s interval includes zero against the matched control and excludes zero against no edit. These comparisons answer different questions. The chart does not reconstruct individual outcomes or the original manuscript figure.

## Analysis details

The EEG contrasts summarise 1,437 matched windows from 16 participants and five model seeds. The readout and subspace examples use generated arrays to test the calculations. They do not estimate participant effects.

| Figure or analysis | Comparison | Code and sources |
| --- | --- | --- |
| EEG readout | Compare fixed and refitted readouts | [dev_representation_metrics.py](../scripts/dev_representation_metrics.py) · [check_readout.py](../examples/check_readout.py) |
| State intervention | Compare targeted changes with matched random changes and no edit | [dev_eeg_subspace.py](../scripts/dev_eeg_subspace.py) · [eeg_subspace_effects.csv](../data/panels/eeg_subspace_effects.csv) |
| Matched development summaries | Independently estimate reader recovery or direct effects from approved per-seed losses | [development_summary.py](../src/virtual_disembodiment/development_summary.py) |
| Forecast validation | Score the same eligible windows for both models | [prediction_scores.py](../src/virtual_disembodiment/prediction_scores.py) · [fidelity_gate.py](../src/virtual_disembodiment/fidelity_gate.py) |
| Intervention checks | Check rank and displacement matching | [methods.md](../docs/methods.md) · [check_subspace.py](../examples/check_subspace.py) |

With authorized inputs, use `--replay-readout` to check the interval in the original resampling order. Run `python -m examples.check_forecast --summary /secure/validation.json` to check the 5% criterion from three archived horizon scores per model. Neither command fits a model or reopens a protected test. Keep inputs outside this checkout. See the [reproduction guide](../docs/reproduction.md) for formats and limitations.

## Evidence and limits

| Analysis | Included here | Additional inputs |
| --- | --- | --- |
| Future-EEG prediction | Causal features, windows, native dynamics and probabilistic scoring | Source signals, frozen participant roles, dosing scenario, checkpoints and evaluation arrays |
| Representation geometry and reader recovery | Geometry and ridge utilities, generated-data examples | Condition-specific states, matched windows and participant-level results |
| EEG-readable subspace intervention | Subspace fitting, state edits, generated-data example and four aggregate effects | Five frozen models, evaluation arrays and per-window intervention records |

The original study scores 1-, 5- and 15-s EEG targets with CRPS weights of 0.2, 0.3 and 0.5. Development readouts and model interventions are exploratory analyses. The original validation conclusion and 5% criterion are unchanged. See the [reproduction guide](../docs/reproduction.md) for methods and input requirements.

[Methods](../docs/methods.md) · [Reproduction guide](../docs/reproduction.md) · [Data sources](../docs/data-availability.md) · [Downloads](../DOWNLOADS.md)

## Sources, citation and terms

[Terms for derived data and third-party materials](../data/LICENSE.md)

Code and software documentation are available under the [MIT License](../LICENSE). Source recordings retain the provider's terms. Data and software licenses apply separately.

For the study, cite the manuscript title at the top of the [README](../README.md).

[Code provenance and independent redraws](recovery.md)
