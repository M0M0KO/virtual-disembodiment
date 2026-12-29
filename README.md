# Virtual Disembodiment

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat)](#getting-started)
[![Release](https://img.shields.io/badge/release-v0.1.1-286090?style=flat)](https://github.com/M0M0KO/virtual-disembodiment/releases/tag/v0.1.1)
[![Code license](https://img.shields.io/badge/code-MIT-22863a?style=flat)](LICENSE)
[![Data license](https://img.shields.io/badge/data-source%20terms-007973?style=flat)](data/LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/M0M0KO/virtual-disembodiment?style=flat)](https://github.com/M0M0KO/virtual-disembodiment)
[![Stars](https://img.shields.io/github/stars/M0M0KO/virtual-disembodiment?style=flat)](https://github.com/M0M0KO/virtual-disembodiment/stargazers)
[![Forks](https://img.shields.io/github/forks/M0M0KO/virtual-disembodiment?style=flat)](https://github.com/M0M0KO/virtual-disembodiment/forks)

[中文](README.zh-CN.md) · [Main findings](#main-findings) · [Getting started](#getting-started) · [Figures and analyses](#figures-and-analyses) · [Reproduction scope](#reproduction-scope) · [Data availability](#data-availability)

**Manuscript** · *Decodable physiological information and predictive dependence in a brain–body model of propofol sedation*

## Overview

A decoder can recover recent EEG activity from a model’s internal state. Does the model use that information to forecast the next second?

We studied EEG and peripheral physiology during propofol sedation. Weakening directions that carried EEG information **made recent EEG harder to decode**. The change in forecast error one second ahead remained uncertain.

We examined how peripheral signals affected the model’s representations, EEG readout and forecast under a specified dosing scenario. We fitted readouts on calibration participants and evaluated them on a separate group.

## Main findings

**Reading Figure 2** · The readout measures access to recent EEG. The forecast measures how well the model predicts future EEG. Lower error is better for both.

![Reading Figure 2](figures/main/Figure_2.png)

**Source data** · [EEG subspace effects](data/panels/eeg_subspace_effects.csv) · [Body inputs · seven contrasts and redraw](docs/reproduction.md#body-input-contrasts) · [Intervention code](scripts/dev_eeg_subspace.py)

| Question | Comparison | Findings and scope |
| --- | --- | --- |
| Does body input change the representation? | We assessed access to slow peripheral signals and forecast performance separately. | Genuine body input improved linear access to slow physiological features. The original future-EEG comparison did not meet the prespecified 5% improvement criterion. |
| Can a new readout recover access to recent EEG? | We compared a fixed readout with a refitted readout of the same capacity after changing the history pathway. | Refitting an equal-capacity reader reduced current-EEG diagnostic MAE under directed attenuation by a mean **12.59%** relative to the fixed reader, with a **95% interval of 10.82–14.42%**, across **16 matched evaluation participants**. |
| Does the forecast rely on the same directions? | We matched random and targeted changes by rank and displacement norm. | Attenuating four calibration-defined EEG-readable directions increased current-EEG readout MAE by **0.07635** relative to a rank- and displacement-matched random control. The corresponding 1-s forecast CRPS difference was **+0.00000349**, with a **95% interval from −0.00001698 to +0.00002374**. |

[Study details and supplementary results](docs/analysis-guide.md)

## Getting started

### Environment and commands

From the repository root, install the dependencies in a clean Python environment. Check the files and recalculate the public statistics.

```bash
python -m pip install -r configs/requirements-replay.txt
python -B run.py verify
python -B run.py statistics
```

### Expected output

Recompute seven group differences, 45 forecast contrasts and four refit effects. Holm uses saved probabilities. Participant bootstraps need paired records. The statistics and figure commands print their output directories.

### Redraw the manuscript figures

Figures 1–6 show the original artwork. Independent scripts redraw group summaries. Individual trajectories require authorized inputs.

```bash
python -B run.py figures
```

To run all three steps together, use `python -B run.py reproduce`. See the [command guide](docs/native-commands.md) for the original workflows.

## Figures and analyses

| Figure | Analysis | Source data | Code |
| --- | --- | --- | --- |
| [Figure 1](figures/main/Figure_1.png) | Computational framework | [Panel data](docs/panel-guide.md#figure-1) | [Plot script](src/visualization/overview.py) |
| [Figure 2](figures/main/Figure_2.png) | Readout and forecast errors | [Panel data](docs/panel-guide.md#figure-2) | [Plot script](src/visualization/plot_body.py) |
| [Figure 3](figures/main/Figure_3.png) | Relative readout errors | [Panel data](docs/panel-guide.md#figure-3) | Artwork only |
| [Figure 4](figures/main/Figure_4.png) | Condition-matched refitting | [Panel data](docs/panel-guide.md#figure-4) | [Plot script](src/visualization/refits.py) |
| [Figure 5](figures/main/Figure_5.png) | Sensitivity and calibration | [Panel data](docs/panel-guide.md#figure-5) | [Plot script](src/visualization/refits.py) |
| [Figure 6](figures/main/Figure_6.png) | State attenuation | [Panel data](docs/panel-guide.md#figure-6) | [Plot script](src/visualization/plot_contrasts.py) |

[Code origins and paired analysis](docs/recovery.md) · Run python -B scripts/check_recovery.py to check the mean interaction in Figure 4.

## Reproduction scope

| Reproduction task | Included materials | Additional requirements |
| --- | --- | --- |
| L1 · Redraw figures | [Panel tables](data/panels) · [Plotting code](src/visualization) | Individual distributions unavailable |
| L2 · Check statistics | [Group differences and Holm correction](docs/analysis-guide.md) | Paired records for bootstrap |
| L3 · Rerun experiments | [Methods and input requirements](docs/reproduction.md) | Approved windows, roles and checkpoints |

[Detailed methods, results and limitations](docs/analysis-guide.md)

[Statistical replay and input requirements](docs/replay.md)

## Repository structure

| Path | Contents |
| --- | --- |
| [run.py](run.py) | Check, compute, draw or restore the original layout |
| [configs](configs) | Settings, environment and path map |
| [src](src) | Methods, statistics and plotting code |
| [scripts](scripts) | Workflow tools and original entry points |
| [data](data) | Released inputs and reference values |
| [figures](figures) | Available figures or independent previews |
| [examples](examples) | Software examples |
| [tests](tests) | Layout checks and original test suite |
| [docs](docs) | Panel guide, methods and access conditions |

[Path map](configs/paths.csv) · [Running original commands](docs/layout.md)

## Data availability

Source recordings are available from [DOSE-I v1](https://doi.org/10.5281/zenodo.18483292), under the provider's data-use terms. This repository distributes research code and aggregate source tables. Participant-level recordings, trained models and the complete study input manifests are not included in this version. See [data availability](docs/data-availability.md) for details.

[Earlier release · v0.1.0](https://github.com/M0M0KO/virtual-disembodiment/releases/tag/v0.1.0) · [Latest release · v0.1.1](https://github.com/M0M0KO/virtual-disembodiment/releases/tag/v0.1.1) · [Data sources and terms](data/LICENSE.md) · [All downloads](DOWNLOADS.md)

## Citation

For the software, cite Jiatao Yan, [v0.1.1](https://github.com/M0M0KO/virtual-disembodiment/releases/tag/v0.1.1), using [CITATION.cff](CITATION.cff). If you use a different [tag or commit](docs/replay.md#version-history), cite that revision.

First release · 2026-11-26 UTC

## License

The authors’ code is available under the [MIT License](LICENSE). See the [terms for data and figures](data/LICENSE.md). Third-party materials retain their original terms.

## Contact

For questions about reproduction, please open an [issue](https://github.com/M0M0KO/virtual-disembodiment/issues) with the software version, command, relevant figure or analysis and observed output. Please omit personal data and restricted materials.
