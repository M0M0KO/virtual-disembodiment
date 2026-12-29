# Native commands

[README](../README.md)

Run `python -B run.py prepare --out ../native` from the repository root, then change to `../native`. References to the root in the original commands below mean the restored directory. Training and external inputs are outside the default workflow.

### Environment and commands

Use Python 3.10 or later. Download the source, enter the repository root, and create and activate a virtual environment before running the examples.

```bash
python -m pip install -e ".[dynamics]"
python -m unittest discover -s tests -v
python -m examples.check_readout
python -m examples.check_subspace
python -m examples.check_forecast
```

### Expected output

| Example | What it checks | Output |
| --- | --- | --- |
| [examples.check_readout](../examples/check_readout.py) | Fixed and condition-matched readers on generated data with disjoint calibration and evaluation participants | MAE for both readers |
| [examples.check_subspace](../examples/check_subspace.py) | Subspace rank, orthogonality and matched per-state displacement norms | Maximum displacement-norm difference |
| [examples.check_forecast](../examples/check_forecast.py) | Aligned windows and participant-weighted Gaussian CRPS at 1, 5 and 15 s | Two example scores and rejection of a mismatched window |

The three software examples use generated inputs. The [analysis guide](../docs/reproduction.md) maps each figure to its sources and specifies the restricted inputs needed to check the readout reduction, direct contrasts and validation criterion.

### Redraw the manuscript figures

Links show independent group redraws. Missing inputs and analytic entry points are listed separately. Install Matplotlib for the body chart.

```bash
python -m examples.plot_body body.svg
python -m examples.plot_contrasts comparison.svg
```

