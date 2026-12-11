# Rare first-passage probabilities for a hardening Duffing oscillator

Reproduction code for the Duffing oscillator in Section 4.2 of *Adaptive Multifidelity Estimation of Rare First-Passage Probabilities in Nonlinear Dynamical Systems via Sequential High-Fidelity Residual Correction*. The release includes the nonlinear solver, the signed response-history network and its trained parameters, the fitted importance densities, and the adaptive high-fidelity (HF) correction. It reproduces Table 2 and Figures 8–12 starting from the model parameters used in the manuscript.

## Run the example

Use Python 3.13 in a virtual environment. Install the CPU version of PyTorch for your platform and the dependencies listed in `requirements.txt`. Run these commands from the directory containing `reproduce.py`.

```sh
python -m pip install -r requirements.txt
python reproduce.py summary
python reproduce.py simulate --repeat 1 --framework-only --output online
python reproduce.py simulate --jobs 2 --output repeats
python reproduce.py figures --from-simulation --output repeats
```

| Command | Inputs and outputs |
|---|---|
| `summary` | Uses the supplied benchmark estimates to calculate the mean probabilities, RMSEs, RRMSEs, upper error quantiles, and independent reference intervals. |
| `simulate --repeat 1 --framework-only` | Draws 15360 proposal samples, computes the controls, then calls the HF solver on the 64 inputs selected sequentially. Writes the estimates at 6, 12, 20, 32, 48 and 64 HF analyses. |
| `simulate` | Regenerates all 40 independent pools from their seeds. Evaluates the full-pool HF comparator and reuses its physical responses at the indices requested by each 64-analysis comparison. The sequential rule observes a response only after selecting its input. |
| `figures` | Regenerates the 2048 response histories and the selected boundary-crossing example for Figures 8–10. Draws Figures 11–12 from the supplied estimates. With `--from-simulation` the probability figures and Table 2 use the newly computed per-repetition CSV files. |
| `calibrate` | Recomputes the three thresholds using an independent 262144-sample HF calibration. |
| `reference` | Recomputes the independent reference probabilities using 3000000 HF analyses. The reference and calibration use separate seed streams. |

Output goes to `results/` unless `--output` is supplied. Multiple processes require additional memory. Use `--jobs 1` on a laptop. The inference and figure commands load the released weights directly. The offline network-training datasets and optimizer runs are outside this package.

## How the computation works

Nineteen standard normal coordinates determine the stiffness, damping, excitation amplitude and eight pairs of harmonic coefficients. The HF oscillator is integrated over 10 s with 640 reporting intervals. Displacement and velocity are normalized by 0.055 and 0.38, respectively. A crossing occurs when the running maximum of either absolute normalized component reaches the response threshold.

The low-fidelity (LF) integrator retains the peaks at substep endpoints. Its coarser, signed reporting histories are the network inputs. For an input close to a threshold, a two-output Haar-wavelet network predicts the signed corrections to displacement and velocity. Away from these inputs, LF substep peaks supply the control. The target-to-proposal density ratio is evaluated under the full mixture.

Each HF selection combines a uniform probability over the remaining inputs with a score concentrated on the eighth nearest to the current boundary. The HF peak updates the local boundary approximation. The observed event residual enters the probability estimate with its preselection probability. The same excitation and HF history supply all three thresholds.

## Published comparison

Relative RMSE (%) across 40 independent repetitions, measured against the independent HF reference:

| Method | 3.22367 | 4.27361 | 5.06697 |
|---|---:|---:|---:|
| Proposed framework, 64 HF | 5.51 | 7.00 | 7.89 |
| LF + HF correction, 64 HF | 5.85 | 7.17 | 7.11 |
| Direct HF importance sampling, 64 HF | 60.06 | 50.95 | 84.24 |
| Direct HF importance sampling, 15360 HF | 3.44 | 3.38 | 4.08 |

`benchmark/estimates.csv` contains the probability estimates for each method, repetition and checkpoint. `benchmark/uncorrected.csv` records the controls before HF correction. `benchmark/reference_moments.csv` holds the first and second weighted event sums for each independent reference chunk. These sums reproduce the point estimates and standard errors without storing three million individual responses. In the CSV files, `hybrid64`, `lf64`, `direct64` and `full_hf` refer to the four rows of the table in order.

The numerical settings and dependency versions are those used to check this release on CPU. Floating-point reductions and figure fonts can differ between platforms. The plots use Euclid when available locally and a bundled Matplotlib serif font otherwise.

## Source layout

- `dynamics.py`, `network.py` — Duffing integration, signed histories and residual network.
- `experiment.py`, `parameters/` — inference, calibrated controls, fitted sampling densities, threshold calibration and reference calculation.
- `geometry.py`, `correction.py` — estimated local gradients, sample selection and sequential correction.
- `mixture.py`, `flows.py`, `gaussian.py`, `gaussian_full.py`, `directional.py` — sampling and evaluation of the fitted importance densities.
- `reproduce.py`, `statistics_duffing.py`, `response_figures.py`, `plot_response.py`, `plot_probability.py` — commands, summary statistics and figures.

