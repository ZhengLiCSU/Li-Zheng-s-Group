# Topology-guided importance sampling for rare first-passage events in nonlinear dynamical systems

Zheng Li, Wei-Dong Wang, Lei Xu, Hu-Bing Liu and Zhi-Wu Yu

A single excitation can cause several threshold crossings. The sampling density counts connected groups of auxiliary exceedances, so the choice of edges changes how often the same excitation is sampled. The forest search weighs the decrease in the normalizing constant against the increase in importance weights for failures in overlapping regions.

This directory contains the core algorithms and a working example for the hardening Duffing oscillator. Each calculation estimates the probability of crossing each response limit at least once over ten seconds.

## Run the example

Use a Python environment with NumPy and SciPy. The example was checked on Python 3.13 with NumPy 2.5.2 and SciPy 1.18.1. No compiler or external data files are needed.

To check out this directory with Git, run

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/ZhengLiCSU/Li-Zheng-s-Group.git
cd Li-Zheng-s-Group
git sparse-checkout set topology-guided-is
cd topology-guided-is
```

From the directory containing `run_duffing.py`, run

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python run_duffing.py --seed 7315
```

The default calculation uses the fitted forest mixture and peak predictors from the Duffing study. Approximate output for the example seed is shown below. Floating-point libraries and random number generators can affect the last digits.

| Normalized limit | First-passage probability |
| ---: | ---: |
| 3.2236701 | 1.0309721e-3 |
| 4.2736085 | 9.0919181e-5 |
| 5.0669706 | 9.2451149e-6 |

These are estimates from one realization of the sampling procedure. The relative root mean square errors in the paper require independent repetitions and separate reference calculations. Those ensembles are outside the scope of this example.

To inspect individual probability corrections, append `--output sample.npz` with an unused filename. The rows of `terms` contain the initial estimate followed by three corrections. Their column sums give the reported probabilities. At transition `j`, `keep{j}` indexes the preceding sample and `chance{j}` contains the conditional probabilities for its selected rows. The arrays `selected` and `terminal_inputs` identify the inputs evaluated at the finest resolution. The corresponding corrected weights are in `terminal_weights`.

## Select new edges

```sh
python run_duffing.py --seed 7315 --refit 8192
```

This option draws a fresh pilot sample from the supplied proposal. A reduced model with 640 integration steps classifies each input. Starting with links between successive phases, the search refits the mixture weights and adds forests according to the second moment criterion. Sampling for probability estimation uses a separate random stream.

The phase directions, level bands, Gaussian transformations and network parameters remain fixed. This option demonstrates the optimization on a new pilot sample. The initial calibration of these directions and the training ensemble used in the paper are not required. The printed gap bounds further improvement in the pilot objective for this fixed basis. It does not measure the error in a first-passage probability.

## Implementation

| File | Method |
| --- | --- |
| [forest.py](forest.py) | Component counts, Gaussian overlap integrals and maximum-weight forest search, Eqs. (4), (5), (28), (31) and (32) |
| [sampling.py](sampling.py) | Conditional sampling through entry vertices and evaluation of the full mixture density, Algorithm 1 |
| [refinement.py](refinement.py) | Random partitions, fixed sample counts and inverse-probability correction of successive indicator differences, Algorithm 2 |
| [fit.py](fit.py) | Pilot second moments, forest scores, mixture fitting and the optimality bound, Algorithm 3 |
| [duffing.py](duffing.py) | Fourth-order Runge–Kutta integration and residual prediction of the normalized response peak |
| [run_duffing.py](run_duffing.py) | Sampling, time integration and probability estimation |

The proposal file `data/proposal.npz` stores numeric arrays for the phase directions, level bands, Gaussian parameters, protective masses, forest edges, normalizers and mixture weights. Reversing all harmonic signs supplies the second half of each phase grid. The file `data/network.json` contains the feature normalization, hidden weights, biases and output weights at the three reduced resolutions. The function `fit_network` accepts paired inputs and fine-resolution peaks for fitting a residual predictor.

## Resolution and probability correction

The input has 19 independent standard normal coordinates under the nominal law. The first three govern stiffness, damping and excitation amplitude. Eight sine and eight cosine coefficients specify the forcing. A crossing occurs if either the absolute displacement divided by 0.055 m or the absolute velocity divided by 0.38 m reaches the prescribed normalized limit.

| Integration steps | Observation intervals | Histories |
| ---: | ---: | ---: |
| 320 | 320 | 65536 |
| 640 | 640 | 16384 |
| 1280 | 640 | 4096 |
| 5120 | 640 | 64 |

At each reduced resolution the network predicts the signed discrepancy in the peak response. The next resolution supplies the change in the crossing indicator. Each retained input carries its importance weight divided by the product of its conditional selection probabilities. All four contributions use the initial sample size as the denominator.

To apply the refinement routine to another system, supply a response function returning the adjusted and unadjusted peaks, a decreasing sequence of feasible sample sizes, the limits and one screening bandwidth per transition. The final response must be evaluated at the target resolution. The Gaussian projections and the harmonic sign symmetry used in the sampling module are specific to this example.
