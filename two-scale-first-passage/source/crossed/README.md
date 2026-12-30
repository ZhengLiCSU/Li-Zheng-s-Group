# Crossed tests of structure and spatial wind correlation

This package contains the four comparisons in Section 4.5 and Table 8. The same allocation decision is made separately for each combination of a 30-story shear building or a 45-story frame with a rank-one or rank-three wind field. The controlled comparison holds the likelihood weights, predictions, pilot observations and selected nonlinear histories identical across arms. Each fitted system has its own sampling law and coefficients.

## Reproduce the statistics

From this directory run `python reproduce.py` with NumPy installed. The program checks the stored weights, selected HF identifiers, sampling probabilities, model digests, pilot counts and likelihood-weighted corrections. It resamples 192 complete groups per combination with 50000 bootstrap replicates. It also processes 64 independent direct IS groups of 1024 full nonlinear histories per combination. Timings in the archive describe the original calculations on a shared machine.

Outputs in `tables/` are plain CSV files and one JSON file.

- `precision.csv` reports the pooled comparison, the two budgets separately, and interval bounds. The four pooled comparisons form the primary simultaneous interval family. The intervals for comparisons against both individual alternatives and for each budget belong to separate families.
- `probabilities.csv` reports 24 combinations of structure, wind dependence, HF count and median wind speed. It includes means, variability, uncertainty in the finite direct-IS reference and discrepancies against that reference. The reference is not used to select controls, tune sampling weights or normalize the primary statistic.
- `robustness.csv` gives the paired covariance calculation behind the variance difference, the range after omitting one complete group at a time, and diagnostics for the largest contribution and the 99th percentile of absolute deviations from the group mean.
- `engineering.csv` and `engineering.json` cover the 45-story frame with rank-three wind. They report first entries by 10, 15 and 20 s, which response crossed first, and unaltered negative or decreasing estimates. A tie is assigned to roof displacement once.
- `histories.csv` gives errors on 400 histories outside network training, also used for peak calibration. `diagnostics.csv` gives evaluation counts, minimum inclusion probabilities, development scores and stage timings. The two budgets share pilots and any coincident selections. No total cost is inferred by multiplying the online HF count by a solver time.

## Run a new physical calculation

From the public repository directory containing the numbered archives, create a fresh `workspace`. Only the two frame kernels require the main solver assets. The numerical environment used for the release is listed in `main/Two_scale/requirements.txt`. The statistics use NumPy alone. The physical calculation also needs NumPy, SciPy, Numba and llvmlite, and refitting needs PyTorch.

```sh
python reproduce.py --keep workspace --models --extract-only
cd workspace/crossed/source
python -m pip install -r ../../main/Two_scale/requirements.txt
python check_design.py
python setup_crossed.py
python compare_group.py 30-1 --group 0
python compare_group.py 30-3 --group 0
python compare_group.py 45-1 --group 0
python compare_group.py 45-3 --group 0
python compare_reference.py 45-3 --group 0
```

`setup_crossed.py` regenerates the affine operators and copies the archived fits. Use `--stories 30` or `--stories 45` for one building. The checks include an equilibrium residual, the spatial covariance computed from the loads, numerical quadrature of Gaussian entry rates and exact integration over the random start in a small systematic design. The comparison programs run the physical calculation before reading archived evaluation results. A previously completed group is reused in the same workspace. To run afresh, start with a new output directory. Eigenvectors, floating-point sums and conditional Gaussian draws can vary slightly across numerical libraries.

Each `compare_group.py` call evaluates both budgets and all four allocations. The valid assessment group numbers are 0 to 191. The corresponding range for `compare_reference.py` is 0 to 63. A direct reference group can require appreciably more time than a corrected group. A full rebuild needs substantially more disk and CPU time than the statistical calculations.

## Optional independent fitting and all groups

Use a separate, newly extracted workspace. Do not initialize it with the fitted files. Start in `workspace/crossed/source` with the same dependencies as above. The commands below use one setting. Repeat for `30-3`, `45-1` and `45-3` to cover all four.

```sh
python setup_crossed.py --refit
python design.py 30-1
python predict.py 30-1
python candidate.py 30-1
python blocks.py dev 30-1
python fit.py 30-1
python evaluate.py test 30-1
python blocks.py ref 30-1
```

After rebuilding all four settings, call `python collect.py ../rebuilt_records`. To analyze this separate folder from `workspace/crossed`, run

```sh
python -c "from reproduce import summarize, Path; summarize(Path('rebuilt_records'),Path('rebuilt_tables'))"
```

The mathematical definitions and inference procedure are in [METHODS.md](METHODS.md). [PLAN.md](PLAN.md) and [ENGINEERING.md](ENGINEERING.md) record the analysis design and secondary endpoints set before assessment. They are internal study records without a public preregistration timestamp.

## Record layout

Each subdirectory of `records/` is labeled by story count and wind rank. The arrays use the order 50, 45 and 40 m/s for wind speeds and 32 then 64 for online HF budgets.

| File | Contents |
|---|---|
| `design.json` | Stream keys, sizes and SHA-256 digest of the fitted numerical arrays |
| `environment.npz` | Environmental mixture, design metadata and preliminary scales |
| `calibration_inputs.npz` | Actual 512 calibration inputs and affine peaks, times and weights, plus time flags for the 45-story rank-three test |
| `signed.npz`, `calibration.npz` | Fitted signed discrepancy network and calibrated log-peak models |
| `cos.npz`, `gauss.npz`, `fit.npz` | Environmental basis, penalties, selected comparator, final scales and coefficients |
| `netcheck.npz` | Response reconstruction and peak summaries for the calibration set |
| `groups.npz` | Group estimates, contributions, inclusion probabilities, weights, selected HF response summaries and costs |
| `reference.npz` | Independent full HF direct IS weights, two normalized peaks and timings. First crossing indices are included for the time and mode comparison. |

The `p` array in `groups.npz` has axes group, budget, allocation and speed. The allocation order is common controls only, added environmental functions, added harmonic functions and the equal split. For each allocation, `p = initial + mid + corr - adjust` after broadcasting common quantities. Only the final adjustment differs across allocations. In keys ending in `32` and `64`, `id` indexes the original 4096 inputs, `rho` is the candidate inclusion probability, `pi` is the HF probability conditional on the current stage, and `phat` is the updated crossing predictor. The first six entries are the pilots. Observations `obs` contain the roof peak, drift peak and the two first-entry indices in that order. Peaks are normalized by their respective limits. Indices start at zero and 401 indicates no crossing. The last axis of `hf_times` stores the time and the number of newly evaluated histories outside the pilots. In the rank-three frame, `aux` lists the three time estimates, the roof-first contribution and the drift-first contribution.

The recording grid has 401 nodes from 0 to 20 s at 0.05 s intervals. Numerical records are retained at full floating-point precision. A fixed repository revision identifies the material used by the manuscript.

