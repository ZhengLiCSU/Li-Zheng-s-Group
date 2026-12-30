# Unbiased two-scale estimation of rare first-passage probabilities in nonlinear dynamical systems

Zheng Li and Hu-Bing Liu

The [source browser](source/) mirrors the Python programs in the release. The numbered data files contain the executable source trees and inputs for local use.

## Numerical records

[Results for the primary and replication groups](source/main/results/Model_totals.csv) and [individual settings](source/main/results/All_comparisons.csv) give reference-based relative root-mean-square errors in percent. The integrated rows average over the conditional randomization used for assessment. The observed rows use one implementation per group.

For Section 4.5, [allocation precision](source/crossed/tables/precision.csv) measures variability relative to scales estimated from separate development groups. [Probability estimates](source/crossed/tables/probabilities.csv) are compared with independent direct nonlinear simulations. [Crossing times and controlling limit](source/crossed/tables/engineering.csv) show the effects of the reporting horizon in the rank-three field. The four experiments use separate fitted parameters, with no reference data used in design.

## Reproduce the three examples

This compact release includes grouped observations, numerical reference estimates, analysis scripts and diagnostic records for the analytical benchmark, hardening Duffing oscillator and wind-excited frame. It also includes independent assessments of the allocation rule on two buildings under two spatial wind laws. The default analysis starts with the archived groups. The optional solvers use no proprietary structural analysis software.

Use 64-bit Python 3.13 with NumPy and SciPy. Starting from a new working directory, run

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/ZhengLiCSU/Li-Zheng-s-Group.git first-passage
cd first-passage
git sparse-checkout set two-scale-first-passage
cd two-scale-first-passage
python -m pip install numpy scipy
python reproduce.py --keep results
```

The last command joins the numbered files in order, checks the SHA-256 digest of each required archive, unpacks the code and data into a new directory named `results`, and runs the analysis. Use a different output path on subsequent calls or omit `--keep` to work in a temporary directory. To inspect the files before running, use `python reproduce.py --keep sources --extract-only`. The directory `data` is required. Each part is a binary segment of a ZIP file, not an independent archive.

## What is reproduced

- `main/Two_scale`: matched comparisons from group-level observations. From this directory run `python reproduce_tables.py --intervals` for simultaneous intervals.
- `main/New_checks`: conditional variance calculations, time-grid checks and Duffing diagnostics.
- `main/Frame_checks`: time integration, reporting interval, changes in median wind speed, allocation sensitivity and recorded online costs.
- `main/Table7_MFMC` reconstructs the stratified comparison from sufficient statistics.
- `crossed` reproduces Table 8, all speed and budget comparisons, the direct nonlinear references and the time and failure-mode checks. See [instructions](source/crossed/README.md) and [mathematical definitions](source/crossed/METHODS.md).

An independent group is the resampling unit. Targets, methods and repeated allocations within a group share inputs.

## Recompute from the physical models

For fresh online calculations, optionally extract the three solvers and their fitted parameters into the same workspace. The commands below start from the repository subdirectory containing this README and use a new output folder.

```sh
python reproduce.py --models --keep workspace --extract-only
cd workspace/main/Two_scale
python -m pip install -r requirements.txt
python solve.py analytical --group 0 --n 2048 --hf 32
python solve.py duffing --group 0 --n 2048 --hf 32
python prepare_proposal.py
python prepare_frame.py
python solve.py frame --group 0 --n 2048 --hf 32
```

Use a 64-bit Python 3.13 environment and the CPU version of PyTorch. To limit timing and linear algebra variability use a single thread for BLAS, OpenMP and Numba. Both preparation scripts are needed only once for the frame. They reconstruct the large proposal tables and response operators from compact inputs. The lower-dimensional linear projection is used only for proposal construction. The online HF calculation uses the nonlinear frame.

Each call solves both methods on the same group and compares its estimates with the archived group after evaluation. The reported difference is an absolute probability difference. Use `--grid` in place of `--n 2048 --hf 32` to evaluate all six allocations for one group. For the independent replication of the frame, add `--repeat`. The scripts reuse the fitted models. The compact release omits the full training and raw time-history archives, which can be requested from the corresponding author. The fitted models, probability weights, group records and instructions are specific to this study. No field measurements are included.

## Independent numerical checks

In `workspace/main/Two_scale`, run `python check_reference.py` for two conditional quadrature calculations, `python check_integrals.py` for the Duffing direction and profile integrals, and `python check_weights.py` for the sampling weights. Running `python reproduce_tables.py --intervals` repeats the paired bootstrap used for the primary intervals.

To rebuild the four crossed comparisons, work in `workspace/crossed/source`. The [instructions](source/crossed/README.md) describe both evaluation from fitted models and optional retraining. Separate scripts validate the applied loads, equilibrium and selection probabilities. Table 8 compares variability across paired groups. It does not use the direct IS probabilities as known targets.
