# Unbiased two-scale estimation of rare first-passage probabilities in nonlinear dynamical systems

Zheng Li and Hu-Bing Liu

The examples are an analytical response model, a hardening Duffing oscillator and a wind-excited 45-story frame. Each example compares two allocations of the same online high-fidelity (HF) budget. Independent groups are the units of statistical analysis. The two methods share the inputs prescribed by the design of each comparison.

## Results and calculations

| Question | Calculation | Numerical results |
| --- | --- | --- |
| How do the methods compare at each threshold and wind speed? | [Group statistics](main/models/reproduce_tables.py) | [All configurations](results/main/All_comparisons.csv) |
| How much does each stage contribute to the error? | [Conditional moments](main/diagnostics/decision.py) | [Stage contributions](results/main/Stage_contributions.csv) |
| How sensitive is the result to the reference and the allocation? | [Frame checks](main/frame_validation/verify.py) and [multifidelity comparison](main/mfmc/rebuild.py) | [Primary and independent groups](results/main/Model_totals.csv) and [Table 7](results/main/Table7.csv) |
| What changes when the neural correction is applied? | [Response errors](additional/response_error.py) and [paired probability estimates](additional/paired_probability.py) | [Time histories](results/duffing/histories.csv) and [probability errors](results/duffing/summary.csv) |
| What is the contribution of the Duffing coarse integral? | [Paired comparison](additional/duffing_integral.py) | [Conditional error and interval](results/duffing/integral.json) |
| Does one group dominate the frame result? | [Leave-one-group-out analysis](additional/frame_sensitivity.py) | [Sensitivity and failure modes](results/frame.json) |
| How does allocation depend on the structure and wind field? | [Crossed study](crossed/README.md) | [Precision](results/crossed/precision.csv), [probabilities](results/crossed/probabilities.csv) and [event timing](results/crossed/engineering.csv) |

The primary comparison uses relative root-mean-square error (RRMSE). The integrated rows average over conditional sampling randomization. The observed rows use one realization per group. Analytical probabilities come from quadrature. The Duffing and frame references are finite estimates. The crossed study measures variability relative to independently fitted scales and reports deviations from direct HF importance sampling separately.

## Reproduce the tables

Use 64-bit Python 3.13. From a shell, download the study directory and run the analysis.

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/ZhengLiCSU/Li-Zheng-s-Group.git study
cd study
git sparse-checkout set two-scale-first-passage
cd two-scale-first-passage
python -m pip install numpy scipy
python reproduce.py --keep work
python work/main/models/reproduce_tables.py --intervals
```

Choose a new directory for each run. The first command after installation checks the data archives, reconstructs Tables 2–8 from the stored observations and moments, and runs the additional comparisons. The last command uses 50000 paired bootstrap replicates for the primary intervals. Numerical output goes to `work/main/models/tables`, `work/main/mfmc/results`, `work/crossed/tables` and `work/additional/results`. The integral and frame sensitivity scripts print JSON. The files in [results](results/) are supplied for comparison and are never read by the solvers.

The [data index](data/files.csv) lists each array file and its SHA-256 digest. Numbered files are parts of a single archive per dataset. Keep them together. All executable Python source is in the directory tree.

## Evaluate the physical models

The online calculations start from fitted parameters. Use the CPU build of PyTorch. The [package versions](main/models/requirements.txt) record the numerical environment used for these examples. Keep Python assertions enabled.

```sh
python reproduce.py --models --keep workspace --extract-only
cd workspace/main/models
python -m pip install -r requirements.txt
python solve.py analytical --group 0 --grid
python solve.py duffing --group 0 --grid
python prepare_proposal.py
python prepare_frame.py
python solve.py frame --group 0 --grid
python solve.py frame --repeat --group 0 --n 2048 --hf 32
```

The frame preparation scripts construct the proposal and the response operators once per workspace. The HF solver integrates the nonlinear equations of motion. The `--grid` option runs 2048, 4096 and 8192 candidates with 32 and 64 HF evaluations, including pilots. Screening, approximate integrations, fitting and development have separate costs. Each command saves the paired estimates and numerical diagnostics, then reports the largest absolute difference from the archived probabilities. Floating-point and compiler differences can affect the input checks. Use a fresh workspace when changing environments.

The analytical model conditions on the peak envelope and the position of the peak relative to the recording grid. The Duffing calculation separates excitation direction and amplitude. The frame calculation uses environmental variables and conditional harmonics. The scripts `check_reference.py`, `check_integrals.py` and `check_weights.py` in the same directory check quadrature, conditional integration and sampling weights.

The [crossed calculations](crossed/README.md) use a separate fit for each structure and wind law. The [plotting instructions](figures/README.md) cover Figs. 4–20.

## Scope of the records

The release includes fitted models, grouped observations, reference samples or moments, recorded cost inputs and plotting arrays. The complete training archives and individual response histories are available from the corresponding author upon reasonable request. All data are numerical simulations.
