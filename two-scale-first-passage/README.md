# Unbiased two-scale estimation of rare first-passage probabilities in nonlinear dynamical systems

Zheng Li and Hu-Bing Liu

## Reproduce the three examples

This compact release includes grouped observations, numerical reference estimates, analysis scripts and diagnostic records for the analytical benchmark, hardening Duffing oscillator and wind-excited frame. The included calculations use the stored independent groups. No structural finite-element software is needed.

Use 64-bit Python 3.13 with NumPy and SciPy. Starting from a new working directory, run

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/ZhengLiCSU/Li-Zheng-s-Group.git first-passage
cd first-passage
git sparse-checkout set two-scale-first-passage
cd two-scale-first-passage
python -m pip install numpy scipy
python reproduce.py --keep results
```

The last command joins the numbered files in order, checks the SHA-256 digest of each archive, unpacks the code and data into a new directory named `results`, and runs the analysis. Use a different output path on subsequent calls or omit `--keep` to work in a temporary directory. To inspect the files before running, use `python reproduce.py --keep sources --extract-only`. The directory `data` is required. Each part is a binary segment of a ZIP file, not an independent archive.

## What is reproduced

- `main/Two_scale`: matched comparisons from group-level observations. From this directory run `python reproduce_tables.py --intervals` for simultaneous intervals.
- `main/New_checks`: conditional variance calculations, time-grid checks and Duffing diagnostics.
- `main/Frame_checks`: time integration, reporting interval, changes in median wind speed, allocation sensitivity and recorded online costs.
- `main/Table7_MFMC`: stratified comparison from sufficient statistics.

An independent group is the resampling unit. Targets, methods and repeated allocations within a group share inputs. The main archive reproduces the published statistical analysis. Original response-history archives, pretrained operators and full upstream solver inputs are available on reasonable request from the corresponding author. See the individual README files for run conditions and data provenance.
