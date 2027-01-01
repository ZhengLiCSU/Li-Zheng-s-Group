# Crossed structural and spatial-wind assessment

The proposal was fitted using mechanical checks and pilot samples. Test estimates and independent reference probabilities were excluded from the design.

## Four cells

Cross the original 45-story geometrically nonlinear frame and a 30-story shear building with cubic story forces with one and three independent harmonic processes. Preserve the marginal random force law at each retained level. Keep the 162 m wind reference, the three distribution medians (50, 45 and 40 m/s), 0.05 s integration and reporting, the 20 s horizon and the union of a 0.10 m roof displacement and a 0.002 maximum absolute interstory drift ratio. Each structural and spatial combination receives a fresh proposal, signed response predictor and control fit. The target is transfer of the allocation rule under refitting. This experiment does not test using trained frame parameters on an unseen system without adaptation.

## Separation

Each cell uses new seeds. Before grouping, fit a 12-component environmental mixture by two independent passes of 16384 affine evaluations, then compute 512 paired low- and high-fidelity histories (112 to train the signed correction, 400 to assess history errors and calibrate peaks). Fit controls on 16 independent groups and select the ridge penalty and preferred single-scale allocation using four more. Refit on all 20. Use development probabilities only for scaling. Generate independent nonlinear importance-sampling references with 64 groups of 1024 full responses per cell. They are solely for comparison. Record their uncertainty. All completed groups enter the comparison.

## Matched comparisons

For each cell use 192 independent assessment groups, each with 4096 screens, 2048 candidate predictions, and 32 or 64 nonlinear analyses including six pilots. At both budgets compare the equal split of 384 added functions (192 environmental and 192 harmonic) to the lower development score of the two same-size single-scale extensions. Also show both alternatives individually. All arms share the same draws, controls common to the arms, candidate predictions, pilot information, HF selections and event labels. The two budgets share input groups and pilots. Full-proposal likelihood ratios and positive joint selection probabilities are required. No conditional branch is selected using reference error.

## Analysis

Primary precision is the square root of the mean sample variance of each estimate divided by its squared development scale, pooled over three speeds and both budgets per cell. Report 100 times one minus the ratio of this precision measure for split and preselected single-scale arms. Bootstrap at the independent-group level, retaining matched arms, speeds and budgets; use four-comparison Bonferroni 95% intervals (two-sided marginal 98.75%, at least 20000 resamples). Show budget-specific and target-specific estimates separately. Assess agreement of the mean estimates with independent direct nonlinear IS separately, incorporating both uncertainties. Report errors against these finite estimates explicitly as discrepancies, not errors relative to known probabilities. All four cells are reported separately from the primary examples.
