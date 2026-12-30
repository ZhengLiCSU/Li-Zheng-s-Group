# Structural and spatial-wind checks

Zheng Li and Hu-Bing Liu

## Question and scope

Would the same allocation of 384 additional controls still improve precision if the structural dynamics, the spatial wind dependence or both changed? We refit the sampling density, response predictor and control coefficients in each cell. The four comparisons concern the allocation rule. The fitted predictor of the 45-story frame is never applied unchanged to the shear building.

The primary frame experiment in the article uses a different proposal and 16384 screened inputs. Its 512 evaluation groups, 768 replication groups and 128 groups reweighted to new wind speeds are not included here. The crossed experiment has a new 45-story, one-process arm to keep the protocol common across the four cells. All samples are simulated.

## Mechanical systems

The 45-story frame uses the original physical-coordinate nonlinear transient solver with 540 active in-plane coordinates. Floor displacements on the observation line are the outputs. In the second model each of 30 stories has one translational degree of freedom. With floor displacements $u_i$, fixed base $u_0=0$ and story displacement $d_i=u_i-u_{i-1}$, the story restoring force is

$$f_i=k_i d_i[1+0.02(d_i/0.0072)^2].$$

Nominal masses are 1200000 kg each. Stiffness falls linearly from the base value to 60% of that value, with the nominal fundamental period set to 4.20 s. The random mass and stiffness multipliers are $\exp(0.08z_4)$ and $\exp(0.10z_4)$. Rayleigh damping gives the same sampled damping ratio at the first two linear frequencies of this shear system. Both systems are integrated at 0.05 s with Newmark parameters 0.505 and 0.25250625. The first-passage event is the union of absolute roof displacement reaching 0.10 m and any absolute story displacement divided by 3.6 m reaching 0.002 on the 401 reporting nodes through 20 s. The two limits and the observation grid do not change.

## Wind processes

Use the six standard normal coordinates in the order speed, intensity, lift coefficient, structural factor, damping and phase. At speed median $v$, the first coordinate has mean $\log(v/35)/0.12$. The remaining coordinates have mean zero. All coordinates have unit variance and are independent under each target law. The nominal medians are 50, 45 and 40 m/s. The common reference height remains 162 m. The shorter building receives the forces on the first 30 tributary strips of this field.

Write $Q_j(t)$ for independent copies of the harmonic process in Appendix B, each with 16 frequencies and 32 independent normal coefficients. At strip midpoint $h_i$, the rank-three model replaces the common process $Q_1$ by

$$Q(h_i,t)=\sqrt{0.6}Q_1(t)+\sqrt{0.4}\{\cos(\pi h_i/162)Q_2(t)+\sin(\pi h_i/162)Q_3(t)\}.$$

The variance and temporal autocovariance of each process are unchanged. At any given time the correlation of the random components at strips $i,j$ conditional on the six coordinates is $0.6+0.4\cos[\pi(h_i-h_j)/162]$. The conditional spatial covariance has rank three in place of one. The 38- and 102-dimensional problems share the same deterministic wind terms. These changes isolate spatial coherence within the specified synthetic family. They do not represent new field observations.

## Importance density

Denote the six coordinates by $e$, the harmonic vector by $h$, and their product standard normal density by $\phi$. Two passes of 16384 affine evaluations fit an eleven-component Gaussian mixture for $e$. A broad Gaussian of weight 0.032 completes the final density $g$. Fitting uses estimated affine entry rates and all three target density ratios. The exploratory centers used to initialize this separate fit appear in design.py. The controlled estimates and direct reference share this density but use independent random streams.

For a given $e$, a gravity-tangent response on the physical reporting grid is affine in $h$. The normalized responses used to define the proposal are the roof and stories 5, 6, 29 and 30 in the frame, or the roof and story 6 in the shear building. The nonlinear event still examines every floor. For level $l$ let $C_l$ count entries into either signed excursion set, including re-entries, and let $\Lambda_l$ be the sum of the corresponding conditional Gaussian probabilities. The two neighboring projections determine each entry probability. Conditional sampling chooses a retained entry proportionally to its probability, draws the required truncated Gaussian components and restores the orthogonal normal residual. The same probability screen is used in the numerator and denominator. The first node uses a normal tail. Later nodes retain pairs with current standardized threshold below 7.1, previous threshold above −7.1 and absolute correlation less than $1-10^{-12}$. Terms below $10^{-12}$ are omitted. Put $R_l=C_l/\Lambda_l$ when $\Lambda_l>10^{-8}$ and one otherwise. With $\bar p$ the equally weighted mixture of target densities, the proposal is

$$q(e,h)=0.065\bar p(e,h)+0.935g(e)\phi(h)\{0.91R_1(e,h)+0.09R_{0.975}(e,h)\}.$$

For every target $p_m$, the weight $w_m=p_m/q$ uses the entire mixture. Each weight is bounded above by $3/0.065$. Screening accuracy affects efficiency. The positive target mixture covers events away from the monitored affine components.

## Centered controls

Every arm uses 264 common density terms and three common directional terms. The first terms change the conditional mean and scale of the first coordinate within each of twelve mixture components. Their two shifts are −0.32 and 0.32 and the scale is 0.93. The remaining five coordinates supply one constant, five whitened coordinates and five centered squares. The three directional terms use the normal interval integrals of Appendix B along two directions chosen using the affine means and coefficients before observing the harmonic draw. Here these projections are computed for all screens. No candidate variance penalty is needed for them.

Let $O=g(e)\phi(h)R_1/q$. An environmental function $f$ gives $O f(e)-\mathbb{E}_g f$. Its expectation under $q$ vanishes since the conditional integral of $R_1$ is one. The mean of each cosine or Gaussian hidden function is evaluated analytically over the mixture. On an eligible row with positive count and mean above the cutoff, generate sixteen independent harmonic draws at the same environment using density $\phi(h)R_1$. For counts $C_j^*$ define

$$D=1-C_1\left(\frac{1}{16}\sum_{j=1}^{16}\frac{1}{C_j^*}\right).$$

Set $D=0$ elsewhere. Conditional on the environment and under the target, the expected product of $C_1$ with the auxiliary mean on eligible rows equals the probability that $C_1>0$. Consequently $w_m D f(e)$ has zero expectation under $q$. The first three harmonic terms use the three scaled target weights. Further terms multiply $D$ by the root-mean-square of these weights and ordered functions of $e$ as in Appendix A.

The four arms use only common terms, 384 additional environmental terms, 384 additional harmonic terms or 192 of each. For each cell, sixteen development groups set the three probability scales from weighted predictions. Two networks with 192 hidden units fit the remaining weighted prediction errors after projection on the common terms and the first three harmonic terms. They provide the ordered cosine and Gaussian basis. For each allocation, four separate groups rank six ridge penalties by prediction variance. The lower validation score selects one of the two single-scale extensions. The coefficients are refitted on all twenty groups with their selected penalty. The independent reference does not enter any of these steps.


## From signed histories to selection

The frame LF prediction uses the 0.10 s impulse-response grid and the 0.05 s reporting grid. The shear-building LF model sets the cubic term to zero. For each combination, the first 112 of 512 new paired responses train the signed discrepancy predictor. Its inputs are selected LF story drifts normalized by the limit and their first and second backward differences, with four physical coordinates. Use stories 2, 6, …, 42 in the frame and 1, 4, …, 28 in the shear building. A linear ridge fit and a 32-unit hyperbolic-tangent network reconstruct normalized story-displacement discrepancies. Cumulative sums recover floor displacements. Timing and peak normalization use all reporting nodes. In the shear building one extra linear response is calculated with the cubic restoring force from the reconstructed history subtracted from the wind load. This extra response is used in peak calibration for both methods.

The remaining 400 histories assess reconstruction relative to the HF displacement array using the ratio of Frobenius norms. The same histories supply the pool for two ridge regressions of log peak discrepancy. Calibration includes only points in the operator grid with absolute log affine peak below 0.32. Peak-error scales use residuals with a leverage correction. Coordinates outside the operator grid have higher selection priority. The numerical rules appear in candidate.py. These 400 records are separate from the 192 assessment groups. They do not measure out-of-sample performance of the calibrated peak regressions.

For each of $M=4096$ draws, let $S_i$ be the initial crossing prediction and $X_i$ the vector of centered controls. The initial score multiplies the root-mean-square of the three scaled weights by a function of the absolute standardized log margin $a$. The function is $\max(10^{-8},\sqrt{\Phi(a)\Phi(-a)}+0.04/(1+(0.18a)^2))$. Outside the interpolation grid its value is at least 0.02. Candidate selection retains 2048 inputs with probabilities $\rho_i$. Updated scores use the same rule after candidate evaluation and divide the likelihood weights by $\rho_i$. Six candidates with first priority for extrapolation and then the highest scores become certainty pilots.

For each candidate, a Gaussian kernel compares its environment and clipped log margin with those of the pilots. A different controlling component adds three to the squared distance. The standardized pilot discrepancies are limited to ±3 before kernel averaging with denominator $2+\sum K$. The change is applied to the predicted log peak. This operation does not apply to the HF response or to the weighted residual. The resulting crossing predictor $C_i$ equals the observed indicator on the pilots. A final score update uses the revised margin. Sets of 32 and 64 HF histories include those same six pilots and use separate random starts for the other 26 or 58 selections.

At each random stage the prescribed inclusion probabilities are proportional to the scores, with upper bound one and lower bound 2% of the uniform inclusion probability. The total mass equals the requested cardinality. Certainty points are separated, the other rows are randomly permuted, and a uniform start on $(0,1)$ defines systematic sampling. Uncertainty is assessed across independent groups because selections within each systematic sample are dependent.

## Unbiased correction and the matched comparison

For one speed let $\mathcal J$ denote the candidate set and $\mathcal H$ the selected HF set, including pilots. Write $Y_i$ for the actual event and $\pi_i$ for the final conditional HF inclusion probability, equal to one for pilots. The calculation is

$$\widehat P=\frac1M\left[\sum_i(w_i S_i-X_i^\top\beta)+\sum_{i\in\mathcal J}\frac{w_i(C_i-S_i)}{\rho_i}+\sum_{i\in\mathcal H}\frac{w_i(Y_i-C_i)}{\rho_i\pi_i}\right].$$

Conditional on candidates and pilots, each nonpilot indicator of selection has expectation $\pi_i$. The two correction sums therefore reduce in conditional expectation to $\sum_{i\in\mathcal J} w_i(Y_i-S_i)/\rho_i$. Averaging over candidate selection leaves the full weighted sample minus the centered controls. The proposal has full support and all prediction, control and selection parameters are fitted before independent assessment. Averaging the sample consequently gives the target probability on the stated grid. Independent Bernoulli inclusion is not required.

All arms use identical draws, predictions, candidate rows, pilots and final HF records. The fitted control functions and their coefficients vary with the allocation. If $V$ is the single-scale estimate and $A$ the added sample adjustment, the two-scale estimate is $V-A$. Thus the variance decrease is $2\,\mathrm{Cov}(V,A)-\mathrm{Var}(A)$. The analysis verifies this identity at each speed and budget on the development-scaled percentage scale. An extra control that changes little or adds excessive noise need not improve precision.

## Inference and independent checks

Sample variances use 191 degrees of freedom. Divide each by the corresponding squared development scale, take the unweighted mean over three wind speeds and both budgets, then take the square root and express it as a percentage. The primary reduction is one minus the ratio of this quantity for the split and the development-selected single allocation. The two budget calculations reuse some HF histories, with the union recorded separately from the cost of one deployment.

The primary intervals use 50000 paired bootstrap replicates per cell, resampling whole groups. Quantiles 0.00625 and 0.99375 give Bonferroni 95% family coverage across the four comparisons. Separate families cover eight budget comparisons or 24 speed and budget comparisons. Comparisons against both named extensions use twice as many contrasts within each respective family. Intervals quantify sampling uncertainty conditional on the fitted designs.

The numerical reference is direct nonlinear IS, with no additional controls, in 64 separate groups of 1024 histories per combination. The assessment and reference streams have distinct seeds. Agreement of point estimates with the reference is assessed by resampling the 192 and 64 groups independently and taking the percentage difference of their means. Discrepancies using the direct IS value contain its own sampling error. They do not enter the primary variance statistic.

## First entry by time and response type

For the 45-story frame with spatial rank three, consider union probabilities at 10, 15 and 20 s and contributions at 20 s from the roof limit and the drift-ratio limit. If both first crossings occur at the same node, assign the record to the roof once. The affine response supplies time and controlling-component indicators. When it has no crossing, use the largest absolute normalized response. Multiply $S_i$ and $C_i$ by the appropriate indicator. Multiply the fitted terminal controls by the corresponding fraction of the weighted predictions on the 512 calibration inputs. In the HF term use the observed times and component, including the pilot observations. The drift-first contribution is the corrected terminal probability minus the corrected roof-first contribution. Their sum is verified for every group. No truncation, smoothing or monotonicity correction is applied. The family for percentage differences from independent direct IS contains 30 contrasts. Counts of negative estimates and decreases refer to the original group outputs.

## Computational accounting

The evaluation budgets count nonlinear response histories, including six pilots. They exclude offline development, numerical reference calculations and independent software checks. The same proposal, neural prediction, calibration and selected histories are used for all allocations in each group, so comparisons isolate the change in controls. Computing all four sets of features in the same program is not a wall-time comparison of separate implementations.

| Stage | Number for each structure and wind law |
|---|---:|
| Environmental mixture fit | 2 passes of 16384 affine evaluations |
| Paired HF and LF training and calibration | 112 + 400 histories |
| Control fitting and model choice | 16 + 4 groups of 4096 screens |
| Assessment | 192 groups of 4096 screens, 2048 candidates per group |
| Nonlinear responses for one deployment | 32 or 64, including 6 pilots |
| Independent direct nonlinear reference | 64 groups of 1024 HF histories |

Each qualifying screen also uses sixteen conditional affine draws. The mean number per group is listed in diagnostics.csv. Each shear-building candidate has the additional linear solve described above. The gravity-tangent interpolation grid is shared by the two wind laws of a structure. Its 275 parameter combinations require two impulse responses for the shear building and five for the frame at each combination. The archived solver times include shared-machine load and process initialization where applicable. They are not extrapolated to training or to another machine.

Before specifying the assessment, separate preliminary inputs were used to check force histories, choose monitored components and develop the environmental proposal. This included 136 nonlinear and linear comparisons per setting and an exploratory affine proposal. These evaluations are not counted in the 192 groups, in the independent direct references or as an online requirement. The independent numerical replay of archived records checks reproducibility and does not increase the number of independent statistical observations.

