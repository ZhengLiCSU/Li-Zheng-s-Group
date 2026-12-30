# Source index

The files here mirror the numerical code inside the verified archives. To work with the fitted parameters and observations, follow [the installation instructions](../README.md) and run the programs from the extracted workspace. The source mirror alone does not contain the numerical inputs.

| Question | Entry point |
|---|---|
| How are the two methods evaluated on identical inputs? | [Paired physical solves](main/Two_scale/solve.py) |
| How are the article tables and simultaneous intervals calculated? | [Aggregate the original groups](main/Two_scale/reproduce_tables.py) |
| How are the analytical probabilities verified? | [Conditional quadrature](main/Two_scale/check_reference.py) |
| What is integrated in the oscillator example? | [Duffing integrals](main/Two_scale/src/duffing/integrals.py) |
| How is the frame representation constructed? | [Proposal operators](main/Two_scale/prepare_proposal.py) and [response operators](main/Two_scale/prepare_frame.py) |
| What is the effect of the reporting grid or wind-speed distribution? | [Frame checks](main/Frame_checks/verify32.py) |
| How is the stratified comparison reproduced? | [Nested multifidelity sampling](main/Table7_MFMC/rebuild.py) |
| How do structure and spatial wind dependence change the result? | [Crossed tests](crossed/README.md), [theory](crossed/METHODS.md) and [statistical analysis](crossed/reproduce.py) |
| How is the split compared with both single allocations? | [Control functions](crossed/source/features.py), [separate development groups](crossed/source/fit.py) and [conditional correction](crossed/source/evaluate.py) |
| How can the wind and solver be checked? | [Load and equilibrium checks](crossed/source/check_design.py) and [dynamic models](crossed/source/structures.py) |

Numerical suffixes in import names identify dependencies of the original runs. Use the entry points above to select the calculations. Each archive contains the fitted quantities or grouped records used by the corresponding analysis. Additional raw response histories can be requested from the corresponding author.

## Numerical tables

The [primary results](main/results) include unrounded statistics and the display values for Tables 2–7. For Tables 2–4 and 6 apply the powers of ten printed in each table heading. Use [all comparisons](main/results/All_comparisons.csv) for probabilities in ordinary units and errors as percentages. The [crossed results](crossed/tables) include both budget-specific and pooled comparisons, the response errors and the direct-reference check. Percentages in these files include the factor of 100.
