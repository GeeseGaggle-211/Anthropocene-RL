# Civic state and action pretraining

## Protocol

Use only supervised transitions. No training reward, PPO, policy optimization or action
distillation from the automatic economy. Compare graph, flat and combined encoders at one
fixed initialization (73), 160 AdamW steps each, batch eight roots, 0.003 learning rate
and unit gradient clipping. Training roots use seeds 73 and 79. Evaluation uses 83.
The civic panel is separate from the workforce imitation panel.

Train on 64 synthetic villages with initial stratification −0.65, −0.20, +0.20 or +0.65.
Evaluate 32 villages at −0.40, −0.05, +0.05 or +0.40. Cross both with two civic precedent
levels and four field capacities. Vary initial cultivation, goats and civic capital.
Resolve ten years from the same save for each requested action. Governance, feedback
and cooperation are enabled. Population movement and actual daughter formation are
disabled in this one-village fixture. Admission and fission orders steer governance.

Cross each policy with three resource heuristics. Harvest puts everyone on fields.
Pastoral care assigns one worker per two goats, rounding up, and operates with the rest.
The civic investment rule additionally staffs 7% stewards rounded up and reserves a sixth
of residents rounded down for intensification. No policy name or profile index is input.

Train on neutral, six single changes and two aligned packages (communal/open/encourage
and centralized/restricted/discourage). Reserve communal/restricted/discourage and
centralized/open/encourage for transfer. Each evaluation root has 27 familiar and six
withheld actions. Every individual lever value appears during training.

Predict the next physical state from the current public view and request. Separately
retrieve an action from the public view and a specified transition. Hindsight goals in
the inverse test deliberately include the observed outcome. Report exact retrieval and
outcome equivalence separately. For exploration, use six external goal queries, asking
for a stratification change of −0.10, 0 or +0.10 (±0.045), a minimum civic coverage of
0 or 60%, and at least 35 food per opening resident. Report feasibility separately.
Choose a first trial by predicted constraint violations, then allow one more probe from
the same root using only the first trial's forecast residual. Compare against uniform
sampling without replacement and a simple linear predictor. These are test targets,
not proposed player preferences or rewards.

### Additional transfer check

The first holdout had a flaw. All 192 crossed transitions had a familiar native match
on all six measured values. The fission and admission effects offset part of the focus
effect. Keep that check to measure equivalence. Freeze weights and add a separate
evaluation at the same 32 roots. Retain 27 familiar alternatives. Cross four policies
(communal/restricted, centralized/open, communal/encourage and centralized/discourage,
other lever neutral) with the three existing rules and a fourth. The fourth allocates
one herder per four goats, a twelfth of residents to expansion and 4% times public
complexity to stewardship. This gives 16 new alternatives. Use five desired changes in
stratification (−0.15, −0.075, 0, +0.075, +0.15, tolerance 0.02) crossed with three
coverage targets (0, 35%, 90%, tolerance 15 percentage points), same minimum food.
Count how many goals require a new action. Report first choice and adaptive second
trial versus two trials chosen up front. No additional training.

## Results

All four approaches solved all 101 feasible initial goals in two trials. Of 480 harder
queries, 145 had a solution within the candidate set. Of these, 33 required a withheld
action. Only 12.5% of withheld transitions still had an exact familiar match (1e−6 per
field). The table reports hits out of 145 except for the last column.

| Predictor | First | Two upfront | Two adaptive | Required novel action, out of 33 |
|---|---:|---:|---:|---:|
| Ridge | 99 | 123 | 138 | 29 |
| Graph | 89 | 106 | 136 | 29 |
| Flat | 100 | 125 | 137 | 29 |
| Combined | 77 | 89 | 124 | 22 |

Uniform sampling without replacement would hit 11.14% of feasible queries in two
tries. The adaptive rule adds the first forecast residual in stratification to every
candidate, and food and coverage residuals only to those using the same workforce.
Count success on either try. This measures bounded search with a simulator, including
the benefit of a hand-written correction. It does not measure autonomous exploration in
a continuing game.

| Predictor | Unseen food MAE | Coverage MAE | Stratification change MAE | Exact inverse | Equivalent inverse |
|---|---:|---:|---:|---:|---:|
| Ridge | 6.10 | .126 | .0133 | 51.8% | 58.0% |
| Graph | 20.66 | .107 | .0150 | 25.8% | 26.6% |
| Flat | 11.63 | .126 | .0143 | 20.1% | 22.7% |
| Combined | 16.85 | .129 | .0228 | 21.1% | 21.9% |

For 512 withheld transitions, exact retrieval requires the generating action among all
43. Equivalence allows absolute errors of .01 stratification, .005 complexity, .05 coverage,
two residents, one unit of food per starting resident and .0005 field intensity. Ridge
chooses the nearest forecast in scaled outcome space. Neural models learn a separate
inverse score by cross-entropy alongside prediction of changes and centered changes.
The graph shows a coverage signal. Ridge remains competitive even with a new staffing
rule. These ten-year changes say little about sustained institutional inheritance.

[First summary](../evidence/three-graph-elder/civic.json) ·
[First trials](../evidence/three-graph-elder/civic.jsonl) ·
[Hard summary](../evidence/three-graph-elder/civic-cross.json) ·
[Hard trials](../evidence/three-graph-elder/civic-cross.jsonl) ·
[Native driver](../tools/CapitalProbe/CivicCases.cs) ·
[Training and scoring](../src/anthropocene_rl/three_graph/civic_probe.py) ·
[Reproduction](THREE_GRAPH_TRADE.md#reproduction)
