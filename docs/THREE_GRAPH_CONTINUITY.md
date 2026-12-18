# Repeated public orders and the cost of withdrawing services

## Protocol

In the training worlds moving stewards into farming sometimes raised
crowding deaths with almost no change in food received. Test whether
the [additional orders](THREE_GRAPH_SERVICES.md) can keep towns viable
when every owner must decide again. Repeat the same nine starts, all
villages, daughters, six physical turns and accounting as the
[first repeated deployment](THREE_GRAPH_WEGO.md). These are further
diagnostics on shared histories. No new independent worlds or training.

1. Start with five public scripts. Keep the latest visible workforce
   and reproduce recent output with both upkeep requests, skip those
   requests, or omit work orders. Also move all stewards into farming
   or up to six percent of residents from farming to stewardship. These
   changes repeat on each actual decision and can compound. Retain
   policy settings and explicit trade controls. A workforce held in
   place can be expensive in a changing economy. No automatic takeover
   when a planned output falls short.
2. On every active turn regenerate the original twelve template draws
   and all service options, including the partial staffing shifts. Remove
   exact duplicates, preserving first occurrence. Score the identical
   menu at a given public view regardless of model or objective. Commit
   only the top proposal. Use the first in a tie, including for simple
   controls. Each subsequent slate reflects what actually happened.
3. Compare the first-turn food ratio with the first-turn population ratio
   as separate selection criteria. Do this with the frozen **plain** and
   **services** fits for graph, flat and combined with the shared absolute
   and dedicated cost readouts from each fit. Keep 73 and 79 separate.
   Repeat with conditional mean, neighbors, ridge, interaction ridge and
   trees. Reuse the same conditional mean without extra inputs. The
   additional service inputs depend only on observations and proposals.
   Repeated play excludes the engine's per-program outlook call, which
   is evaluated separately in the single-intervention study.
4. Inspect the share of original versus new orders chosen, workforce,
   upkeep, exchanges, relative population and food coverage across
   complete paired histories. Compare the number alive and total
   person-years, including early failures. Give each starting world and
   age one vote. Six decisions can span different amounts of physical
   time. A changed selection criterion is an inference diagnostic. It
   does not specify a posttraining reward, welfare function or training
   curriculum.

The comparisons test several limitations of short-horizon forecasts.
A plan can sustain today's population while consuming all capital, move
people between settlements, or defer a shock beyond the planning horizon.
The training labels cover one focal owner with native opponents. These
deployments also change every opponent, and later choices can differ
even if the opening choices agree.

## What happened over six decisions

Across nine checkpoints, 71 policies completed 639 trajectories.
Including the nine native references, all 648 deployments completed
six turns, or 100.5–100.7 physical years on average by controller.
The native and direct runs together cover 91,307 owner decisions.
The 90,115 manual decisions include 6,140 scripted choices and
83,975 selections from 1,600,440 proposals. No learning took place
during play.

The clearest difference was **which consequence the Elder used
to compare two orders**. With a dedicated opportunity readout,
selecting for first population supported more people at the end than
selecting for first food in all twelve paired means across encoders,
initializations and input variants. Switching from the absolute
forecast to the dedicated readout, keeping the first population
objective, helped in eleven of twelve. Adding service information
to that dedicated readout helped in five of six.

### Operating a settlement

The first three columns show end population relative to the native
end population on the same start, food demand covered, and person-years
per starting resident per elapsed year relative to native. First
divide within the paired starts and then average. Trades are settled
deals over the six turns. For each controller the staffing shares pool
all recorded assignments to managed settlements. They are conditional
on an economic plan. Upkeep shows counts with positive production
over requests for both maintenance items, pooled across starts.
Neural policies contribute twice as many trajectories as a single
script or simple model.

| Policy | Population | Coverage | Relative exposure | Trades | Stewards | Farmers | Upkeep |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1.0000 | 0.8232 | 1.0000 | 2.1 | — | — | — |
| Repeat and maintain | 0.5628 | 0.7492 | 0.7486 | 21.8 | 0.056 | 0.712 | 541/798 |
| Skip upkeep | 0.4564 | 0.7052 | 0.6742 | 26.9 | 0.052 | 0.713 | 0/0 |
| No work | 0.4160 | 0.6926 | 0.6387 | 24.0 | 0.051 | 0.721 | 0/0 |
| Withdraw stewards | 0.4607 | 0.6907 | 0.6101 | 103.9 | 0.000 | 0.654 | 262/798 |
| Add up to 6% | 0.5826 | 0.7559 | 0.7604 | 21.6 | 0.248 | 0.517 | 549/798 |
| Trees | 0.6349 | 0.7573 | 0.8127 | 20.6 | 0.147 | 0.647 | 502/726 |
| Graph cost | 0.6382 | 0.7591 | 0.8042 | 28.9 | 0.214 | 0.556 | 988/1385 |
| Flat cost | 0.6185 | 0.7530 | 0.8022 | 21.9 | 0.208 | 0.582 | 874/1255 |
| Combined cost | 0.6262 | 0.7534 | 0.8080 | 22.4 | 0.217 | 0.562 | 862/1156 |

The last four rows use service features and select on first
population. Skipping upkeep, cancelling the entire work list or
withdrawing the stewards each cost population on six starts and
tied on three, relative to repeating and maintaining. Adding up to
6% improved three, tied three and hurt three. Repeating this transfer
can accumulate a much larger occupation share. The additional
trade under withdrawal did little for coverage.

### Matched selectors

In each pair of columns, **People** means choose the plan with the
highest predicted first population per opening person. **Food**
means choose the highest first food receipt relative to opening
demand. Both policies must make fresh decisions for all owners on
their own evolving trajectory. Population still measures the ratio
to native after six decisions. Extra is the share of owner decisions
selecting a distinct option appended to the original twelve templates.
When a new option duplicates an original it remains in the original
set. The denominator includes decisions with no extra option.

| Selector | Population, People | Population, Food | Coverage, People | Coverage, Food | Extra, People | Extra, Food |
|---|---:|---:|---:|---:|---:|---:|
| Plain mean | 0.3615 | 0.3767 | 0.6926 | 0.6889 | 0.0266 | 0.0062 |
| Plain nearest | 0.4957 | 0.4991 | 0.7309 | 0.7007 | 0.4395 | 0.4370 |
| Plain ridge | 0.6096 | 0.4633 | 0.7444 | 0.6882 | 0.6015 | 0.5639 |
| Plain interaction | 0.5595 | 0.4825 | 0.7478 | 0.6859 | 0.3741 | 0.2787 |
| Plain trees | 0.6290 | 0.5352 | 0.7528 | 0.6980 | 0.5732 | 0.5950 |
| Services nearest | 0.5569 | 0.4871 | 0.7464 | 0.6978 | 0.5061 | 0.5202 |
| Services ridge | 0.6300 | 0.5015 | 0.7496 | 0.6931 | 0.4774 | 0.4264 |
| Services interaction | 0.5430 | 0.4701 | 0.7448 | 0.6889 | 0.3436 | 0.3048 |
| Services trees | 0.6349 | 0.5320 | 0.7573 | 0.7005 | 0.5675 | 0.5463 |
| Plain graph absolute | 0.6008 | 0.5338 | 0.7449 | 0.7206 | 0.5047 | 0.6394 |
| Plain graph cost | 0.6266 | 0.4996 | 0.7471 | 0.6996 | 0.5132 | 0.6693 |
| Plain flat absolute | 0.5853 | 0.4896 | 0.7399 | 0.6902 | 0.5297 | 0.5671 |
| Plain flat cost | 0.6061 | 0.5005 | 0.7530 | 0.6929 | 0.4972 | 0.5342 |
| Plain combined absolute | 0.5844 | 0.4893 | 0.7373 | 0.6885 | 0.5000 | 0.5436 |
| Plain combined cost | 0.6118 | 0.4921 | 0.7541 | 0.6889 | 0.5376 | 0.5745 |
| Services graph absolute | 0.6013 | 0.5300 | 0.7381 | 0.7018 | 0.5378 | 0.4011 |
| Services graph cost | 0.6382 | 0.5569 | 0.7591 | 0.6996 | 0.5143 | 0.4663 |
| Services flat absolute | 0.5984 | 0.5067 | 0.7422 | 0.6916 | 0.5362 | 0.4994 |
| Services flat cost | 0.6185 | 0.5005 | 0.7530 | 0.6916 | 0.6106 | 0.4987 |
| Services combined absolute | 0.5950 | 0.5177 | 0.7283 | 0.6939 | 0.4727 | 0.6012 |
| Services combined cost | 0.6262 | 0.5115 | 0.7534 | 0.6916 | 0.4826 | 0.6199 |

Graph with service features and a cost head reached .674 and .603
of native population on the two initializations. Flat reached .630
and .607. Combined reached .617 and .635. The tree result of .635 is
inside the graph range. The small difference in pooled means gives
little reason to prefer the graph here. For the same inputs and
food objective, only the graph mean improved on switching from the
absolute to the cost head.

### Dependence on the starting economy

These rows also use the People selector, the service inputs and,
for the neural arms, the cost readout. Each group of three maps
gets its own matched native denominator.

| Starting turn | Repeat and maintain | Trees | Graph | Flat | Combined |
|---|---:|---:|---:|---:|---:|
| 6 | .394 | .527 | .531 | .523 | .537 |
| 21 | .430 | .459 | .466 | .454 | .478 |
| 51 | .865 | .919 | .917 | .878 | .863 |

The later checkpoints have much more productive existing work to
preserve. Even the fixed script reached .865 of native at turn 51.
The same script was far behind at turn 6. Staying near an established
plan and building a viable economy from the beginning are distinct
tests. The [direct policies](THREE_GRAPH_DEPLOYMENT.md) have no
such menu to select from. Differences between these experiments
include both opportunity sets and fitted models. The [service
forecast experiment](THREE_GRAPH_SERVICE_RETURNS.md) tests a proposed
estimate on individual openings. None of the new estimates were used
in these trajectories.

## Reproduction

Reuse the original [WEGO checkpoints](THREE_GRAPH_WEGO.md#replay)
and the [service fits](THREE_GRAPH_SERVICES.md) under `$lab/live`.
Keep the same checkpoint build for the entire run. Supply
`wego.json.gz` in the output directory.

```bash
tg=anthropocene_rl.three_graph
for stage in scripts controls
do
  python -m "$tg.continuity_probe" "$lab/wego" --probe "$probe" --stage "$stage"
done
for goal in first_people first_food
do
  python -m "$tg.continuity_probe" "$lab/wego" --probe "$probe" --stage models --goal "$goal"
done
python -m "$tg.continuity_report" "$lab/wego" --out "$out"
python -m pytest tests/test_continuity_probe.py
```

[Run details and paired changes](../evidence/three-graph-elder/opportunity/continuity.json)
and the [interval archive](../evidence/three-graph-elder/opportunity/continuity.json.gz)
support replay of the tables without fitting models. The deployment
chooses the first tied proposal, so a method with frequent exact ties
can depend on proposal order.
