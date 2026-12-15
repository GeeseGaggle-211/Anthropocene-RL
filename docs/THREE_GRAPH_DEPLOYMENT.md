# What changes when the Elder must keep managing the settlement?

## Commitments before collecting repeated choices

At the first choice, [changing the weight on economic management](THREE_GRAPH_GATE_WEIGHT.md)
mostly restores access to the lower decisions. A fixed frequency can
do that too. In the [earlier deployment](THREE_GRAPH_WEGO.md) very
little construction actually happened. A one-off intervention followed
by an automatic Elder can conceal this problem. Test all controllers
on the nine earlier matched starting worlds for six simultaneous
resolutions. Use the live research engine pinned to those saves.

* Take the graph, flat and combined programs fit on the full mixed
  curriculum, including both training starts. Retain the same anchored
  assignment prior. Compare each with the frequency gate and linked
  gate over exactly the same frozen parameters. Refit neither.
* Also compare the two joint refits from the [likelihood test](THREE_GRAPH_LIKELIHOOD.md).
  Keep the same sampling and pricing rules during deployment.
* Include the five simple profile predictors from the full pooled
  curriculum and the previous and equal staffing controls. Compare
  with the native reference from exactly the same checkpoint. Repeat
  the controls to check deterministic parity where the controls
  did not use the changed training data.

Every owner, including new entrants, acts from its own public observation.
Use the original map, turn, owner and start key throughout. Proposals
are sealed together before native settlement. Never supply a policy
with a rival, a native rollout or a later observation. The sole extra
input for the linked gate is computed from the current public state.
Keep actual orders under the original canonicalization and receipt checks.
Pair complete starts across all methods. Preserve and report any failures
rather than silently substituting orders or filling missing history.

Report age, physical time, end population, exposure over time, unmet
demand, production and its sources, capital, work and trade alongside
native ratios. Track whether opening the economic choice changes
how many work orders get made, how often they yield output and the
shares of idle and assigned workers. All assigned roles together
partition the resident population. Idle and material work come out
of the Gatherer assignment. Use accepted food gatherers before
expedition departure for the food share and report the gross assignment
separately. These are per-decision labor counts and can include a
person across several turns. The whole world uses each
policy. The result blends choices by an Elder with changes in its
counterparties. A corrected policy can influence every later
observation. Paired random keys improve comparison but do not
guarantee identical evolved histories.

The [trade eligibility test](THREE_GRAPH_PARTICIPATION.md) identified
an asymmetry for the player at slot zero under manual versus native
management. The map deployments preserve the original owners, including
slot zero where present. The paired ordinary town interventions provide
a separate comparison.

In the raw archive, `filled` means any positive output on an explicit
work item. The historical `capital` counter is the number of positive
infrastructure receipts, including maintenance and excluding housing.
For the construction comparison count the six named projects with
positive output across all camps once per type per world turn. Sum
over the trajectory as `project_turns`. Count positive canal, civic
and sanitation upkeep types separately as `maintenance_turns`. A
fractional output counts as activity and can leave a project unfinished.
These metrics use the [production records](../tools/CapitalProbe/WegoCases.cs#L69-L71).

The trajectories on stream 83 are reused for diagnosis. These outcomes cannot
choose a training variant or establish that a change will transfer to
other worlds, other opponents or a longer horizon. No online training,
reward changes or alterations to economic rules.

## Evidence after six simultaneous decisions

Every policy completed all nine starts. Including the nine reused
native references, that is **405 world trajectories**, 2,430 world
turns and 61,972 owner decisions. The 36 repetitions of the two fixed
workforce controls reproduced the earlier trajectories exactly. The
mean elapsed duration was 100.5–100.7 years depending on policy. All
original owner identities survived in all runs. That binary survival
check missed substantial differences in the population they supported.

Each row gives one vote to each origin and averages over the paired
initializations for manual controllers. A plan is an explicit managed
settlement per active owner decision. Items, positive items, construction
and maintenance type counts and trades are totals per world trajectory.
Coverage is the fraction of food demand met. Exposure is realized
person-years divided by initial population times physical years.
Growth divides closing population by opening population. The last
column **first divides by the native closing population on the same
start**, then averages. Dividing the group means would answer a
different question.

| Controller | Plans | Items | Positive | Build | Upkeep | Trades | Coverage | Exposure | Growth | Relative to native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | — | — | — | 14.89 | 7.89 | 2.1 | 0.823 | 1.361 | 2.015 | 1.000 |
| Equal | 0.92 | 748.78 | 312.78 | 9.28 | 6.00 | 76.3 | 0.540 | 0.571 | 0.261 | 0.123 |
| Interaction | 0.75 | 492.72 | 187.00 | 7.00 | 5.61 | 46.7 | 0.684 | 0.876 | 0.807 | 0.381 |
| Mean | 0.93 | 565.44 | 199.00 | 5.78 | 5.72 | 34.9 | 0.692 | 0.903 | 0.894 | 0.408 |
| Nearest | 0.70 | 443.78 | 159.83 | 6.94 | 5.22 | 38.4 | 0.700 | 0.947 | 0.968 | 0.461 |
| Previous | 0.91 | 683.94 | 250.06 | 7.44 | 5.78 | 49.6 | 0.699 | 0.833 | 0.751 | 0.414 |
| Ridge | 0.66 | 440.11 | 169.06 | 7.39 | 5.22 | 47.3 | 0.693 | 0.885 | 0.839 | 0.419 |
| Trees | 0.52 | 312.28 | 105.44 | 6.33 | 4.11 | 30.4 | 0.703 | 0.967 | 1.004 | 0.479 |
| Graph joint | 0.23 | 223.33 | 64.83 | 5.72 | 3.44 | 28.9 | 0.681 | 0.936 | 0.968 | 0.438 |
| Graph frequency | 0.72 | 580.22 | 182.44 | 7.44 | 5.39 | 51.5 | 0.669 | 0.878 | 0.878 | 0.384 |
| Graph linked | 0.64 | 563.50 | 180.50 | 7.17 | 5.61 | 47.2 | 0.671 | 0.893 | 0.881 | 0.389 |
| Graph constant | 0.82 | 869.00 | 266.50 | 9.17 | 5.61 | 59.0 | 0.648 | 0.830 | 0.750 | 0.323 |
| Graph separate | 0.81 | 751.22 | 232.72 | 8.39 | 5.67 | 54.3 | 0.660 | 0.841 | 0.774 | 0.337 |
| Flat joint | 0.28 | 258.11 | 67.61 | 5.78 | 3.11 | 31.1 | 0.665 | 0.907 | 0.938 | 0.406 |
| Flat frequency | 0.73 | 590.44 | 178.22 | 7.00 | 5.28 | 62.1 | 0.640 | 0.851 | 0.819 | 0.339 |
| Flat linked | 0.67 | 607.83 | 187.22 | 7.78 | 5.67 | 49.2 | 0.653 | 0.886 | 0.874 | 0.364 |
| Flat constant | 0.80 | 653.94 | 184.28 | 8.11 | 5.22 | 58.9 | 0.630 | 0.842 | 0.807 | 0.325 |
| Flat separate | 0.84 | 682.50 | 192.56 | 7.61 | 5.56 | 48.9 | 0.638 | 0.845 | 0.779 | 0.326 |
| Combined joint | 0.29 | 240.39 | 72.39 | 5.50 | 3.72 | 36.7 | 0.657 | 0.898 | 0.924 | 0.395 |
| Combined frequency | 0.71 | 525.17 | 163.94 | 6.72 | 5.28 | 56.6 | 0.640 | 0.858 | 0.860 | 0.358 |
| Combined linked | 0.67 | 518.11 | 163.44 | 7.00 | 5.56 | 44.6 | 0.642 | 0.880 | 0.889 | 0.367 |
| Combined constant | 0.82 | 717.28 | 218.22 | 8.22 | 5.61 | 60.3 | 0.644 | 0.850 | 0.795 | 0.335 |
| Combined separate | 0.83 | 602.17 | 194.61 | 7.39 | 5.28 | 45.9 | 0.655 | 0.861 | 0.819 | 0.354 |

Joint uses the pooled actor. Frequency and Linked replace the eligible
mode distribution [at inference](THREE_GRAPH_GATE_WEIGHT.md).
Constant and Separate change the [loss during fitting](THREE_GRAPH_LIKELIHOOD.md).
The simple classifiers choose a profile and sample it. Previous and
Equal change the workforce prior. All direct programs retain their
other decisions, including exchange.

### What changed together

The four comparisons with Joint below each have six matched
architecture and initialization pairs. Each pair covers nine starts.
The counts describe those shared observations and do not imply
independent trials.

| Intervention | Change in positive items | Change in build types over turns | Coverage change in points | Change in native-relative population | Lower population out of 54 |
|---|---:|---:|---:|---:|---:|
| Frequency | +106.6 | +1.39 | −1.81 | −.0527 | 52 |
| Linked | +108.8 | +1.65 | −1.26 | −.0397 | 45 |
| Constant | +154.7 | +2.83 | −2.75 | −.0848 | 49 |
| Separate | +138.4 | +2.13 | −1.68 | −.0739 | 48 |

All six paired means for each intervention show more positive work
items and lower closing population. The linked estimator reduced the
loss compared with the fixed frequency in aggregate. The comparison
does not show that the extra projects caused the losses. The
[crossed experiment](THREE_GRAPH_MODE_CROSS.md) isolates a mode change
at one opening. Here even the future observations and trade partners
can differ.

### Mature settlements and food production

| Opening turn | Native years | Native growth | Graph joint | Flat joint | Combined joint | Trees | Previous |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | 119.47 | 3.516 | 1.895 | 1.934 | 1.925 | 1.850 | 1.068 |
| 21 | 103.08 | 1.507 | .680 | .620 | .613 | .720 | .713 |
| 51 | 79.35 | 1.023 | .328 | .260 | .234 | .443 | .473 |

The last six columns all measure closing people per opening resident.
The dates differ in their economies as well as their physical duration.
In the latest starts native met 93.3% of food needs. Graph, flat and
combined met 68.6%, 64.5% and 62.8%. The recorded terrestrial food
component per unit of demand was .906 for native, .662, .585 and .561
for the three actors and .798 for the previous-workforce control.
Over all ages the actors supplied **more** fish per unit of demand
(.080–.092 versus .037) but much less terrestrial food (.518–.563
versus .791). There was little canal construction and no positive
weir construction in these histories. They give limited evidence
about those investments. See the [dedicated work-order comparisons](THREE_GRAPH_WORK_ORDERS.md)
for requested work and the [service deployments](THREE_GRAPH_CONTINUITY.md)
for another choice of forecast targets.

## Reproduction

Start with [WEGO checkpoint creation](THREE_GRAPH_WEGO.md#replay),
[previous assignments](THREE_GRAPH_WORKFORCE_PRIOR.md), [pooled actors](THREE_GRAPH_UNION.md),
the fitted gate and both likelihood variants. Preserve the same
`CapitalProbe` build for checkpoint restoration. The report uses
`wego.json.gz` and `anchor-play.json.gz` in the output directory.
Keep the subdirectories `common`, `gate`, `likelihood` and `wego`
under the same lab root.

```bash
tg=anthropocene_rl.three_graph
for stage in simple pooled gate refit
do
  python -m "$tg.economic_play" "$lab/wego" "$stage" --probe "$probe"
done
python -m "$tg.economic_play_report" "$lab/wego" --out "$out"
python -m pytest tests/test_economic_play.py
```

The [complete report](../evidence/three-graph-elder/opportunity/economic-play.json)
records the paired changes for each start. The [step archive](../evidence/three-graph-elder/opportunity/economic-play.json.gz)
is sufficient to repeat the comparisons with those two predecessor
archives. [Tests](../tests/test_economic_play.py) verify population
accounting, coverage of all controllers, control parity, project
counts and the distinction between gathering, materials and idle labor.
