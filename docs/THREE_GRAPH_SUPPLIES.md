# Can a requested project actually get built?

## Why test this

The [direct actor experiment](THREE_GRAPH_PROPOSALS.md) found no positive
first-turn delivery of kiln or canal construction on generated maps. Every
one of those 31 requests included builders. None began with more than
one millionth of a unit of Housing Material. Only three of the kiln
requests and no canal request ranked that input before the final work.
Opening scarcity alone cannot explain a failure because multiple steps
can execute within a single resolution.

## Protocol before resolution

Go back to each of the same public procedural decisions. When legal,
draw one capital or equipment objective from the offered actions. Favor
rare canal and weir sites when available. Include housing, kilns,
governance, sanitation, livestock and fishing equipment. Keep the recipe,
scale and site fixed across each comparison. Draw the crew directly with
positive shares for gathering, production and food jobs available to
the Elder. Keep the rest of the decision, including price curves and
party behavior, fixed inside each comparison. All programs come from
the public catalog before any resolution. No action repair. Never give
the engine authority to assign staff on behalf of the actor.

Cross three binary choices of whether to request hand tools, housing
material and local extraction. Keep an explicit workforce even when a
crew is given no task. Order intermediate inputs before the final output.
Also reverse the priority, request excess material, introduce rivals for
the same workers and tools, compare a lower and higher diversion of labor
and keep a baseline devoted to food. Record the executed work and the
actual limits the resolver reports. Report unsupported choices, identical
orders and inactive comparisons. Evaluate a full proposal only once.
Do not assume a scarce variable is a binding constraint from its
opening stock alone.

Use the previous generated world partition. Compare all three encoders,
absolute and dedicated opportunity heads, simple controls, uniform
choice and a scripted complete request. Withhold larger requests and
extra competition during fitting. Ask which programs return the most
of the requested asset and how much food is given up. Include both the
best and a low-cost solution near the best observed supply. Include
results where the target cannot be filled. A single-turn positive flow
is progress. It does not imply that an entire project is complete,
or that it was worth its lifetime cost. The figures are pretraining
diagnostics only.

## Follow-up protocol on alternative canal sites

All four naturally occurring canal tasks had zero admitted work on
every supply script. The original site draw fixed one route per task,
despite **1,115 public routes** across those decisions. To separate
site selection from input readiness, return to all four decisions and
submit every offered route. Keep the complete input-first request,
including quantities, staff, extraction, prices and foraging, fixed
within a menu. Only intake, target and ordered hops can vary. A route
shorter than the requested work can cap useful delivery. Include the
original draw and require its native receipts to agree.

Report actual admission ceilings and production. Record the physical
checks on the frozen world in a separate evaluator after proposals.
Some involve hidden information. Do not let those checks affect
visibility, selection or masking. Score every route with the frozen
supply predictors using the same declared production target. Compare
with uniform choice and a visible-field rule that prefers an already
cultivated target, lower moisture, more apparent source water and
shorter paths in that order. Retain exact ties in the comparison.
This is a census of the four sampled owners' legal alternatives, not a
survey of irrigation in all villages.

## Generated-world observations

Simulator [0f021ff](https://github.com/GeeseGaggle-211/Anthropocene/commit/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2)
resolved 2,964 distinct programs at 228 fitting decisions and 2,606 at
163 inspection decisions. The fit used 13 variants each. Inspection added
three competing-job variants, with two duplicate requests resolved once.
The first-turn delivery fraction is the nonexported receipt for the
target divided by the units requested, bounded to [0,1]. A unit of canal
work or kiln construction does not certify a finished facility. The
food column uses the [map study's](THREE_GRAPH_LANDSCAPE.md) physical
receipts per opening requirement. Use equal weight per inspection
decision, including all 20 where no script could deliver.

| Requested program | Positive | Full | Mean fraction | First food |
|---|---:|---:|---:|---:|
| Final job alone, same crew | 11 | 2 | .023 | 1.035 |
| Tools then final job | 4 | 1 | .012 | 1.035 |
| Housing material then final job | 58 | 21 | .220 | 1.035 |
| Both intermediates | 77 | 35 | .334 | 1.035 |
| Both plus extraction | 128 | 119 | .751 | .833 |
| Same, final first | 17 | 17 | .104 | .833 |
| Same, ten times the material | 89 | 88 | .546 | .833 |
| Same, 8% industry | 111 | 103 | .663 | .957 |
| Same, 51% industry | 142 | 125 | .815 | .577 |
| Rival before target | 99 | 76 | .537 | .833 |
| Rival after target | 128 | 119 | .751 | .833 |
| Food staffing without production | 0 | 0 | .000 | 1.140 |

**The order of requested work is economically consequential.** Among
133 construction tasks, putting intermediates before the final request
improved 111 and impaired none. Overordering materials reduced progress
on 37. With both intermediates and extraction, all nine kiln, 24 civic
and eight sanitation requests reached their target. Housing progressed
in 70 of 88 cases. All 14 herding-tool targets filled. Of 16 fishing-tool
objectives, 13 remained out of reach across every program in their menus.
The resolver logged 286 zero food limits after a positive preceding
limit across 396 fishing-tool attempts, and 56 zero material limits
across 226 herding-tool attempts. These are attempts within production
passes, not distinct openings. No held weir construction objective
was drawn. The [weir and fisheries trials](THREE_GRAPH_GROUND_MEMORY.md)
use a different population of decisions.

## Does a good menu choice predict actual displacement?

The best available fraction averaged .821 and uniform choice .361.
For the second selection rule, retain proposals within 10% of the
predicted range below its maximum and choose the one scoring highest
on first food. “Near” measures whether the chosen program actually
delivered at least 90% of the best observed fraction. This threshold
is automatic for unreachable objectives. Among programs meeting it
the best attainable food ratio averaged .943, down from 1.140 without
that requirement. All comparisons use native receipts. The native
planner was never given the requested production objective, so it has
no comparable objective-fill score.

| Selector | Fill | Missed | First food | Near with food tie-break | Food with tie-break |
|---|---:|---:|---:|---:|---:|
| Training stratum mean | .536 | .285 | .758 | .558 | .888 |
| Nearest | .754 | .067 | .784 | .896 | .882 |
| Ridge | .800 | .021 | .627 | .933 | .897 |
| Interaction ridge | .805 | .015 | .719 | .969 | .867 |
| Trees | .701 | .120 | .782 | .926 | .874 |
| Graph shared | .535 | .286 | .852 | .733 | .867 |
| Graph detached cost | .534 | .287 | .858 | .669 | .868 |
| Graph joint cost | .562 | .259 | .839 | .653 | .870 |
| Flat shared | .815 | .006 | .770 | .969 | .851 |
| Flat detached cost | .816 | .005 | .793 | .972 | .860 |
| Flat joint cost | .811 | .010 | .791 | .972 | .857 |
| Combined shared | .815 | .006 | .751 | .954 | .851 |
| Combined detached cost | .814 | .007 | .778 | .939 | .858 |
| Combined joint cost | .804 | .017 | .808 | .936 | .862 |

Flat and combined models found high-delivery bundles consistently.
That result can be obtained by favoring input-first or high-labor
programs across many owners. Test the much narrower contrast of moving
one rival from ahead of the final job to behind it. Check the full
request for equality after swapping just the last two entries.

Of 163 switches, 112 changed nothing within tolerance, two had a
small effect and 49 raised the target fraction by more than .05.
None lowered it by more than .05. The mean gain was .215. Direction
on the 49 alone is misleading given that a constant positive prediction
scores 100%. For a baseline computed **after seeing this failure**, let
$u$ and $v$ be each job's requested quantity times its public housing
material coefficient, and $b$ the visible opening balance. Use
$\operatorname{clip}((v-b)/u,0,1)$ if $u>0$ and zero otherwise.
This assumes an upstream order exactly covering the target. It ignores
labor, trade, tools, alternative raw inputs and downstream admission.

| Predicted change | MAE | Detect gains > .05 | Specificity | ROC AUC |
|---|---:|---:|---:|---:|
| No change | .215 | .000 | 1.000 | .500 |
| Public material check | .023 | .857 | .974 | .916 |
| Nearest | .215 | .000 | 1.000 | .500 |
| Ridge | .261 | .102 | .763 | .704 |
| Interaction ridge | .262 | .102 | .763 | .712 |
| Trees | .221 | .000 | 1.000 | .512 |
| Graph joint cost | .216 | .000 | 1.000 | .700 |
| Flat joint cost | .261 | .020 | .794 | .700 |
| Combined joint cost | .257 | .020 | .807 | .699 |

The joint models weakly ranked consequential changes but missed their
size. Each flat and combined replica flagged just one of 49. The
analytic check caught 42. This is extrapolation from training without
competing rivals. [The next diagnostic](THREE_GRAPH_DEPENDENCIES.md)
adds paired supervision, varies the supply ratio and tests explicit
connections to each resource without imposing an order on the actor.

[Program results](../evidence/three-graph-elder/opportunity/supplies.json)
and [swap audit](../evidence/three-graph-elder/opportunity/priority.json)
include per-seed scores. The adjacent numeric archives contain the
program scores, outcomes, indices and paired recipe exposures.

## All the available routes

| Pangaea opening at 83 | Routes | Intake and target pairs | Distinct targets | Permitted work | Positive local production |
|---|---:|---:|---:|---:|---:|
| 18 completed turns, owner 7 | 313 | 40 | 7 | 58 | 58 |
| 42, owner 5 | 276 | 16 | 6 | 0 | 0 |
| 62, owner 5 | 276 | 16 | 6 | 0 | 0 |
| 62, owner 7 | 250 | 34 | 6 | 0 | 0 |

The 58 successes all reached the requested amount at **one** target,
tile 3377. A request can cover only part of a project. On all 1,057
other routes no season was dry enough to satisfy
[the funding rule](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderCapital.cs#L113-L124).
There were no other failing checks in this census. Offering a route
and funding it are separate. The current moisture band and the full
annual minimum used by the engine are different information.

Only the first menu has a scoring opportunity. There, choosing
uniformly gives .185 expected delivery. The fixed visible-field rule
missed it. Both ridge controls found a productive route. Of the joint
readouts the graph with initialization 73 succeeded and its second
replica missed. Both flat and both combined replicas missed. Mean,
nearest and tree scores were tied across sites. Reported fill splits
the mass equally on exact maximizers. Shortlist and first-index
metrics in the [site archive](../evidence/three-graph-elder/opportunity/routes.json)
use stable order, so they can depend on enumeration when tied.
With one successful destination and two distinct owners this does
not establish a reliable site-ranking result. Seasonal information
or remembered attempts deserve a separate visibility review. No
physical limit or public mask was changed.

## Reproduction

Use the [common variables](THREE_GRAPH_OPPORTUNITY.md#reproduction)
and complete the [generated world](THREE_GRAPH_LANDSCAPE.md#reproduction)
and [proposal](THREE_GRAPH_PROPOSALS.md#reproduction) experiments first.
Keep a fresh output directory for this sequence.

```bash
for s in 73 79 83
do
    for m in Continents Pangaea
    do
        python -m "$tg.supply_collect" "$lab/live" "$s" "$m" --probe "$probe"
    done
done
python -m "$tg.supply_collect" "$lab/live" 83 Archipelagos --probe "$probe"
for s in 73 79
do
    python -m "$tg.supply_probe" "$lab/live" --seed "$s"
done
python -m "$tg.supply_report" "$lab/live" --out "$out"
python -m "$tg.priority_report" "$lab/live" --out "$out"
python -m "$tg.route_probe" "$lab/live" --probe "$probe"
python -m "$tg.route_probe" "$lab/live" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest tests/test_supply_probe.py
```

See [ordered inputs](../src/anthropocene_rl/three_graph/supply_collect.py),
[the native funding audit](../tools/CapitalProbe/LandscapeAudit.cs),
[masked comparisons](../src/anthropocene_rl/three_graph/priority_report.py)
and [route census](../src/anthropocene_rl/three_graph/route_probe.py).
