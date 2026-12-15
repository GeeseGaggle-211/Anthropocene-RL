# Does economic connectivity matter beyond sparsity?

## Design fixed before training

The [compression diagnostic](THREE_GRAPH_COMPRESSION.md) found that
multiplying compressed representations and asking the model to recover
its inputs did little for several visible technologies. Supplying
role-specific numerical products helped. That comparison simultaneously
changed which inputs were connected, what quantities survived pooling
and how they were multiplied. Separate the effect of connectivity in
a small residual readout while preserving the complete proposal and
shared decoder in every architecture.

1. Use the same public skill and capital cubes, coarse capacity-band
   ablation, paired loss, optimizer, eight passes, examples and matched
   seeds as the [technology experiment](THREE_GRAPH_TRANSFER.md).
   Carry every fit forward to all three irregular panels without updates.
   Preserve the price and production heads and evaluate both. Compare
   with the original graph, flat and combined fits, simple controls
   and explicit exposure predictors.
2. Give each model a small additional opportunity readout for farming,
   herding, fishing and gathering. Use the same scalar observations and
   proposed employment, effort and policy controls in every treatment.
   Allow a learned product of nonlinear state and action projections
   in each role. The module receives no constructed harvest estimates,
   skill multipliers, role-specific accounting formula or hidden inputs.
   It adds a residual to all twelve output coordinates. No control,
   including trade, is removed from the original complete program.
3. Vary only the binary connections from visible quantities to role
   modules. Compare every chosen state variable reaching all four roles,
   a public economic assignment and a degree-preserving shuffle. Keep
   the same potential weights, shapes and initialization. The dense
   model has more active connections. The shuffled model preserves
   the number of active inputs for every role and the number of roles
   per quantity. Keep shared calendar and village information.
4. Measure regret with all actions, independently sampled bundles,
   one fixed workforce under changed prices, new exchange costs and
   individual technology effects. Retain fits separately. Inspect
   matched prediction changes under genuinely identical public views.
   A fourth check changes the economic links only after fitting to
   measure reliance on those inputs without retraining.

These links are domain assumptions in an experimental learner. The
engine exposes ownership and many eligibility edges. For example its
technology nodes are linked to society, while the relationship between
Dairying and the marginal return to another herder is implicit in the
rules. The common module can read named public scalar features before
graph compression. This is a test of a shared additional readout
across backbones. It cannot attribute a difference solely to native
graph message passing or its computational cost. The masks are applied
with ordinary dense PyTorch operations for a controlled comparison.
No throughput claim, release gate or new policy is implied.

## Does the connection pattern matter in the public view?

**Yes, most clearly when transferring to unfamiliar production orders.**
Each role receives projections of the opening state $s$ and that role's
controls $u_r$. With a binary mask $m_r$ the added relative prediction is

$$
W\,\mathop{\mathrm{concat}}_r
  \big[\mathrm{GELU}(A_r(m_r\odot s)+b_r)\odot
       \mathrm{GELU}(B_r u_r+c_r)\big]+d.
$$

Each branch of the product has width 32. Transformations use the same
fit-derived scales and clipping. The economic and shuffled patterns
each have 101 links across 61 public variables. The shuffle kept 69 of
the economic links. The dense pattern has 244. Only 37 variables varied
in fitting. Restricting to those variables, the respective counts are
62, 62 and 148. The economic pattern assigns 16, 18, 8 and 20 varying
inputs to farming, herding, fishing and gathering. The shuffled pattern
assigns 17, 13, 12 and 20. Consequently the per-role degree control
holds for the full input set and only approximately for informative
inputs. The [mask inventory](../evidence/three-graph-elder/opportunity/routing-public.json)
identifies every assignment. This is one deterministic shuffle.

The [transfer data](THREE_GRAPH_TRANSFER.md) train the models. Freeze them
and rank the independent multi-job orders in each of the 672 other
openings. Each entry is mean missed local production before slaughter
or passive aquatic food. The first column uses the ordinary output of
the economic fit. The final column takes that same trained economic
model's relative output and substitutes the shuffled links at inference.

| Model | Shared | Economic | Shuffled fit | Dense | Shuffle after fit |
|---|---:|---:|---:|---:|---:|
| Graph | 72.49 | 33.40 | 64.24 | 38.80 | 72.19 |
| Flat | 78.86 | 35.15 | 60.27 | 40.33 | 72.01 |
| Combined | 73.93 | 35.45 | 61.32 | 37.20 | 70.86 |

The two graph fits missed 33.5 and 33.3. Flat missed 35.3 and 35.0.
Combined missed 32.7 and 38.2. Even within the same diagnostic the
ordering can change with initialization. Against a shuffled fit, the
economic graph won on 432 openings, lost on 191 and tied on 49 after
averaging the two initialization losses per opening. Against dense,
that became 264 wins, 234 losses and 174 ties. Dense won on average for
flat on Fusion by 3.04 and combined on Frontier by 2.71. Relevance is
a stronger finding than a general benefit of sparsity.

With the same training distribution, the [earlier comparison](THREE_GRAPH_COMPRESSION.md)
gave 49.9 for trees, 38.5 for explicit exposure ridge and 26.2 for
combined with engineered products. Linear interactions restricted
to the same economic mask gave 76.5. Connectivity alone did not
explain all the gains. Exchange is another limiting case. Missed value
at a fixed staff averaged .340, .332 and .331 for graph, flat and
combined with economic links, versus .341, .330 and .329 with dense.
The additional paths here cover production. They never read a price.

### Matched technologies

Using only the [ordinary public inputs](../evidence/three-graph-elder/opportunity/routing-public.npz),
the 48 matched environments give 1,536 states and 36,864 crew and
price alternatives. Average missed local production across workforces
was 20.75, 25.94 and 19.78 with economic connections. Shuffled gave
29.63, 29.38 and 39.67. Dense gave 28.77, 24.49 and 24.72. A selector
that knew both physical alternatives but could only choose **one**
crew for each publicly identical pair still missed 14.13.

All three economic fits predicted the direction of a material Dairying
effect correctly in 97% of cases, yet their Netmaking and installed
weir signs were at 50%. Opposite signs were required for publicly
identical fishing grounds. Separate [history](THREE_GRAPH_GROUND_MEMORY.md)
and coarse capacity measurements address that part of the problem.
The [node test](THREE_GRAPH_NODE_READOUT.md) examines whether a model
can use its own learned representations without adding these numerical
paths.

## What if the Elder can distinguish productive waters?

The [band comparison](THREE_GRAPH_TRANSFER.md#selection-and-intervention-errors)
adds the game's visible coarse seasonal maximum to the diagnostic
adapter. This information is missing from the current Elder record.
The experiment changes the actor input in the lab only. No other
capacity estimates, fishing outputs or private records enter the fit.
The input was reserved but constant in the public-only comparison.
With the band, 38 of 61 quantities vary. The respective numbers of
active varying links are 63, 63 and 152.

| Encoder with the band | Economic | Shuffled | Dense | Economic Netmaking sign | Economic weir sign |
|---|---:|---:|---:|---:|---:|
| Graph | 11.95 | 14.55 | 15.25 | 74% | 77% |
| Flat | 12.55 | 17.19 | 18.47 | 82% | 80% |
| Combined | 10.45 | 16.03 | 16.60 | 80% | 76% |

These are missed local food on the matched skill set and directions of
material paired effects. The public information bound of 14.13 no
longer applies once the waters can be distinguished. Under the same
band, trees missed 18.44. Exposure ridge missed 13.99 but recognized
99% and 97% of the respective signs. A selector can put the right
value on labor in aggregate even while frequently getting the
marginal return to equipment wrong. The classification percentages
refer to whichever contrasts exceed the physical threshold, including
opposing effects on matched waters.

### Frozen transfer with the band

| Model | Shared | Economic | Shuffled | Dense | Shuffle after fit | Economic at 73 and 79 |
|---|---:|---:|---:|---:|---:|---:|
| Graph | 73.16 | 33.14 | 40.32 | 36.62 | 51.79 | 36.0, 30.3 |
| Flat | 71.48 | 32.46 | 44.09 | 38.21 | 52.72 | 31.4, 33.6 |
| Combined | 68.37 | 34.10 | 43.79 | 45.09 | 46.10 | 32.1, 36.1 |

On the 672 irregular menus the economic graph beat dense 262 times
and lost 224, with 186 ties. Against the shuffled fit it won 311 and
lost 233. The analogous win and loss counts against dense were 257
and 248 for flat and 284 and 257 for combined. In this particular
transfer the band did little for the economic graph and made the
shuffled control considerably stronger. The earlier models with
explicit products scored 27.5, 29.8 and 27.5 respectively, and
exposure ridge scored 24.9. Changing connectivity alone has not
recovered all of the value in those simpler physical interactions.

Mean bid losses on the irregular comparison's fixed-crew grid were
.340, .324 and .334 with economic connections. They were .340, .320
and .330 with dense connections. A production path that largely
ignores price and supplier state leaves that opportunity unresolved.

## Reproduction

Use the [compression workflow](THREE_GRAPH_COMPRESSION.md#reproduction)
to create the underlying training and exposure files. The paired
reports and matching numeric archives cover the [ordinary](../evidence/three-graph-elder/opportunity/routing-public.json)
and [assisted](../evidence/three-graph-elder/opportunity/routing-band.json)
inputs. The input masks, active controls and training traces are in
the reports. There are 18 distinct fits per view and 45 recorded
estimates including inference perturbations and linear controls.

```bash
for s in 73 79
do
    python -m "$tg.routing_probe" "$lab/transfer" --seed "$s"
done
python -m "$tg.routing_report" "$lab/transfer" --out "$out"
ANTHROPOCENE_CAPITAL_PROBE="$probe" python -m pytest tests/test_routing_probe.py
```
