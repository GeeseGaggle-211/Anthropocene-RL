# Do returning workers change the cost of staying in one place?

## Follow-up design

The first [six-turn deployment](THREE_GRAPH_WEGO.md) from the early
Continents opening showed 42% of the graph joint population in mobile
parties at closing, compared with 3% for native planning. Food and
population fell behind the native trajectory. The generated economic
system makes a party's return relevant to future staffing. It also
[defers reintegration if the camp moves](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/TurnResolver.cs#L214-L237).
This observation motivates a factorial intervention. All comparisons are
exploratory and reuse the three held maps.

Test all 24 direct controllers, starting at six completed turns. Keep
their parameters fixed and resolve six consecutive decisions on each map.
Vary two parts of the distribution before drawing any action.

1. Keep the settlement mode distribution, or always select Economy
   when it is legally available. In the latter case suppress only
   the competing village Move and Dispatch modes. Sites without an
   economy retain their original behavior.
2. Keep the party distribution, prioritize return for detachments
   carrying the visible recall flag, or prioritize return for all
   owned parties. Prefer a legal reintegration at the home settlement.
   Otherwise favor a legal move that strictly decreases the remaining
   distance to the source, using costs on the visible directed tile
   graph. Select among equally close destinations with the policy.
   If no such action is visible, use the original distribution.

All other heads keep their original scores, including occupations,
activities, commercial terms, civic policy and the incidental hunting
decision on a move. Control settings and proposals are fixed before
seeing any outcome. The origin and owner-indexed random streams are
shared. Later states and legal choices can diverge. No change to native
rules, candidate generation, workforce counts or work order after
sampling. A move can still fail to bring the party home. There is no
access to the native planner's [waypoint computation](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/Agents.cs#L436-L464)
or expectation that this uses the same route. Hunter movement costs
on visible edges supply a distance estimate, and the actual legal
destination list limits each hop.

Compare the final population ratio to the corresponding all-native
trajectory. Include unmet consumption, time, activity, trade, deaths,
births, food sources and the share away. Report each intervention
and the interaction of settling and returning. This tests opportunity
costs of *policy components*, without recommending either restriction
for the game or defining a reward. The original direct actors remain
unrestricted. The independent menu selectors stay in the WEGO panel.

## Early settlement results

The high mobile share was a visible symptom. **Bringing people home
did not close the demographic gap.** Keeping eligible settlements in
place and directing all parties back eliminated the closing mobile
share for all six neural controllers. All three joint policies then
finished with fewer people on every map.

All 360 additional deployments completed. The table gives final
population as a fraction of matched native population, averaged
over the two starts and three maps. Open reuses the original
trajectory at date six. These starts span about 119 physical years
over six decisions. In the last two columns the village favors
Economy while parties follow the indicated policy.

| Policy | Open | Stay | Recall flagged | Return all | Stay + recall | Stay + return |
|---|---:|---:|---:|---:|---:|---:|
| Training mean | .397 | .374 | .295 | .064 | .193 | .133 |
| Nearest | .488 | .479 | .417 | .399 | .388 | .364 |
| Ridge | .411 | .351 | .355 | .338 | .276 | .290 |
| Interaction | .448 | .356 | .388 | .366 | .280 | .273 |
| Trees | .507 | .480 | .427 | .411 | .359 | .308 |
| Prior | .204 | .192 | .215 | .227 | .188 | .198 |
| Graph detached | .483 | .397 | .457 | .413 | .405 | .410 |
| Graph joint | .483 | .402 | .450 | .397 | .394 | .371 |
| Flat detached | .523 | .452 | .513 | .481 | .421 | .421 |
| Flat joint | .522 | .453 | .525 | .482 | .413 | .413 |
| Combined detached | .502 | .430 | .452 | .398 | .393 | .390 |
| Combined joint | .493 | .431 | .456 | .393 | .400 | .376 |

Compare the two simultaneous changes with the sum of intervening on
each alone. The remaining interaction in native-relative population
was +.056 for graph joint, +.001 for flat joint and +.044 for combined
joint. Favoring return for flagged parties alone was less damaging
on average than favoring it for everyone. The flat joint change from
.522 to .525 under the flagged rule is small.

Under both broad restrictions, consumption coverage increased from
.694 to .714, .690 to .707 and .687 to .709 respectively. Terrestrial
production rose from .392 to .547, .426 to .578 and .388 to .565
relative to total need. Fish production fell from .134, .164 and .164
to between .003 and .004. The mean number of daughters fell from 10.3,
12.7 and 11.3 to 4.8, 6.2 and 4.3. Births per thousand person-years
fell by roughly two while deaths per thousand moved by less than .2.
Coverage uses actual accumulated need, which itself changes with the
population. A higher fraction fed can coexist with a smaller society.
This intervention changes many later decisions. It provides no reason
to forbid movement or impose a return strategy on the learned Elder.

### Reproduction

Use the [same WEGO sessions and fits](THREE_GRAPH_WEGO.md#replay)
and build. The [compressed resolutions](../evidence/three-graph-elder/opportunity/mobility.json.gz)
and [summaries](../evidence/three-graph-elder/opportunity/mobility.json)
retain all five interventions, owner counts, route decisions and
separate starts.

```bash
python -m "$tg.mobility_probe" "$lab/wego" --probe "$probe"
python -m "$tg.mobility_report" "$lab/wego" --out "$out"
python -m pytest -q tests/test_mobility_probe.py
```
