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
