# Forecasting the effect of staffing and upkeep

## Design before the new fits

The [service interventions](THREE_GRAPH_SERVICES.md) include towns
where withdrawing stewards changes deaths despite a fixed food
receipt. The [repeated tests](THREE_GRAPH_DEPLOYMENT.md) demonstrate
that population losses can be large in later economies. The native
outlook supplies material production bands. It does not combine the
resulting capital with staff to estimate the service a proposal
can provide.

Use the 320 fitting decisions and 240 inspection decisions of the
service experiment unchanged. This is a follow-up on known examples,
including the less familiar Archipelagos and the latest two decision
ages. Preserve the full proposals and active prices. Change only what
the scorer can see. No change to the game, supervision, action set,
loss, training duration or identities. Keep matched fits 73 and 79
and inspect stream 83 after fitting.

### Public inputs

For every proposed economic plan combine current population, civic
complexity and stratification, water service, installed capital, prior
mortality rates, staffing, requested work and scheduled years. Use
the [public observations](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/ElderObservation.cs#L302-L360)
and coefficients fixed for this opening configuration
[here](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Resources/AnnualLandFoodOpeningConfig.json#L570-L614).
No private conditions, realized production, counterparties, future
water or population, or hypothetical simulation query.

* Estimate staffing pressure as a function of size and institutional
  structure using the [scaling law](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/CivicGovernance.cs#L644-L712)
  with neutral alignment friction and no accounting discount. Ignore
  changes of institution within the interval.
* Depreciate standing capital over the announced horizon. Credit at
  most its wear for maintenance and include the estimated new
  construction. Mark missing service and rate records separately.
  Compute the smaller of staffing and civic capital coverage, and
  sanitation capital coverage times the current water ratio.
  Approximate crowding and disease pressure by rescaling lagged
  annual rates with the change in [mitigation](https://github.com/GeeseGaggle-211/Anthropocene/blob/0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2/Assets/_Anthropocene/Simulation/CivicGovernance.cs#L757-L815).
  Bucket the resulting estimates. These are fallible physical hints.
  They assume stable hazards and do not forecast the number of
  survivors or the legal feasibility of the plan.
* Compare the previous service inputs alone and with the ordinary
  native bands against three versions of this projection. **Requested**
  credits all requested work. **Projected** limits each contribution by
  the corresponding public production midpoint. **Shuffled** supplies
  the Projected rows permuted within each opening among proposals
  with the same plan count, keeping the original proposal and
  observations intact. This negative control preserves the multiset
  of forecast values but breaks their link to the proposed work.
  It may map identical forecasts to one another.

All three additions occupy the otherwise inactive forecast inputs of
the same service network. Keep the service features, architecture,
optimizer, width, supervision, initializations and sample order fixed.
Train graph, flat and combined with their absolute and dedicated
opportunity readouts, alongside conditional mean, neighbors, ridge,
interaction ridge and trees. Also use the public hazard estimate alone
in the paired service contrasts. Keep native and the fixed scripts.

### Evaluation

Measure first population selection, weighting once by opening and once
by opening residents. Report the complete proposal set including
moves, and separately the pairs changing staff or maintenance. Compare
the direct population prediction with the sum of predicted births,
negative deaths and net arrivals using the same trained readout. A
common intercept drops out of the ranking. Record realized food and
second population for the chosen order. Measure the error in predicted
*changes* for the paired edits and distinguish absent alternatives,
ties and both directions of material differences. Score the original
first-food preference on the same models separately. The hypothesis
is that service capacity can sharpen a personnel decision even if a
general commodity forecast cannot. These diagnostics cannot select
an encoder, validate a reward or establish transfer to new histories.
