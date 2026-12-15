# Can past delivery distinguish a good exchange from a bad one?

## Motivation and protocol before collection

The [original eight-publication experiment](THREE_GRAPH_SUPPLIER_MEMORY.md)
left 85 of 88 strictly conflicting work and bid decisions with exactly
the same available histories. That design has little power to diagnose
memory. Test whether an early exchange that actually clears can make
later bid choices identifiable. Keep supplier terms hidden.

Use a new deterministic draw sequence with the same counts, held
industries, technologies, economic starts, two suppliers' strategies
and change dates. Generate the **same** inspection openings, schedules,
work assignments and exploration keys twice. In the active trajectory
the Elder tests an open bid. On the quiet trajectory it abstains.
At each publication in both trajectories it still has the same eight
work families, the three prices for each and the native alternative
for measurement. Resolve every order through the unchanged two-turn
engine. The continuing path takes the prespecified decision. Receipts
come from actual exchanges. No world resets between dates, replacement
stock, free observations, hidden-price labels at inference or
forecast-dependent exploration.

Give the buyer 240 additional wood at initialization and offer at most
eight units above a reserve based on its current stock at each open
quote. Check actual payments. The low quote is .20–.35, the high
quote 3.2–4.1. The partner asks .45–.70 or 1.55–1.95. These values
span the 1.33 wood per import threshold of the existing exchange
diagnostic. Earlier shipping, scarcity and native regularization of
the proposed curves can affect actual ratios. Use the realized
receipts to establish whether this creates informative decisions.
On half the starts pause active bids at publications 3–4 and 6–7
(one-based). Report the eighth publication separately. Some starts
change during a pause. Keep them and the cases without any exchange.
The probes do not condition on the hidden terms or change date.

Fit the same three encoders and controls on the active 73 and 79
sequences. Compare current, two-record and recurrent views, including
same-weight resets. Use the same weights on active and quiet 83
trajectories. Record loss against the three realized quotes for each
work choice, the fraction requiring a different quote between
supplier paths after ties, differences in complete public histories,
only old versus recent receipt differences and whether *both* bids
are optimal on those conflicting jobs. Track imports, payments,
coverage, closed bids, cumulative exchange and the cost of obtaining
evidence. Better ranking alone cannot pay for costly probing.
These are exogenous histories, with potentially different subsequent
inventories. No causal memory claim from an active versus quiet
comparison alone. No change to gameplay or the training reward.
