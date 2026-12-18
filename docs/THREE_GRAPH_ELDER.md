# Three-Graph Elder engineering preview

This is the direct-control implementation of the [December 2026 Three-Graph Elder design](https://docs.google.com/document/d/1QsAuSzetPFSZBFLgVx0FdfuFrYN9ro7KkARkfy9jfkY/edit). It is opt-in. The paired [simulator PR #70](https://github.com/GeeseGaggle-211/Anthropocene/pull/70) at `0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2` extends [Direct Elder](DECISION_INTERFACE.md). Public schemas 1.0 and 1.1 decode. Use 1.1 for price terms, directed movement attributes and the matching private history extensions.

**No release gate has been cleared.** The production policy heads remain untrained. The first experiment below tested the public encoder and two prediction tasks. The [economic pretraining results](THREE_GRAPH_RESULTS.md) cover separate supervised proposal heads, opportunity costs, trade, technology, generated worlds and actual native outcomes.

The [state prediction study](THREE_GRAPH_TRANSITION_RESULTS.md) compares public order-conditioned forecasts from a semantic transformer, the Elder's graph attention, flat and combined networks and simpler controls. The [protocol](THREE_GRAPH_STATE_PREDICTION.md) explains why the diagnostic transformer and fixed proposal selectors use the same simulator build as the graph encoder.

## Running the checks

Build `Tools/DecisionHost` in Release with .NET 8. Set `ANTHROPOCENE_DECISION_HOST` to the full DLL path with dotnet on PATH. Use this repository's training and development dependencies. Python 3.12 and Torch 2.14.1+cpu were used locally.

```sh
export PYTHONPATH=src
export OMP_NUM_THREADS=2
python -m pytest tests/test_three_graph.py tests/test_decision_interface.py
python -m anthropocene_rl.three_graph.benchmark "$ANTHROPOCENE_DECISION_HOST"
```

The two test files passed 27 checks with the host. These include permutation, sparse separation of observers, missing markets, wrong-vocabulary rejection, actor-only export, rescoring under the same masks, clock handling, neutral fission accounting, branch replay, actual workforce effects and a canal intervention. The canal test injects logits, holds the workforce fixed, requests a particular visible route in one branch and observes positive production only there. The actor has no native shortage gate and no automatic workforce compiler.

### One joint turn

```python
import os
from anthropocene_rl.decision_interface import DecisionClient
from anthropocene_rl.three_graph.graph import Registry
from anthropocene_rl.three_graph.model import Elder
from anthropocene_rl.three_graph.runtime import freeze, commit

with DecisionClient(["dotnet", os.environ["ANTHROPOCENE_DECISION_HOST"]]) as client:
    root = client.reset(11, "fixture")
    vocab = Registry.fit([client.observe(root, 0)])  # use a frozen training registry in experiments
    policy = Elder(vocab).eval()
    decision = freeze(client, root, policy, "untrained-test", {0: (0.5, 0.5)})
    a, b = decision.propose(b"a"), decision.propose(b"b")
    transition, requests = commit(client, root, decision, b"a", "first")
    print(transition.after.turn, transition.receipts[0])
```

`freeze` is trusted coordination. Pass only permitted observations into the actor. The caller owns version and sampling keys. Derive keys by world and policy stream, reuse the same key on matched branches and vary it across independent draws. The host covers owners omitted from the example's preference map with its native controller. All owners resolve together. Store the returned boundary, including its new memory, before snapshotting. Frozen proposals are specific to one live frame. A restore needs a fresh freeze from its pre-observation memory.

## Implementation map

| Path under [three_graph](../src/anthropocene_rl/three_graph) | Responsibility |
|---|---|
| [graph.py](../src/anthropocene_rl/three_graph/graph.py) | Disconnected public batches with typed measurements and units, separate forward/reverse relations, ordered routes, within-domain and bridge edges. Routing keys stay in sidecars. Unknown semantics use row zero. Fit names on training data including relevant requests and prior receipts and freeze for comparison. |
| [model.py](../src/anthropocene_rl/three_graph/model.py) | Two sparse attention blocks per domain, 4 × 32 heads, relation-local softmax, counts and gated messages, cross-domain attention before and after a 256-unit GRU, local refinement, personality FiLM and shared candidate heads. The optional bridge switch is a diagnostic. Actor state dictionaries omit critics and predictive heads. |
| [decode.py](../src/anthropocene_rl/three_graph/decode.py) and [sampling.py](../src/anthropocene_rl/three_graph/sampling.py) | Conditional mode, target, staffing, quantity, ranked work, extraction, fishing, exchange and policy requests. Store the complete active path. Mode logits use log-mean-exp over destinations. Crew/count transforms are deterministic given latent draws. Re-score latents with the same ordered support for PPO. Forced singletons and deterministic rounding contribute no extra density. |
| [runtime.py](../src/anthropocene_rl/three_graph/runtime.py) | Immutable proposals, owner memory through the snapshot API, prior work requests and capped/realized output alongside native flows. Only the selected turn updates memory. No retry. |
| [critic.py](../src/anthropocene_rl/three_graph/critic.py) | Separate predecision aggregate projection, four recurrent component pathways, V/Q heads and matched return loss. Encode `requested_view` through an independent encoder with the critic's frozen vocabulary. Fit its vocabulary on public request structures. Candidate queries reuse cached private context. |
| [returns.py](../src/anthropocene_rl/three_graph/returns.py) | Lineage evaluation, inherited r5 personality with keyed Dirichlet drift, physical discount and trace, and a joint clipped surrogate. These are loss primitives. No PPO runner or policy update is enabled. |

### Authority and accounting

* Every active manual economy needs an explicit plan. Keeping staff copies eligible standing assignments and puts residual people into gathering. A fresh assignment uses Gaussian log ratios with Gatherer as reference and deterministic integer apportionment. The agent can reserve idle labor, allocate expansion and extraction and request ranked construction including irrigation. Work expires. A movement or dispatch order occupies the ordinary slot. Order and policy legality remain native.
* The actor can publish exponential valuations. The two clothing substitutes share a price. Existing own schedules, contact history and actual trade flows form the exchange view. There is no authority to compel a bilateral transaction. A submitted price first affects the next handshake.
* `Lineage.start` binds a founding society to its opening owner. Call `close` with the matching privileged opening and closed history. Count native person-years once, and take the exposure-weighted mean of reported QoL times interval years. Reported QoL approximates experienced welfare. Enroll daughters after the founding interval, using the parent's fixed preference and the r5 daughter drift. A new player starts with zero neural state. Supply the resulting preferences to the coordinator. Keep the founder's evaluation separate from independent local decisions. Never sum overlapping lineage scores.
* No private ordering, stage, fingerprint, ID embedding or candidate outcome enters the actor. Contact and active valuation links have scope limited to the owner's view. A missing rival quote stays unknown. A public host session is a trusted local process and provides no security isolation between mutually untrusted clients.

## Small CPU diagnostic

Reproduction, when authorized, uses a bounded supervised fit and writes a fresh file.

```sh
python -m anthropocene_rl.three_graph.probe "$ANTHROPOCENE_DECISION_HOST" --output public-diagnostic.pt
```

[bank.py](../src/anthropocene_rl/three_graph/bank.py) uses four-player generated opening worlds. Worlds 11 and 17 supply 32 training roots. World 23 supplies 16 validation roots. All related forks stay together. Each root has three native continuations for one decision with all residents assigned to gathering and zero, half (rounded down), or all residents idle. Native peers share the opening state. Only roots with observable outcomes in all three branches enter this diagnostic. These are correlated samples from three worlds, with one validation world. This design cannot estimate extinction risk or long-run returns.

[probe.py](../src/anthropocene_rl/three_graph/probe.py) uses one optimizer seed (11), 32 channels, 64 hidden units, minibatches of four roots, 24 masked updates then 48 paired updates. The forecast head receives the active share. The comparison head shares the encoder and receives no current share. Training fits scale and the simple rate on training roots only. Each root starts with zero hidden state. All legal candidates remain in its observation. There is no temporal transfer or policy supervision here.

| Validation measurement, lower MAE is better | Graph | Baselines |
|---|---:|---|
| Masked visible tile food band, 352 tile observations | 0.414 | Training median 0.352 |
| Gross food produced per opening resident, 48 outcomes | 21.006 | Action-blind 49.457, fitted active-worker rate 0.137 |
| Same food metric where a previous receipt exists, 15 roots | 21.064 | Previous production divided by current population 75.209 |
| Full activity minus complete idleness, per resident | 48.584 | Blind 143.860, fitted active-worker rate 0.320 |

[Raw metrics](../evidence/three-graph-elder/public-probe.json). An initial reporting attempt encountered a missing previous receipt. Persistence now uses only comparable roots and reports coverage. The repeated fit used the identical seed and schedule. The public checkpoint was reloaded against the final simulator and reproduced MAE 21.006275. The local artifact includes zero-initialized conditional policy offsets added after the fit. No policy was optimized or selected. The binary is excluded from Git.

The model responds to the request. Production in this narrow slice is nearly linear in available workers. The fitted rate explains it much better. This is gross production, including other income and potential overflow. The masked tile task also missed its baseline. Keep G1 and G2 open. A useful next experiment would stratify by visibly constrained harvest, equipment, blocked investments and opportunity costs, measure improvement over native public forecasts, and reserve new worlds before fitting. No result here ranks architectures.

### Scale and unresolved work

Two CPU threads, full default actor, 3,295,419 parameters for the fixture vocabulary. Each independent copy contains 98 nodes, 203 directed native edges and 146 candidates. Batch cap 32, one warm-up batch, one measured pass per size.

| Repeated views | Pack seconds | Encode and score seconds |
|---:|---:|---:|
| 100 | 0.173 | 0.416 |
| 600 | 1.096 | 2.154 |
| 1,000 | 2.007 | 4.066 |

These measurements exclude native stepping, transport, conditional sampling and training. They do not measure a thousand interacting villages. Projecting edge attributes and per-relation messages costs up to O((N + E + C + H) d²) with N nodes, E stored edges, C candidates and H route hops. Feature pooling adds O(Fd) for F present measurements. Attention storage follows materialized edges. The Python decoder sorts candidate supports and rescans remaining options per rank. Sampling can synchronize with the device. Benchmark these costs before GPU rollout.

The implementation uses one stream per controlled player, including its parties. Separate camp-local recurrence within a multi-camp owner, full history for every failed action, strategic destination persistence, private graph critics, full price curves, long-horizon critic calibration, production rollout and deployment verification remain open. Dormant memory is retained by the client while the owner remains on the roster. The actor checkpoint is a Torch state bundle. No ONNX or cross-runtime parity is claimed.

### Parallel r6 work

[Simulator #69](https://github.com/GeeseGaggle-211/Anthropocene/pull/69) at `36f799d` describes a separate Contract 14, SaveCodec 16 and privileged v2 path including Sailing and Food Preservation. [Learner #15](https://github.com/GeeseGaggle-211/Anthropocene-RL/pull/15) at `9afe86b` describes Option C1 with episodic transformer memory. The [coastal test](THREE_GRAPH_LANDSCAPE.md#separate-coastal-study) exercises those simulator mechanics in isolation. The learner architectures have yet to be compared on common gameplay content, views, authority, masks, objectives, timebase and continuation budgets. Do not load saves, action tensors or checkpoints across engines without an explicit translation and parity tests.

The [construction competition probe](THREE_GRAPH_CAPITAL_PROBE.md) follows up on the initial food diagnostic with matched labor, material and tool constraints.

The [recipe transfer and sparse union probe](THREE_GRAPH_DEPENDENCY_PROBE.md) compares the graph-only, flat and combined forecasts on unseen recipe pairs, substitutions and larger action sets.

The [farming and herding probe](THREE_GRAPH_FARM_HERD.md) measures the opportunity cost of reallocating workers over 30 years and tests when two public views conceal opposite choices.

## Pretraining beyond imitation

These are separate local diagnostics with frozen evaluation weights. No diagnostic updates the
production actor. Each link includes native receipts or held outcomes and replay instructions.

* [Full workforce](THREE_GRAPH_WORKFORCE.md) compares imitated orders, physical forecasts
  and live performance over three decisions.
* [Civic strategies](THREE_GRAPH_CIVIC.md) tests state changes, inverse action retrieval and
  two attempts at a target under withheld institutional and labor combinations.
* [Trade heads](THREE_GRAPH_TRADE.md) crosses civic strategies with actual bilateral exchange,
  including hidden partner inventory, learned reserve floors and fresh native execution.
* [Competing markets](THREE_GRAPH_MARKET.md) tests domestic production against
  exports, retrains forecasts on model-generated offers, and measures what paired
  action supervision adds to a single observed settlement.
* [Trading history](THREE_GRAPH_HISTORY.md) measures adaptation to supplier
  switches, timber for food and cloth, and the opportunity cost of assigning
  workers to cultivation, herding or fishing.
