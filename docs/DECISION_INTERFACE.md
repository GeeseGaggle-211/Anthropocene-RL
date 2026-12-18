# Common simulator decision interface · Python reference client

[Client](../src/anthropocene_rl/decision_interface/client.py) · [Records](../src/anthropocene_rl/decision_interface/observation.py) · [Actions](../src/anthropocene_rl/decision_interface/actions.py) · [Tests](../tests/test_decision_interface.py)

The package `anthropocene_rl.decision_interface` talks to Anthropocene's .NET 8 `Tools/DecisionHost`. It uses the Python standard library and runs without a neural model. It has its own version handshake (host 1, observation 1.0). Use a matching simulator checkout containing the host and `ElderObservation`. The legacy Model9 bridge, Elder v2 manifest, normalized tensors and policy checkpoints remain separate.

## Verify a paired checkout

From the learner repository, with the simulator in a sibling directory named `Anthropocene` and pytest installed, run the following.

```sh
dotnet build ../Anthropocene/Tools/DecisionHost/DecisionHost.csproj -c Release
export ANTHROPOCENE_DECISION_HOST="$PWD/../Anthropocene/Tools/DecisionHost/bin/Release/net8.0/DecisionHost.dll"
export PYTHONPATH="$PWD/src"
python -m pytest -ra tests/test_decision_interface.py
```

Set `ANTHROPOCENE_DOTNET` if the runtime is outside PATH. Without the DLL variable only the pure Python tests run. Requiring the native tests in a release gate means checking for skips too. Record both revisions and `client.build` for any dataset. The client rejects confirmation seeds 3000–3059 on reset.

## Observe, propose, resolve and compare

This example uses the host's synthetic one-village fixture for an agency check. The public estimate reports food in bands. The committed receipt gives the actual production. Both branches start with the same pre-decision state and workforce.

```python
import os
from anthropocene_rl.decision_interface import DecisionClient, EntityKind, Relation, production_plan

command = [os.getenv("ANTHROPOCENE_DOTNET", "dotnet"), os.environ["ANTHROPOCENE_DECISION_HOST"]]
with DecisionClient(command) as client:
    root = client.reset(11, "fixture")
    view = client.observe(root, 0)
    tokens = view.tokens()
    graph = view.graph()
    home = next(iter(graph.nodes[EntityKind.SETTLEMENT]))
    site = next(e.target for e in view.edges if e.source == home and e.kind == Relation.AT)
    canal = min(
        (c for c in view.candidates if c.subject == home
         and c.family == "CanalConstruction" and c.target == site),
        key=lambda c: len(c.route),
    )
    staff = {"Farmer": 90, "Builder": 10}
    plan = production_plan(view, home, staff, [(canal, 1)])
    outlook = client.project(root, 0, plan)
    assert outlook["Food"].shortfall.high == 0
    anchor = client.capture(root)
    funded = client.step(root, "build", plans={0: [plan]})
    print(funded.receipts[0][0]["Work"])
    branch = client.restore(anchor)
    hold = production_plan(view, home, staff, [])
    deferred = client.step(branch, "hold", plans={0: [hold]})
    client.drop(anchor)
```

An outlook is an owner estimate. It cannot predict rival decisions, validate a route or promise delivery. In particular, treat totals and service views separately from the underlying stocks. A proposal with a valid public address may encounter physical limits at execution.

## Adapter boundaries

* Pass only `view`, the owner's proposal evidence, its allowed receipts and its own memory to the actor. The client, joint submission, root, all owner keys, histories, snapshots and critic responses belong to a **trusted coordinator**. Anyone holding the client can query multiple players. The local process is unsuited to untrusted remote actors. Use `privileged=True` only for the coordinator that needs `critic`, `history`, `save` or `load`. The public decoder rejects a private envelope. The simulator remains responsible for the visibility of individual quantities.
* A view owns sparse keyed entities, typed edges and candidates. `entity.feature(name, unit)` yields a value and presence bit. Missing and observed zero remain distinct. Keep actual calendar fields alongside either adapter. Tokens use local indices strictly for endpoint and route gathers. Graphs group by node kind and directed source-kind, relation, target-kind. The same ordered path and candidate fields disambiguate choices in both. Routing addresses and storage positions are excluded from learned features. Fitted normalization, vocabulary migration and sequence encoders are caller responsibilities.
* `apportion` accepts a binary64 simplex keyed by stable nonnegative profession codes from the caller's registry. Normalize lower-precision samples first. It uses exact rational quotas, honors minima and maxima, breaks ties by code and sends residual seats only to the named free role. Native validation receives **integer assignments**. Save the original support, shares, rounding rule and semantic code map with the policy sample.
* `production_plan` covers workforce, idle reservations, ordered production and capital jobs. A canal candidate's first route key is the intake. Remaining keys are construction hops. The helper sends empty extraction and fishing lists, explicitly resting these activities even with assigned workers. To request them, set `plan["Grounds"]` to rows with `Tile, ToolRank, Effort, HarvestFraction` and `plan["Extraction"]` to rows with `Material, Role, Source, Tile, WorkerYears`. Fill any labor reservations and policy settings under `Intent` before submitting. Omitted native fields can have distinct defaults. Use the simulator's `ElderPlan` and `EconomicIntent` DTOs for the full wire vocabulary. Native feasibility remains authoritative.
* Call `step` once with all owners at the same boundary. `orders` and `plans` map player numbers to lists of native PascalCase command objects. `hunts` maps hunter IDs to modes. `native` lists owners delegated to native AI. One controller per owner is required. The result separates the submitted joint bytes from manual owners' production, order, hunt and fishing receipts. Reobserve after commit for subsequent state. Use `duration / root.days_per_year` for physical elapsed years. A `DecisionError` indicates a rejected command or protocol failure. Never turn a transport error into a training reward.
* Use separate immutable `Memory(owner, stream, model, state_bytes)` records for actor, each critic and any entity memory. Include model and normalization identity and event cursor in the application snapshot. Pass provisional replacements via `updates` only at commit. Unchanged streams persist for active owners. New owners start empty, and owners absent from the next roster lose their live entries. The caller manages finer-grained dormancy, entity retirement and explicitly permitted inheritance. Querying observations, estimates or values leaves memory unchanged.
* `capture` and repeated `restore` support serial forks. Each restore issues a fresh frame and invalidates the previous live frame. Session handles expire on drop or process exit. A privileged checkpoint combines same-build native state and separate immutable memory. No learner state enters simulator save bytes. The host caches the most recent success for an identical request and nonce, and the client rejects conflicting memory on that retry. Persist branch journals, continuation policy, sampler state and the exact `Transition.submitted` bytes externally for durable replay.
* `Draw`, `Attempt` and `path_log_ratio` record stochastic paths for a caller-defined public retry protocol. Use distinct semantic slots and supply conditional log probabilities in the original measure. Include rejected draws once. Omit inactive heads and deterministic repairs. Represent deterministic fallback as a final accepted attempt with zero new draws. The helper computes a composite path log ratio, without clipping or training. The client never retries an economic decision automatically. Search-selected actions have no on-policy likelihood by default.

This synchronous JSON-lines reference favors inspectable parity. One process owns one active world. It provides no cross-world batching, shared memory transport, model training, performance guarantee or automatic curriculum admission.

## Compare interventions over physical years

[`compare_years`](../src/anthropocene_rl/decision_interface/replay.py) captures once, restores the same parent for each named alternative and runs the entire world forward under its continuation. Each callback is a **trusted coordinator** over per-owner observations. Keep actor inputs isolated inside that coordinator. Use pure callbacks or independent branch-local memory and keyed sampler streams. Reusing a stateful policy object can contaminate the next branch. The optional sink sees each transition before the next step, so trajectories need not accumulate in RAM.

Using the same fixture and `command` as above, change only the initial canal order. Allow native policy to decide all subsequent turns, including later construction on either branch.

```python
from anthropocene_rl.decision_interface import compare_years

def intervention(build):
    def decide(step, boundary, views):
        if step:
            return {"native": boundary.players}
        view = views[0]
        home = next(iter(view.graph().nodes[EntityKind.SETTLEMENT]))
        site = next(e.target for e in view.edges if e.source == home and e.kind == Relation.AT)
        route = min(
            (c for c in view.candidates if c.subject == home
             and c.family == "CanalConstruction" and c.target == site),
            key=lambda c: len(c.route),
        )
        jobs = [(route, 1)] if build else []
        return {"plans": {0: [production_plan(view, home, {"Farmer": 90, "Builder": 10}, jobs)]}}
    return decide

with DecisionClient(command) as client:
    root = client.reset(11, "fixture")

    def inspect(label, index, before, transition):
        if index in (0, 29) and 0 in transition.after.players:
            view = client.observe(transition.after, 0)
            print(label, index, [node.feature("soil", "ratio") for node in view.entities.values()
                                 if node.kind == EntityKind.FIELD])

    parent, windows = compare_years(
        client, root, {"build": intervention(True), "hold": intervention(False)},
        years=600, max_steps=40, sink=inspect,
    )
    print(windows)
```

Use the returned fresh parent as the next live root. If a branch fails and the parent can be restored, `ReplayError.parent` holds that root. Discard partial comparisons on error. A world without live owners ends early. Optional `focus` also ends the window when that player leaves the active roster. This endpoint does not evaluate the whole descendant lineage. A step budget or time horizon with survivors is a truncation. A window finishes on a real turn boundary, so inspect elapsed years and overrun before comparing windows. The helper never interpolates a partial turn or supplies a terminal reward.

See [Three-Graph Elder](THREE_GRAPH_ELDER.md) for the optional recurrent graph actor, public observation 1.1 and CPU diagnostic.
