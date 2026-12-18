"""Public non-neural controls for variable-sized action menus."""

from __future__ import annotations

import torch

from . import opportunity_data as d
from .opportunity_probe import center


def matrices(batches):
    state, action, owner = [], [], []
    count = 0
    for b in batches:
        state.append(torch.cat([b.state, b.common], 1))
        action.append(b.x)
        owner.append(b.owner + count)
        count += len(b.state)
    return torch.cat(state), torch.cat(action), torch.cat(owner)


def strata(s, a, o, names):
    market = s[:, len(names) : len(names) + len(d.GOODS)].argmax(1)[o]
    role = a[:, [d.ACTION_NAMES.index(k) for k in d.FOOD_JOBS]].argmax(1)
    price = a[:, d.ACTION_NAMES.index("bid")] * 4
    level = (price > 0).long() + (price > 1.5).long() + (price > 3).long()
    return (market * 4 + role) * 4 + level


def nearest(train, query, floor=0.15, *, allow_unseen=False):
    # Find public neighbors in the same market before matching the actual
    # intervention. Never refer to a grid index or fitted outcome for matching.
    s, a, o, y, names = train
    t, b, p = query
    j = len(names)
    sg = s[:, j : j + len(d.GOODS)].argmax(1)
    tg = t[:, j : j + len(d.GOODS)].argmax(1)
    dev = s.std(0).clamp_min(floor)
    distance = torch.cdist(t / dev, s / dev)
    matched = tg[:, None] == sg[None, :]
    if allow_unseen:
        # On entirely new commodities retain the market indicators in
        # the distance, but allow all previously observed trading partners.
        matched = matched | ~matched.any(1, keepdim=True)
    distance[~matched] = torch.inf
    k = min(8, int(matched.sum(1).amin()))
    if not k:
        raise ValueError("no comparable training market")
    ix = distance.topk(k, largest=False).indices
    ends = torch.bincount(o).cumsum(0)
    starts = ends - torch.bincount(o)
    result = []
    for i, actions in enumerate(b.split(torch.bincount(p).tolist())):
        available = [a[starts[h] : ends[h]] for h in ix[i]]
        scores = torch.cdist(actions, torch.cat(available))
        best = [
            w.argmin(1) + starts[h]
            for h, w in zip(ix[i], scores.split([len(z) for z in available], 1), strict=True)
        ]
        result.append(y[torch.stack(best)].mean(0))
    return torch.cat(result)


def extras(s, a, o, names):
    # Pre-specified, observable interaction terms. No calibrated native yields.
    def A(key):
        return a[:, d.ACTION_NAMES.index(key)]

    def S(key):
        return s[o, names.index(key)] if key in names else s.new_zeros(len(o))

    def physical(key):
        v = S(key)
        return v.sign() * v.abs().expm1()

    workers = [A(f"assign/{job}:1") for job in d.FOOD_JOBS]
    farmer, herder, fisher, gatherer = workers
    days = s[o, len(names) + len(d.GOODS) + 1]
    harvest = fisher * A("harvest")
    animals = physical("herd/count") / 100
    need = physical("village/population") / 100
    wood = physical("stock/Wood") / 100
    price = A("bid")
    fish = physical("water/food") / 4
    effort = farmer - A("expand") * 0.5
    fields = S("fields/productivity")
    terms = [
        effort,
        harvest,
        animals,
        need,
        fish,
        wood,
        price.square(),
        price.sqrt(),
        (price > 0).float(),
        (price == 0).float(),
        (wood - A("reserve") * 0.4).relu(),
        (animals - A("cull") * 0.8).relu() * (A("cull") > 0),
        torch.minimum(herder * 2, animals),
        torch.minimum(harvest, fish),
        torch.minimum(effort, fields),
        torch.minimum(gatherer, A("idle") * 0.5),
    ]
    terms.extend(
        (a[:, d.ACTION_NAMES.index("value/" + key + ":1")] * price)
        for key in d.GOODS
        if key != "Wood"
    )
    for u in [
        *workers,
        harvest,
        effort,
        A("away"),
        A("traction"),
        A("expand"),
        A("buy"),
        A("sell"),
        A("cull"),
    ]:
        terms.extend([u * days, u.square(), u * need, u * animals, u * fish, u * fields])
    for u in [farmer, herder, harvest, effort, A("traction")]:
        for k in (
            "stock/FarmTools",
            "stock/HerdingTools",
            "stock/FishingTools",
            "animal/cattle",
            "herd/nutrition",
            "fields/cultivation",
            "fields/biomass",
            "pasture/productivity",
            "grounds/operated",
            "technology/Netmaking/mastered",
            "technology/Dairying/mastered",
            "technology/Plough/mastered",
        ):
            terms.extend([u * S(k), u * days * S(k)])
    for z in [
        wood,
        A("reserve"),
        *(s[o, i] for i in range(-8, 0)),
        S("stock/Cloth"),
        S("stock/PlantFood"),
    ]:
        terms.extend([z * price, z * (price > 0), z * price.square()])
    return torch.stack(terms, 1)


def design(data, names, interactions):
    s, a, o = data
    pieces = [s[o], a]
    if interactions:
        pieces.append(extras(s, a, o, names))
    return torch.cat(pieces, 1)


class Controls:
    def __init__(self, inputs, targets, columns, *, trees=True):
        self.names = columns
        self.data = inputs
        s, a, o = self.data
        y = self.y = targets
        bins = strata(s, a, o, columns)
        count = len(d.GOODS) * 16
        total = y.new_zeros((count, y.size(1))).index_add_(0, bins, y)
        n = torch.bincount(bins, minlength=count)[:, None]
        self.means = torch.where(n > 0, total / n.clamp_min(1), y.mean(0))
        self.ridge = {}
        for key, add in (("ridge", False), ("interaction", True)):
            x = design(self.data, columns, add)
            m, sd = x.mean(0), x.std(0).clamp_min(0.05)
            z = ((x - m) / sd).double()
            values = y.double()
            # The slope fit gives each decision equal total weight, after
            # centering and scaling over proposals. Refit the intercept
            # separately. With ragged menus this differs from a joint solve.
            w = 1 / torch.bincount(o)[o, None].double()
            beta = torch.linalg.solve(
                z.T @ (z * w) + torch.eye(x.size(1), dtype=torch.double) * 0.1,
                z.T @ ((values - values.mean(0)) * w),
            )
            intercept = (w * (values - z @ beta)).sum(0) / w.sum()
            self.ridge[key] = (m, sd, beta.float(), intercept.float())
        self.forest = None
        if trees:
            from sklearn.ensemble import ExtraTreesRegressor

            x = design(self.data, columns, False)
            delta = center(y, o, len(s))
            self.scale = delta.std(0).clamp_min(0.01)
            self.forest = ExtraTreesRegressor(
                n_estimators=48, min_samples_leaf=8, max_features=0.35, n_jobs=1, random_state=73
            )
            self.forest.fit(
                x.numpy(),
                (delta / self.scale).numpy(),
                sample_weight=(1 / torch.bincount(o)[o]).numpy(),
            )

    def predict(self, batches, only=None, *, allow_unseen=False):
        test = matrices(batches)
        out = {}
        if only in (None, "mean"):
            out["mean"] = self.means[strata(*test, self.names)]
        if only in (None, "nearest"):
            out["nearest"] = nearest(
                (*self.data, self.y, self.names), test, allow_unseen=allow_unseen
            )
        for key, (m, sd, beta, intercept) in self.ridge.items():
            if only not in (None, key):
                continue
            x = design(test, self.names, key == "interaction")
            out[key] = (x - m) / sd @ beta + intercept
        if self.forest is not None and only in (None, "trees"):
            x = design(test, self.names, False)
            out["trees"] = torch.from_numpy(self.forest.predict(x.numpy())).float() * self.scale
        return out
