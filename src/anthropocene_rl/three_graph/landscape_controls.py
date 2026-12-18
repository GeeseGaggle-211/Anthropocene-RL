"""Non-neural controls with the same public state, proposals and fit partitions."""

from __future__ import annotations

import torch

from .opportunity_baselines import matrices
from .opportunity_probe import center

# Fixed before fitting, independent of learned yields or the market response.
JOBS = (
    "assign/Farmer/0",
    "assign/Herder/0",
    "assign/Fisher/0",
    "assign/Gatherer/0",
    "assign/Weaver/0",
    "assign/Builder/0",
    "Dispatch/0",
    "Move",
    "NoOp",
    "party/Hunt",
    "party/Move",
    "party/Fish",
    "party/Reintegrate",
    "party/Prospect",
)
QUANTITIES = (
    "village/population",
    "village/deficit",
    "village/agriculture",
    "village/fishing",
    "village/husbandry",
    "herd/count",
    "animal/cattle",
    "fields/productivity",
    "fields/cultivation",
    "water/food",
    "pasture/food",
    "grounds/food",
    "grounds/ocean",
    "grounds/operated",
    "stock/Pots",
    "stock/FarmTools",
    "stock/FishingTools",
    "stock/HerdingTools",
    "stock/PlantFood",
    "technology/Dairying/mastered",
    "technology/Netmaking/mastered",
    "technology/Plough/mastered",
    "technology/FishWeirs/mastered",
    "technology/FoodPreservation/mastered",
    "technology/Sailing/mastered",
)
ACTS = (
    *JOBS,
    "Economy/0",
    "Economy/3",
    "activity/expand/0",
    "livestock/cattle/2",
    "pasture/0",
    "fish/0",
    "fish/1",
    "value/Food/0",
)


def choose(data, names, requested):
    return data[:, [names.index(k) for k in requested if k in names]]


def products(s, a, o, spec):
    measured = choose(s, spec["columns"], QUANTITIES)
    measured = torch.cat([measured, s[:, -1:]], 1)
    u = choose(a, spec["acts"], ACTS)
    return torch.cat([a, u.square(), (measured[o, :, None] * u[:, None, :]).flatten(1)], 1)


def strata(a, spec):
    crew = choose(a, spec["acts"], JOBS)
    intensity, role = crew.max(1)
    return 5 * role + (intensity * 4).long().clamp(0, 4)


def fit_ridge(x, y, o):
    # Remove each intercept by within-state differencing. A state feature
    # independent of the request cancels exactly and needs no column.
    n = int(o.max()) + 1
    x = center(x, o, n).double()
    sd = x.std(0).clamp_min(0.05)
    z = x / sd
    w = 1 / torch.bincount(o)[o, None].double()
    beta = torch.linalg.solve(
        z.T @ (z * w) + 0.1 * torch.eye(z.size(1), dtype=z.dtype), z.T @ (y.double() * w)
    )
    return (beta / sd[:, None]).float()


class Controls:
    def __init__(self, batches, spec, trees=True):
        self.spec = spec
        self.train = s, a, o = matrices(b for b, _ in batches)
        y = self.y = center(torch.cat([y for _, y in batches]), o, len(s))
        bins = strata(a, spec)
        count = 5 * len(JOBS)
        n = torch.bincount(bins, minlength=count)
        self.means = y.new_zeros((count, y.size(1))).index_add_(0, bins, y) / n[:, None].clamp_min(
            1
        )
        self.ridge = fit_ridge(a, y, o)
        self.cross = fit_ridge(products(s, a, o, spec), y, o)
        self.forest = None
        if trees:
            from sklearn.ensemble import ExtraTreesRegressor

            self.forest = ExtraTreesRegressor(
                n_estimators=48, min_samples_leaf=8, max_features=0.35, random_state=73, n_jobs=1
            )
            self.scale = y.std(0).clamp_min(0.01)
            self.forest.fit(
                torch.cat([s[o], a], 1).numpy(),
                (y / self.scale).numpy(),
                sample_weight=(1 / torch.bincount(o)[o]).numpy(),
            )

    def nearest(self, t, b, p):
        # Average among the k closest villages, giving each one vote.
        s, a, o = self.train
        sd = s.std(0, correction=int(len(s) > 1)).clamp_min(0.15)
        ad = a.std(0, correction=int(len(a) > 1)).clamp_min(0.15)
        neighbors = torch.cdist(t / sd, s / sd).topk(min(8, len(s)), largest=False).indices
        ends = torch.bincount(o).cumsum(0)
        starts = ends - torch.bincount(o)
        choices = []
        for group, x in zip(neighbors, b.split(torch.bincount(p).tolist()), strict=True):
            eligible = [a[starts[h] : ends[h]] for h in group]
            distances = torch.cdist(x / ad, torch.cat(eligible) / ad)
            pieces = distances.split([len(xx) for xx in eligible], 1)
            selected = [dist.argmin(1) + starts[h] for dist, h in zip(pieces, group, strict=True)]
            choices.append(self.y[torch.stack(selected)].mean(0))
        return torch.cat(choices)

    def predict(self, batches):
        s, a, o = matrices(batches)
        guesses = dict(
            mean=self.means[strata(a, self.spec)],
            nearest=self.nearest(s, a, o),
            ridge=a @ self.ridge,
            interaction=products(s, a, o, self.spec) @ self.cross,
        )
        if self.forest is not None:
            x = torch.cat([s[o], a], 1)
            guesses["trees"] = torch.from_numpy(self.forest.predict(x.numpy())).float() * self.scale
        return guesses
