"""Small conditional predictors with and without role-specific public work links."""

from __future__ import annotations

import numpy as np
import torch

from . import work_order_probe as q


def regressors(raw):
    n = len(raw["names"])
    k = raw["truth"].shape[1]
    size = torch.tensor(raw["sizes"])
    ids = torch.repeat_interleave(torch.arange(len(size)), size)
    links = torch.from_numpy(raw["links"])
    grouped = (q.total(links, ids, len(size)) / size[:, None, None])[ids]
    people = torch.from_numpy(raw["people"])
    role = people[:, 7 : 7 + n]
    state = torch.from_numpy(raw["local"])
    together = (state[:, :, None] * role[:, None, :]).flatten(1)
    known = torch.cat([people, state], 1)[:, None].expand(-1, k, -1)
    controls = torch.cat([known, torch.from_numpy(raw["action"])], -1)
    outcomes = torch.from_numpy(raw["truth"])
    effects = q.center(outcomes, ids, size)
    return dict(
        y=effects,
        role=role,
        state=together[:, None].expand(-1, k, -1),
        base=controls,
        averaged=grouped,
        local=links,
        weight=1 / (size[ids, None].expand(-1, k).float() * k),
        groups=size,
        index=ids,
    )


def predictors(a, b, *, variants=("averaged", "local")):
    from sklearn.ensemble import ExtraTreesRegressor

    y = a["y"].flatten(0, 1)
    w = a["weight"].flatten()
    out = {"zero": np.zeros_like(b["y"].numpy())}
    role = a["role"]
    total_weight = a["weight"].sum(1)
    denom = (role.T @ total_weight).clamp_min(1e-8)
    means = (role.T @ (a["y"].mean(1) * total_weight[:, None])) / denom[:, None]
    out["role"] = (b["role"] @ means)[:, None].expand_as(b["y"]).numpy()
    scale = y.std(0, correction=0).clamp_min(0.005)
    for variant in variants:

        def vector(x, variant=variant):
            return torch.cat([x["base"], x[variant]], 2).flatten(0, 1)

        views = vector(a), vector(b)
        useful = views[0].abs().amax(0) > 0
        x, held = [v[:, useful].contiguous() for v in views]
        trees = ExtraTreesRegressor(
            n_estimators=48, min_samples_leaf=8, max_features=0.35, random_state=73, n_jobs=1
        )
        trees.fit(x.numpy(), (y / scale).numpy(), sample_weight=w.numpy())
        z = torch.from_numpy(trees.predict(held.numpy())).float() * scale
        out["trees_" + variant] = z.reshape_as(b["y"]).numpy()
        train, test = [
            torch.cat([measurements, data["state"].flatten(0, 1)], 1)
            for measurements, data in zip((x, held), (a, b), strict=True)
        ]
        sd = train.std(0, correction=0).clamp_min(0.05)
        scaled = (train / sd).double()
        beta = torch.linalg.solve(
            scaled.T @ (scaled * w[:, None]) + 0.1 * torch.eye(scaled.size(1), dtype=torch.double),
            scaled.T @ (y.double() * w[:, None]),
        )
        out["ridge_" + variant] = ((test / sd) @ beta.float()).reshape_as(b["y"]).numpy()
    return out


def controls(train, held):
    result = predictors(regressors(train), regressors(held))
    result["workload"] = np.broadcast_to(held["rule"][:, :, None], held["truth"].shape)
    return result
