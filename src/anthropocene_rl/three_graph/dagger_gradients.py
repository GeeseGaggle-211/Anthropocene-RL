"""Training-only local sensitivity of forecasts and teacher losses at a common parent."""

from __future__ import annotations

import numpy as np
import torch

from . import dagger_fit as fit

d = fit.d
DRAWS = range(0, fit.UPDATES, 16)
WEIGHT = fit.ACTION_WEIGHT
DOSE = WEIGHT / len(d.TASKS)
# old, new, immediate teacher, sum of the remaining teachers (all on the same parent).
MIX = {
    "visited": (0.5, 0.5, 0, 0),
    "dagger": (0.5, 0.5, WEIGHT, 0),
    "retain": (0.75, 0.25, WEIGHT / 2, 0),
    "dose": (0.5, 0.5, DOSE, 0),
    "mechanisms": (0.5, 0.5, DOSE, DOSE),
}


def gram(model, old, new, first, second):
    def grad(loss, keep=False):
        vec = torch.autograd.grad(loss, model.parameters(), retain_graph=keep)
        return torch.nn.utils.parameters_to_vector(vec).double()

    previous = grad(fit.objective(model, old, first, 0)[0])
    additions, immediate = fit.objective(model, new, second, 1)
    incoming = grad(additions, keep=True)
    expert = grad(immediate)
    full = grad(fit.objective(model, new, second, len(d.TASKS))[1])
    vectors = torch.stack([previous, incoming, expert, full - expert])
    return (vectors @ vectors.T).numpy()


def measure(matrix, coefficients):
    matrix = np.asarray(matrix)
    prior = np.array([1, 0, 0, 0])
    total = np.asarray(coefficients)
    forecast = total * [1, 1, 0, 0]
    teacher = total - forecast

    def norm(x):
        return float(np.sqrt(max(0, x @ matrix @ x)))

    def cosine(a, b):
        size = norm(a) * norm(b)
        return float(a @ matrix @ b / size) if size else None

    own, other = norm(forecast), norm(teacher)
    return dict(
        forecast=own,
        teacher=other,
        ratio=other / own if own else None,
        cosine=cosine(forecast, teacher),
        oldCosine=cosine(prior, total),
        combined=norm(total),
    )


def validate(record, parent, fit_stamp, first_norm=None):
    if (
        record["parent"] != parent
        or record["draw"] != fit_stamp["draw"]
        or fit_stamp["parent"] != parent
        or record["model"] != fit_stamp["weight"]
        or record["draws"] != list(DRAWS)
    ):
        raise ValueError("unmatched sensitivity inputs")
    mat = np.asarray(record["gram"])
    if (
        mat.shape != (len(DRAWS), 4, 4)
        or not np.isfinite(mat).all()
        or not np.allclose(mat, mat.transpose(0, 2, 1))
        or np.linalg.eigvalsh(mat).min() < -1e-9
    ):
        raise ValueError("invalid gradient products")
    if first_norm is not None:
        np.testing.assert_allclose(
            measure(mat[0], MIX["dagger"])["combined"], first_norm, atol=1e-6, rtol=2e-5
        )


def probe(path, out, wave, kind, seed, base, scale):
    run = fit.Run(kind, seed, "dagger", wave)
    model, previous, parent = fit.restore(path, run.parent)
    np.testing.assert_equal(previous, scale)
    trained = fit.restore(path, run)[2]
    old = d.Library([base], scale)
    new = d.Library([fit.aggregate(path, out, run.source, k) for k in range(1, wave + 1)], scale)
    rng = np.random.default_rng(seed)
    for _ in range(wave):
        a = old.draw(rng, fit.UPDATES, 8)
        b = new.draw(rng, fit.UPDATES, 8)
    draw = d.SIGN([a.tolist(), b.tolist()])
    if (
        draw != trained["draw"]
        or trained["old"] != old.provenance
        or trained["new"] != new.provenance
    ):
        raise ValueError("different batches")
    model.train()
    result = dict(
        parent=parent["sha256"],
        model=trained["sha256"],
        draw=draw,
        draws=list(DRAWS),
        gram=[gram(model, old, new, a[j], b[j]).tolist() for j in DRAWS],
    )
    validate(
        result, parent["sha256"], dict(weight=trained["sha256"], **trained), trained["trace"][0][-1]
    )
    return result


def rows(out, through):
    for wave in range(1, through + 1):
        data = d.c.read(out / "monitor" / f"visits-{wave}.json.gz")
        for source, record in data.items():
            probe = record["gradients"]
            for i, matrix in zip(probe["draws"], probe["gram"], strict=True):
                for label, mix in MIX.items():
                    yield dict(
                        wave=wave,
                        collector=source,
                        draw=i,
                        coefficients=label,
                        **measure(matrix, mix),
                    )
