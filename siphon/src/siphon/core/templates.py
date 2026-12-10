# Templates and hypothesis scoring (textbook 4.3.2.3): measured leakage, no model.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RIDGE = 1e-9        # added to the covariance diagonal before inverting
# Trades numerical stability against fidelity to the measured leakage. Too
# small and a near-singular covariance (too few traces relative to the number
# of points) makes the inverse blow up and the Mahalanobis term explode -
# measured elsewhere in this file as the mechanism that handed every answer to
# w = 0 when per-class covariances were used at 2-8 traces per class. Too large
# and the ridge itself dominates the matrix, erasing real differences in
# leakage shape between classes. 1e-9 was never tuned against either failure
# mode; it has only ever been checked to be small enough not to matter when the
# pooled covariance has plenty of degrees of freedom. Revisit it whenever the
# point count (`width`) grows, or the trace count per class shrinks, enough
# that the scatter matrix's degrees of freedom (pooled: sum of (n_class - 1)
# over classes; per-class: n_class - 1) approach `width` - that is when the
# ridge stops being negligible next to the matrix's own eigenvalues.


@dataclass
class Template:
    # The measured leakage distribution for one value of v: mean + covariance.
    mean: np.ndarray
    covariance: np.ndarray
    inverse: np.ndarray          # precomputed inverse covariance for scoring
    log_det: float               # precomputed log|covariance| for scoring


def build(values: np.ndarray, leakage: np.ndarray,
          min_class: int = 1, pooled: bool = True) -> dict[int, Template]:
    # One template per distinct v; leakage is (traces, pois).
    #
    # `min_class` drops classes too thin to estimate a mean from. With p points a
    # class needs well over p traces: at 2 traces a per-class covariance is
    # rank-1, the ridge dominates its inverse and the Mahalanobis term explodes,
    # so hypotheses needing many thin classes lose to whichever hypothesis needs
    # few fat ones - measured, and it handed every answer to w = 0.
    #
    # `pooled` is the fix for that and the default: one within-class covariance
    # shared by every template, so the log-det term is identical across
    # hypotheses and cancels out of the ranking entirely. Per-class covariances
    # are only meaningful when every class is fat, which is rare here: a 128-flash
    # campaign over 14 inputs produces ~1500 classes of a few dozen traces each.
    width = leakage.shape[1]
    kept = []
    for value in np.unique(values):
        rows = leakage[values == value]          # traces whose v == value
        if len(rows) < max(min_class, 2):
            continue
        kept.append((int(value), rows))
    if not kept:
        return {}

    if pooled:
        scatter = np.zeros((width, width))
        dof = 0
        for _, rows in kept:
            centred = rows - rows.mean(axis=0)
            scatter += centred.T @ centred
            dof += len(rows) - 1
        cov = scatter / max(dof, 1) + RIDGE * np.eye(width)
        shared = (cov, np.linalg.inv(cov), float(np.linalg.slogdet(cov)[1]))
        return {value: Template(mean=rows.mean(axis=0), covariance=shared[0],
                                inverse=shared[1], log_det=shared[2])
                for value, rows in kept}

    out: dict[int, Template] = {}
    for value, rows in kept:
        cov = np.atleast_2d(np.cov(rows, rowvar=False)) + RIDGE * np.eye(width)
        out[value] = Template(
            mean=rows.mean(axis=0),
            covariance=cov,
            inverse=np.linalg.inv(cov),
            log_det=float(np.linalg.slogdet(cov)[1]),
        )
    return out


def coverage(templates: dict[int, Template], hypotheses, inputs, key=None) -> float:
    # Fraction of the v values the hypotheses need that actually have a template.
    values = np.array([w * x for w in hypotheses for x in np.unique(inputs)], dtype=np.int64)
    needed = {int(v) for v in (values if key is None else key(values))}
    return len(needed & set(templates)) / len(needed)


def score(templates: dict[int, Template], leakage: np.ndarray, inputs: np.ndarray,
          hypotheses, key=None) -> dict[int, float]:
    # Eq. 4.33: summed log-likelihood of the attack traces under each weight guess.
    # `key` must be the same mapping v -> template index used when building.
    out: dict[int, float] = {}
    for w in hypotheses:
        values = (w * inputs).astype(np.int64)       # the v this weight would produce
        if key is not None:
            values = key(values)
        total = 0.0
        for j, value in enumerate(values):
            template = templates.get(int(value))
            if template is None:                     # a needed v has no template
                total = -np.inf                      # unusable, not merely unlikely
                break
            delta = leakage[j] - template.mean
            total -= template.log_det + delta @ template.inverse @ delta  # Mahalanobis
        out[int(w)] = total
    return out
