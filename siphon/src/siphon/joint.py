# Recovering (weight, bias) together: templates keyed on the accumulator.
#
# The weight attack keys templates on v = w*x, which assumes the profiling
# device adds the same bias as the victim - measured on 14.10.2026, a clone's
# bias alone drops layer 1 to 1/6 (notes/27). The accumulator actually holds
# acc = w*x + b, so key the templates on acc, sweep the bias during profiling,
# and let the hypothesis be the pair. Nothing of the victim's is then assumed.
#
# Identifiability: a wrong bias shifts the whole acc sequence by a constant, a
# wrong weight changes its slope in x. Sweeping x over both signs separates
# them - unlike |r| on v = w*x, which is scale invariant and degenerate.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core.templates import RIDGE


def key_function(mode: str):
    """How an accumulator value is turned into a template index.

    Keying on acc itself is the most informative but asks for the most classes,
    which is the objection to templating a 32-bit value. Coarser keys merge
    classes, so each template gets more traces at the cost of discrimination:

      acc       the value itself
      low8      its low byte  (the only part that moves at small |acc|)
      low16     its low halfword
      hw        Hamming weight of the whole 32-bit word
      hw_bytes  Hamming weight of each byte, as a 4-dimensional index

    Note the device holds acc in a register and never writes it to memory in
    the fused build, so a byte-wise key is a way of coarsening the class set,
    not of targeting a byte-wide bus transfer.
    """
    import numpy as np
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)

    def bytes_of(values):
        bits = np.asarray(values, dtype=np.int64) & 0xFFFFFFFF
        return [(bits >> s) & 0xFF for s in (0, 8, 16, 24)]

    if mode == "acc":
        return lambda v: np.asarray(v, dtype=np.int64)
    if mode == "low8":
        return lambda v: np.asarray(v, dtype=np.int64) & 0xFF
    if mode == "low16":
        return lambda v: np.asarray(v, dtype=np.int64) & 0xFFFF
    if mode == "hw":
        return lambda v: sum(pop[b] for b in bytes_of(v))
    if mode == "hw_bytes":
        # one index per (hw of byte0, byte1, byte2, byte3), packed into an int
        return lambda v: sum(pop[b] * (33 ** i) for i, b in enumerate(bytes_of(v)))
    raise ValueError(f"unknown accumulator key {mode!r}")


@dataclass
class JointResult:
    neuron: int
    poi: int
    weight: int
    bias: int
    margin: float            # to the best hypothesis with a different weight
    bias_margin: float       # to the best hypothesis with the same weight
    covered: float           # fraction of hypotheses that had every template


def accumulators(inputs_by_capture, weights, biases) -> list[np.ndarray]:
    """acc = w*x + b per trace, per capture - known exactly while profiling."""
    return [(w * x + b).astype(np.int64)
            for x, w, b in zip(inputs_by_capture, weights, biases)]


def _snr_over_magnitude(traces: np.ndarray, values: np.ndarray,
                        min_class: int) -> np.ndarray:
    """Between-magnitude over within-magnitude variance, per sample, within each sign."""
    between = np.zeros(traces.shape[1])
    within = np.zeros(traces.shape[1])
    for sign in (1, -1):
        block = traces[np.sign(values) == sign]
        mags = np.abs(values[np.sign(values) == sign])
        present, counts = np.unique(mags, return_counts=True)
        usable = present[counts >= max(min_class, 2)]
        if len(usable) < 3:
            continue
        means = np.stack([block[mags == m].mean(0) for m in usable])
        between += means.var(0)
        within += np.stack([block[mags == m].var(0) for m in usable]).mean(0)
    if not between.any():
        return np.zeros(traces.shape[1])
    return between / np.maximum(within, 1e-12)


def acc_profile(traces_by_capture, values_by_capture, min_class: int = 20) -> np.ndarray:
    """Where the accumulator leaks: graded in acc inside a flash AND the same
    across flashes. The geometric mean of the two SNRs, because each alone is
    fooled in a different direction.

    Within one capture the bias is constant, so acc = w*x + b and v = w*x are
    perfectly correlated and the within-capture SNR cannot tell the accumulate
    from the multiply - measured on the board, the multiply point scored 443.9
    against the accumulator's 136.5, was chosen, and the attack returned 0/6.
    Pooling over acc across the flashed biases is what asks the real question
    ("is this sample a function of acc?"): the same multiply point scores 0.29
    there against the accumulator's 183.0, because one acc value arrives from
    many different products. Pooled alone would in turn reward a sample that
    merely identifies the flash, so both factors stay.
    """
    traces = np.concatenate(traces_by_capture)
    values = np.concatenate(values_by_capture)
    pooled = _snr_over_magnitude(traces, values, min_class)

    per = [_snr_over_magnitude(t, v, min_class=2)
           for t, v in zip(traces_by_capture, values_by_capture)]
    per = [p for p in per if p.any()]
    if not per or not pooled.any():
        raise ValueError("not enough distinct accumulator magnitudes to locate the leak")
    return np.sqrt(pooled * np.mean(per, axis=0))


def build(values: np.ndarray, leakage: np.ndarray, min_class: int = 8):
    """One Gaussian per accumulator value; thin classes are dropped, not trusted.

    `leakage` is (traces,) for a single point or (traces, points) for several.
    """
    leakage = np.atleast_2d(leakage.T).T if leakage.ndim == 1 else leakage
    width = leakage.shape[1]
    out = {}
    for value in np.unique(values):
        rows = leakage[values == value]
        if len(rows) < max(min_class, width + 1):     # covariance needs the rows
            continue
        cov = np.atleast_2d(np.cov(rows, rowvar=False)) + RIDGE * np.eye(width)
        out[int(value)] = (rows.mean(axis=0), np.linalg.inv(cov),
                           float(np.linalg.slogdet(cov)[1]))
    return out


def score(templates, leakage: np.ndarray, inputs: np.ndarray,
          weights, biases, min_coverage: float = 0.9,
          key=None) -> dict[tuple[int, int], float]:
    """Log-likelihood of every (w, b), eq. 4.33 with a two-dimensional hypothesis.

    Only 14 input values exist, so the per-trace distances collapse into a table
    of (input value x accumulator class) and each hypothesis is 14 lookups.

    A swept bias cannot cover every accumulator value a hypothesis asks for, and
    demanding all of them silently eliminates the truth (measured: one missing
    class dropped the true pair to -inf while a wrong one won). So a hypothesis
    is kept when it covers `min_coverage` of the traces, and scored per covered
    trace - otherwise a guess could win by predicting fewer of them. Same rule
    as the layer-2 bias attack.

    0.9 itself is a round number, not a tuned one - no run in this project has
    swept it. Below it, a hypothesis can be kept on a small, easy slice of the
    traces (its own best-covered classes), which is the common-support bug this
    threshold exists to bound: different hypotheses would then be judged on
    different, unequally hard evidence, the same failure that biased the
    weight-only scorer toward thin classes before pooled covariances fixed it.
    Above it (closer to 1.0), a hypothesis that is otherwise well supported but
    is missing one class it can structurally never get - the swept-bias tiling
    leaves 3 of every 512 accumulator values unreachable at fixed residues
    (capture_plan.blocked_levels) - would be gated out as "unusable" rather than
    scored on what it does cover.
    """
    levels = np.unique(inputs)
    counts = np.array([int((inputs == level).sum()) for level in levels])
    key = key or (lambda v: np.asarray(v, dtype=np.int64))
    leakage = np.atleast_2d(leakage.T).T if leakage.ndim == 1 else leakage
    classes = np.array(sorted(templates))
    index = {c: i for i, c in enumerate(classes)}

    # distance of every trace to every class, summed per input level
    table = np.zeros((len(levels), len(classes)))
    for i, level in enumerate(levels):
        rows = leakage[inputs == level]
        for c, value in enumerate(classes):
            mean, inverse, log_det = templates[int(value)]
            delta = rows - mean
            table[i, c] = (np.einsum("ij,jk,ik->i", delta, inverse, delta)
                           + log_det).sum()

    out = {}
    for w in weights:
        for b in biases:
            needed = key((w * levels + b).astype(np.int64))
            covered = np.array([int(v) in index for v in needed])
            used = int(counts[covered].sum())
            if used < min_coverage * counts.sum():
                continue                      # too little of the attack set explained
            total = sum(table[i, index[int(v)]]
                        for i, v in enumerate(needed) if covered[i])
            out[(int(w), int(b))] = -total / used      # per trace, so coverage is fair
    return out


def recover(templates_by_neuron, leakage_by_neuron, pois, inputs,
            weights, biases) -> list[JointResult]:
    """Best (w, b) per neuron, with both margins reported separately."""
    results = []
    for neuron, (templates, leakage) in enumerate(zip(templates_by_neuron,
                                                      leakage_by_neuron)):
        scores = score(templates, leakage, inputs, weights, biases)
        if not scores:
            raise ValueError(f"neuron {neuron}: no hypothesis had full template "
                             f"coverage; widen the profiled bias range")
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        (best_w, best_b), best = ranked[0]
        other_weight = next((s for (w, _), s in ranked if w != best_w), -np.inf)
        same_weight = next((s for (w, b), s in ranked
                            if w == best_w and b != best_b), -np.inf)
        results.append(JointResult(
            neuron=neuron, poi=pois[neuron], weight=best_w, bias=best_b,
            margin=best - other_weight, bias_margin=best - same_weight,
            covered=len(scores) / (len(weights) * len(biases)),
        ))
    return results
