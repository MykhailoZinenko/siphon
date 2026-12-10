# Locating each neuron's multiply in the trace, via SNR over the true v = w*x.
from __future__ import annotations

import numpy as np


def _class_moments(traces_by_capture, keys_by_capture, usable) -> tuple:
    # Streaming count/sum/sum-of-squares per class, accumulated one capture at a
    # time. The pooled form (concatenate, then boolean-index out each class) held
    # three copies of the whole campaign at once - 8 GB at 128 captures, which is
    # fine at 8 and crashes the machine at 128.
    samples = traces_by_capture[0].shape[1]
    index = {int(value): i for i, value in enumerate(usable)}
    count = np.zeros(len(usable))
    total = np.zeros((len(usable), samples))
    square = np.zeros((len(usable), samples))

    for traces, keys in zip(traces_by_capture, keys_by_capture):
        slot = np.array([index.get(int(k), -1) for k in keys])
        keep = slot >= 0
        if not keep.any():
            continue
        rows = np.asarray(traces[keep], dtype=np.float64)
        order = np.argsort(slot[keep], kind="stable")       # group rows by class
        rows = rows[order]
        present, starts = np.unique(slot[keep][order], return_index=True)
        count[present] += np.diff(np.append(starts, len(rows)))
        total[present] += np.add.reduceat(rows, starts, axis=0)
        square[present] += np.add.reduceat(rows * rows, starts, axis=0)

    return count, total, square


def leak_profile(traces_by_capture, inputs_by_capture, flashed_weights,
                 hypotheses=None, min_class: int = 30) -> np.ndarray:
    # Per-sample SNR over |v| computed WITHIN each sign of v = w*x; no model.
    # A leak that encodes only sign(v) has enormous SNR-over-signed-v (two tight,
    # far-apart clusters) but carries NO magnitude, so the old signed-v SNR chose
    # it and could not tell +/-2 from +/-5 when v was small. Grouping by |v|
    # inside each sign instead rewards points that are graded in magnitude, which
    # is what distinguishes the weight. Sign is still recovered from the templates.
    # `hypotheses` is accepted and ignored so callers need not special-case it.

    # within a capture every neuron's v is a fixed multiple of the same input,
    # so grouping traces by one neuron's v groups by all of them
    values = [(weight * inputs).astype(np.int64)
              for inputs, weight in zip(inputs_by_capture, flashed_weights)]

    samples = traces_by_capture[0].shape[1]
    between = np.zeros(samples)
    within = np.zeros(samples)
    for sign in (1, -1):
        # the class is |v|, taken only over the traces whose v has this sign;
        # -1 marks a trace this sign skips, and never matches a class
        keys = [np.where(np.sign(v) == sign, np.abs(v), -1) for v in values]
        present, counts = np.unique(np.concatenate(keys), return_counts=True)
        usable = present[(counts >= 2) & (present >= 0)]   # need >=2 traces for a variance
        if len(usable) < 3:                                # and >=3 magnitudes to see a gradient
            continue
        count, total, square = _class_moments(traces_by_capture, keys, usable)
        class_means = total / count[:, None]                       # E[trace | |v| = m]
        class_vars = np.maximum(square / count[:, None] - class_means ** 2, 0.0)
        between += class_means.var(axis=0)             # spread of the per-magnitude means
        within += class_vars.mean(axis=0)              # noise inside a magnitude
    if not between.any():
        raise ValueError("not enough distinct magnitudes of v to locate the leak")
    return between / np.maximum(within, 1e-12)          # between-magnitude / within


def _tvla_accumulate(traces: np.ndarray, values: np.ndarray, shift: np.ndarray,
                     counts: dict, sums: dict, squares: dict) -> None:
    # Add one capture's per-class moments in place. `shift` must be the SAME
    # array for every capture of a pooled profile, or the squares do not
    # combine; it cancels in both t terms, so its value does not matter.
    for value in np.unique(values):
        rows = traces[values == value].astype(np.float64) - shift
        key = int(value)
        counts[key] = counts.get(key, 0) + len(rows)
        total = rows.sum(axis=0)
        sums[key] = total if key not in sums else sums[key] + total
        sq = np.einsum("ij,ij->j", rows, rows)
        squares[key] = sq if key not in squares else squares[key] + sq


def _tvla_from_moments(counts: dict, sums: dict, squares: dict,
                       samples: int, min_class: int) -> np.ndarray:
    # Per-sample |Welch t| of each class of v against the rest, maxed over
    # classes. The complement is derived from the totals, so no class ever
    # materialises a copy of the other traces.
    total_n = sum(counts.values())
    total_sum = sum(sums.values())
    total_square = sum(squares.values())

    best = np.zeros(samples)
    for value, n_a in counts.items():
        n_b = total_n - n_a
        if n_a < max(min_class, 2) or n_b < 2:
            continue
        mean_a = sums[value] / n_a
        mean_b = (total_sum - sums[value]) / n_b
        var_a = np.maximum(squares[value] - n_a * mean_a ** 2, 0.0) / (n_a - 1)
        var_b = np.maximum(total_square - squares[value] - n_b * mean_b ** 2, 0.0) / (n_b - 1)
        denom = np.sqrt(var_a / n_a + var_b / n_b)
        best = np.maximum(best, np.abs(mean_a - mean_b) / np.maximum(denom, 1e-12))
    return best


def _tvla_once(traces: np.ndarray, values: np.ndarray, min_class: int) -> np.ndarray:
    counts, sums, squares = {}, {}, {}
    shift = traces[0].astype(np.float64)        # shifts cancel in both t terms
    _tvla_accumulate(traces, values, shift, counts, sums, squares)
    return _tvla_from_moments(counts, sums, squares, traces.shape[1], min_class)


def tvla_profile(traces_by_capture, inputs_by_capture, flashed_weights,
                 hypotheses=None, min_class: int = 30,
                 scope: str = "pooled") -> np.ndarray:
    # Welch t over classes of v, as an alternative to the SNR of leak_profile:
    # TVLA asks "is this sample's mean different for some v", SNR asks "is it
    # graded in |v|".
    #
    # `scope` decides what the class is contrasted against, and it matters here.
    # "pooled" throws all captures together, which is the comparable grouping -
    # but a class like v = +-49 exists only in the capture holding w = 7, and
    # that capture differs from the others in EVERY neuron's weight, so a sample
    # carrying a neighbour's weight load separates it just as well as the
    # multiply does. "capture" runs the test inside each capture, where the
    # other weights are constant and cannot contribute, then averages the
    # per-capture profiles. The gap between the two is the size of that
    # confound, so both are reported rather than one being chosen here.
    values = [(weight * inputs).astype(np.int64)
              for inputs, weight in zip(inputs_by_capture, flashed_weights)]

    if scope == "pooled":
        # Streamed per capture, not concatenated. `np.concatenate` over every
        # capture of a campaign is what the project's memory rule forbids: at
        # 128 captures x 250 traces x 29200 samples that is 7.5 GB of anonymous
        # memory, and it took the machine down twice. The moments combine
        # exactly, so this is the same number, not an approximation - pinned by
        # test_poi_tvla.py.
        counts, sums, squares = {}, {}, {}
        shift = np.asarray(traces_by_capture[0][0], dtype=np.float64)
        for capture, vals in zip(traces_by_capture, values):
            _tvla_accumulate(capture, vals, shift, counts, sums, squares)
        best = _tvla_from_moments(counts, sums, squares,
                                  traces_by_capture[0].shape[1], min_class)
    elif scope == "capture":
        per = [_tvla_once(t, v, min_class) for t, v in zip(traces_by_capture, values)]
        best = np.mean(per, axis=0)
    else:
        raise ValueError(f"unknown tvla scope {scope!r}, expected 'pooled' or 'capture'")

    if not best.any():
        raise ValueError("no class of v large enough for a t-test")
    return best


def assign_pois(profiles: dict[int, np.ndarray], separation: int) -> list[int]:
    # One POI per neuron: greedily take each neuron's SNR peak, but keep peaks
    # `separation` apart (one input is read by every neuron, so all six leak).
    taken: list[int] = []
    for neuron in sorted(profiles, key=lambda n: -profiles[n].max()):   # strongest first
        candidate = profiles[neuron].copy()
        for t in taken:
            candidate[max(0, t - separation):t + separation] = -np.inf  # blank taken regions
        taken.append(int(candidate.argmax()))
    return sorted(taken)          # sorted = time order = firmware's neuron order


def extra_pois(profile: np.ndarray, primary: int, count: int, separation: int,
               window: int = 60) -> list[int]:
    # More points for one neuron, when a template uses several samples. They must
    # stay within `window` of the primary: every neuron leaks at every neuron's
    # point (they all read the same input), so the next highest peak in this
    # neuron's profile usually belongs to a NEIGHBOUR - measured, unconstrained
    # extra points land hundreds of samples away and cost a weight.
    chosen = [primary]
    work = np.full_like(profile, -np.inf)
    lo, hi = max(0, primary - window), min(len(profile), primary + window + 1)
    work[lo:hi] = profile[lo:hi]
    for t in chosen:
        work[max(0, t - separation):t + separation] = -np.inf
    while len(chosen) < count:
        nxt = int(work.argmax())
        if not np.isfinite(work[nxt]):     # nothing left above the blanked floor
            break
        chosen.append(nxt)
        work[max(0, nxt - separation):nxt + separation] = -np.inf
    return sorted(chosen)


def resolution_profile(traces_by_capture, inputs_by_capture, flashed_weights,
                       min_class: int = 8) -> np.ndarray:
    """Per-sample resolving power: adjacent-class separation over the noise.

    `leak_profile` asks how much of a sample's variance the intermediate
    explains. A two-level leak maximises that and still cannot say WHICH value
    produced a trace: on the MNIST target the two samples with SNR 250 and 110
    are the requantisation's rounding branch, carrying one bit, and on their own
    they recover 6 of 40 weights where ten samples with SNR between 0.15 and
    1.12 recover 32. Ranking by SNR there is worse than useless - it is
    anti-correlated with what the attack needs.

    What the attack needs is the ability to tell NEIGHBOURING values apart, so
    this ranks samples by

        median_c | mean(c+1) - mean(c) |  /  sd(within a class)

    over consecutive values of the intermediate. At the branch samples that
    ratio is 0.138; at a sample with SNR 0.66 it is 0.52.

    Streams one capture at a time, like `leak_profile`.
    """
    values = [(weight * inputs).astype(np.int64)
              for inputs, weight in zip(inputs_by_capture, flashed_weights)]
    present, counts = np.unique(np.concatenate(values), return_counts=True)
    usable = present[counts >= max(2, min_class)]
    if len(usable) < 3:
        raise ValueError("not enough populated classes to measure resolution")

    count, total, square = _class_moments(traces_by_capture, values, usable)
    means = total / count[:, None]
    # one pooled within-class standard deviation per sample, so the scale is the
    # same for every class and the ratio is comparable across samples
    within = np.maximum(square - count[:, None] * means ** 2, 0.0).sum(axis=0)
    dof = max(count.sum() - len(usable), 1.0)
    noise = np.sqrt(within / dof)

    order = np.argsort(usable)                      # consecutive in value
    steps = np.abs(np.diff(means[order], axis=0))
    # only neighbours that really are adjacent carry resolution information;
    # a gap in the lattice says nothing about telling v from v+1
    adjacent = np.diff(usable[order]) == 1
    if not adjacent.any():
        adjacent = np.ones(len(steps), dtype=bool)
    return np.median(steps[adjacent], axis=0) / np.maximum(noise, 1e-12)
