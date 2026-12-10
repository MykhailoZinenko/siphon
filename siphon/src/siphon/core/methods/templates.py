# Algorithm 4.3.2.3: templates on the value at the leak point.
#
# Two variants, differing only in what they do with `rest` (see core.spec):
#
#   product   rest is assumed 0 - the value is secret * x alone. This is what the
#             CW-Lite net was attacked with for most of the project. It needs the
#             profiling device to carry the victim's `rest`, which on that target
#             meant the victim's bias and requantisation (notes/27: a clone's own
#             bias gives 1/6).
#   sum       rest is part of the hypothesis. Profile with it swept, score pairs
#             (secret, rest), and nothing of the victim is assumed - it recovers
#             the offset too (notes/29: 6/6 weights and 6/6 biases).
#
# The difference is four lines of scoring, which is the point: it is the same
# method with a different intermediate, not a different attack.
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import templates as gauss
from ..poi import assign_pois, extra_pois, leak_profile
from .base import Recovered, methods


def _restrict(profile: np.ndarray, region, window_start: int) -> np.ndarray:
    """Blank everything outside the region: see core.spec.Region."""
    out = profile.copy()
    lo = max(0, region.span[0] - window_start)
    hi = min(len(out), max(0, region.span[1] - window_start))
    out[:lo] = -np.inf
    out[hi:] = -np.inf
    return out


@dataclass
class TemplateAttack:
    """Templates keyed on the value at the leak point (textbook 4.3.2.3)."""
    rest_mode: str = "product"        # "product" (rest=0) or "sum" (rest in hypothesis)
    points: int = 5                   # measured best on int8: 1->2/6, 3->5/6, 5->6/6, 7->5/6
    spacing: int = 4
    rest_candidates: tuple[int, ...] = field(default_factory=tuple)
    min_class: int | None = None      # None -> derive it; see fit()
    pooled: bool = True
    name: str = "templates-product"
    section: str = "4.3.2.3"
    needs_profiling: bool = True
    needs_leakage_model: bool = False

    # --- the campaign contract -----------------------------------------
    def coverage_required(self, value_of, hypotheses, xs) -> set[int]:
        rests = self.rest_candidates or (0,)
        return {int(v)
                for secret in hypotheses
                for rest in rests
                for v in np.unique(value_of(secret, np.unique(xs), rest))}

    # --- locate ---------------------------------------------------------
    def locate(self, traces_by_capture, xs_by_capture, secrets, region,
               window_start: int = 0) -> list[int]:
        profile = leak_profile(traces_by_capture, xs_by_capture, secrets)
        confined = _restrict(profile, region, window_start)
        primary = int(np.argmax(confined))
        if self.points == 1:
            return [primary]
        return extra_pois(confined, primary, self.points, self.spacing)

    # --- fit ------------------------------------------------------------
    def fit(self, traces_by_capture, xs_by_capture, secrets, pois,
            rests=None, value_of=None):
        rests = rests if rests is not None else [0] * len(secrets)
        values = np.concatenate([value_of(s, np.asarray(x), r)
                                 for x, s, r in zip(xs_by_capture, secrets, rests)])
        leakage = np.concatenate([np.asarray(t[:, pois], dtype=np.float64)
                                  for t in traces_by_capture])
        # How many traces a class needs depends on what it has to estimate.
        #
        #   per-class covariance: well over p traces, or the estimate is
        #       rank-deficient and the ridge dominates its inverse. Hence the old
        #       max(8, 3p).
        #   pooled covariance: only a MEAN. The covariance comes from every class
        #       at once, so the floor does not scale with p at all.
        #
        # The old rule therefore deleted templates in proportion to the number of
        # points, which made "more points do not help" a property of the floor
        # rather than of the leakage - the opposite of the CW-Lite finding, and a
        # false negative (NEXT.md 24.11).
        floor = self.min_class if self.min_class is not None else (
            8 if self.pooled else max(8, 3 * len(pois)))
        return gauss.build(values, leakage, min_class=floor, pooled=self.pooled)

    # --- score ----------------------------------------------------------
    def score(self, model, traces, xs, hypotheses, value_of, unit=None,
              pois=None, truth=None, min_coverage: float = 0.9) -> Recovered:
        # Two traps, both of which handed this project a wrong answer that looked
        # like a recovery (NEXT.md, 24.11):
        #
        #   1. A hypothesis whose classes are missing cannot be evaluated, so it
        #      is dropped. With thin classes that silently removed 162 of 255
        #      candidates and the survivor was reported as "rank 1 of 255". The
        #      count that survived is now carried on the result, so a rank is
        #      always a rank out of `considered`.
        #   2. Hypotheses scored on different traces are not comparable: one that
        #      needs only well-populated classes is averaged over more traces and
        #      over easier ones. Scoring is now restricted to a COMMON SUPPORT -
        #      the traces every surviving hypothesis can use - so each candidate
        #      is judged on exactly the same evidence.
        leakage = np.asarray(traces[:, pois], dtype=np.float64)
        xs = np.asarray(xs)
        rests = self.rest_candidates if self.rest_mode == "sum" else (0,)

        # pass 1: which hypotheses are usable at all, and which traces they share
        usable, support = [], np.ones(len(xs), dtype=bool)
        for secret in hypotheses:
            for rest in rests:
                values = value_of(secret, xs, rest)
                distinct = np.unique(values)
                have = sum(int(v) in model for v in distinct)
                if have / len(distinct) < min_coverage:
                    continue                     # not merely unlikely: unusable
                present = np.array([int(v) in model for v in values])
                usable.append((int(secret), int(rest), values, present))
                support &= present

        if not usable:
            raise RuntimeError("no hypothesis had enough template coverage")
        if not support.any():
            # Refusing, not widening. This branch used to reset `support` to
            # all-True, which looks harmless and silently undoes trap 2 above:
            # `rows = support & present` then collapses to `present`, so every
            # hypothesis is again averaged over its own subset, and
            # `traces_used` reports the full attack set that no candidate
            # actually used. Reachable whenever many hypotheses each clear
            # min_coverage while missing a DIFFERENT part of the stimulus, so
            # the intersection is empty: likely at 256 int8 candidates.
            raise RuntimeError(
                f"{len(usable)} hypotheses cleared coverage {min_coverage} but "
                "no attack trace is usable by all of them, so they cannot be "
                "compared on equal evidence. Widen the campaign's template "
                "coverage, raise min_coverage to admit fewer candidates, or "
                "restrict the stimulus.")

        # pass 2: score every survivor on the same traces
        ranking: dict[tuple[int, int], float] = {}
        for secret, rest, values, present in usable:
            rows = support & present
            total, used = 0.0, 0
            for row, value in zip(leakage[rows], values[rows]):
                template = model.get(int(value))
                delta = row - template.mean
                total -= template.log_det + delta @ template.inverse @ delta
                used += 1
            if used:
                ranking[(secret, rest)] = total / used

        order = sorted(ranking.items(), key=lambda kv: -kv[1])
        (best_secret, best_rest), best = order[0]
        # The runner-up is the best score of a DIFFERENT secret, so a pair of
        # (w, rest) hypotheses agreeing on w does not count as competition.
        # When only one secret survives there is nothing to compare against and
        # the margin is 0 by this fallback - indistinguishable from a genuine
        # tie, so read `considered` before reading a margin of 0. The project's
        # own measurements say the margin is not a confidence signal anyway:
        # on the CW-Lite layer the one wrong weight ranked 4th lowest of 60 by
        # margin, behind three correct ones.
        runner = next((v for (s, _), v in order if s != best_secret), best)
        secrets = {s for s, _ in ranking}
        return Recovered(
            unit_id=unit.id if unit else (), label=unit.label if unit else "",
            secret=best_secret,
            rest=best_rest if self.rest_mode == "sum" else None,
            margin=best - runner, coverage=1.0, pois=list(pois or []),
            truth=truth, ranking=ranking,
            considered=len(secrets), offered=len(list(hypotheses)),
            traces_used=int(support.sum()),
        )


@methods.register("templates-product",
                  "4.3.2.3 templates on secret*x; needs the victim's offset")
def _product(**kwargs) -> TemplateAttack:
    kwargs.setdefault("name", "templates-product")
    return TemplateAttack(rest_mode="product", **kwargs)


@methods.register("templates-sum",
                  "4.3.2.3 templates on secret*x + rest; recovers the offset too")
def _sum(**kwargs) -> TemplateAttack:
    kwargs.setdefault("name", "templates-sum")
    return TemplateAttack(rest_mode="sum", **kwargs)
