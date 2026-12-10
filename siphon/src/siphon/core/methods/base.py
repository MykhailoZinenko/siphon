# The method layer: locate the leak, model it, rank hypotheses.
#
# A Method may not import anything from devices/ or targets/ - it receives
# traces, the stimuli that produced them, and a target's affine relation. That
# invariant is what the thesis claim rests on, and tests/test_architecture.py
# enforces it.
#
# The taxonomy follows the textbook's own, and the project's results are
# statements about two slots:
#
#   needs_profiling      4.3.1 no | 4.3.2.* yes
#   needs_leakage_model  4.3.1/4.3.2.1/4.3.2.2 yes | 4.3.2.3 NO
#
# Every leakage model tried on this intermediate turned out degenerate (identity
# collinear to 4.4e-16, HW blind to doubling for v>0, linear-in-bits R^2 0.11),
# which is why the only method with an empty model slot is the one that works.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np

from ..registry import Registry


@dataclass
class Recovered:
    """One unit's answer, with everything needed to judge it."""
    unit_id: tuple[int, ...]
    label: str
    secret: int
    rest: int | None = None          # recovered offset, when the method finds one
    margin: float = 0.0              # to the runner-up with a different secret
    coverage: float = 1.0            # fraction of needed classes that had a model
    pois: list[int] = field(default_factory=list)
    truth: int | None = None         # scoring only
    ranking: dict = field(default_factory=dict)
    considered: int = 0              # hypotheses actually scored
    offered: int = 0                 # hypotheses in the candidate set
    traces_used: int = 0             # attack traces every hypothesis was scored on

    @property
    def gated(self) -> int:
        """Hypotheses dropped before scoring. A rank is only out of `considered`."""
        return max(0, self.offered - self.considered)

    @property
    def correct(self) -> bool | None:
        return None if self.truth is None else self.secret == self.truth

    @property
    def error(self) -> int | None:
        return None if self.truth is None else self.secret - self.truth


class Method(Protocol):
    name: str
    section: str                     # textbook section, e.g. "4.3.2.3"
    needs_profiling: bool
    needs_leakage_model: bool

    def coverage_required(self, value_of, hypotheses, xs) -> set[int]:
        """Every class a hypothesis could need, so a plan can be checked.

        Both of this project's expensive campaign bugs were missing classes:
        no template for v = 0, which makes a zero weight score -inf and
        unrecoverable, and a profiling bias that did not match the victim's,
        which moves the required keys off the lattice the campaign covered.

        This is a diagnostic, not a gate. Nothing in the capture path calls it;
        the zero-weight rule is enforced separately and concretely by
        `capture_plan.profile_plan`, and template coverage is enforced at
        scoring time by `TemplateAttack.score`'s `min_coverage`. Use it to ask
        what a planned campaign would have to produce - which is what
        `tests/test_coverage_contract.py` does - rather than assuming a
        campaign was validated against it.
        """
        ...

    def locate(self, traces_by_capture, xs_by_capture, secrets, region) -> list[int]:
        ...

    def fit(self, traces_by_capture, xs_by_capture, secrets, pois):
        ...

    def score(self, model, traces, xs, hypotheses, value_of) -> Recovered:
        ...


methods: Registry[Method] = Registry("method")
