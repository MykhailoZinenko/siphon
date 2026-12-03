# The vocabulary the three layers agree on.
#
# The whole architecture rests on one observation. At every leak point this
# project has ever attacked, the quantity in the accumulator is
#
#     value = secret * x + rest
#
# with `x` a known stimulus and `rest` constant with respect to x. That holds for
# the 10->6->1 net (rest = the neuron's bias) and for the 784-input MNIST layer
# (rest = the partial sum of the other 783 products). The targets differ only in
# where those points sit in time and how big `rest` is; the methods differ only
# in whether they treat `rest` as known, as a nuisance, or as part of the
# hypothesis. Getting this relation wrong is not academic: assuming rest = 0 when
# the accumulator held a bias is what produced 1/6 instead of 6/6 (notes/27).
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Unit:
    """One independently recoverable secret, e.g. one weight."""
    id: tuple[int, ...]              # (column, neuron) or (index,)
    label: str                       # how to print it
    # Kept out of repr: printing a unit should not dump 256 candidates.
    hypotheses: tuple[int, ...] = field(repr=False, default=())

    @property
    def key(self) -> str:
        return "_".join(map(str, self.id))


@dataclass(frozen=True)
class Region:
    """Where a unit's value may leak, in sample indices of the loaded crop.

    `period` is the spacing between consecutive leak points of the same kind
    (620 samples per neuron on the CW-Lite net, ~37 per multiply-accumulate on
    the Husky MNIST loop). A method may only look inside `span`: the crop has to
    be wide enough to hold the whole computation, but points outside the attacked
    stage leak harder and win an unrestricted search - measured, and it cost four
    of six points at int8 (notes/30).
    """
    span: tuple[int, int]
    period: float | None = None
    note: str = ""


@dataclass
class Stimuli:
    """What was sent to the device, in the form the analysis needs.

    `x` is the varied input that multiplies the secret, one entry per trace.
    `payload` keeps whatever else the target needs to reproduce the probe.
    """
    x: list[int]
    payload: list[tuple] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.x)
