# Layer-1 recovery: profile a campaign once, then recover any column with it.
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

import numpy as np

from .config import Config
from .core.models import template_key
from .core.provenance import StaleData
from .progress import Reporter
from .core.poi import assign_pois, extra_pois, leak_profile, tvla_profile
from .core.templates import Template, build, coverage, score
from .core.traces import ground_truth, load_inputs, load_manifest, load_traces


# How the leak points may be located; see poi.tvla_profile for the two scopes.
POI_METHODS = {
    "snr": leak_profile,
    "tvla": tvla_profile,
    "tvla-capture": partial(tvla_profile, scope="capture"),
}


@dataclass
class Profile:
    # The reusable, expensive half of the attack: POIs + templates per neuron.
    # Templates are indexed by v = w*x and the leak point depends on the neuron,
    # not the input column, so one Profile recovers any column (one campaign/layer).
    source: Path
    column: int                              # column the campaign was captured on
    window: tuple[int, int]
    pois: list[list[int]]                    # per neuron
    templates: list[dict[int, Template]]     # per neuron
    key: str = "v"                           # what the templates are indexed by
    method: str = "snr"                      # what located the POIs

    @property
    def neurons(self) -> int:
        return len(self.templates)


@dataclass
class NeuronResult:
    neuron: int
    poi: list[int]
    truth: int
    recovered: int
    margin: float                            # gap to the runner-up hypothesis
    templates: int
    coverage: float
    votes: list[int] = field(default_factory=list)   # one per campaign, when voting

    @property
    def agreement(self) -> int:
        # How many campaigns agree with the taken answer (1 when not voting).
        return sum(v == self.recovered for v in self.votes) if self.votes else 1

    @property
    def correct(self) -> bool:
        return self.recovered == self.truth


def load_campaign(config: Config, reporter: Reporter):
    # The campaign's traces and hot-spot inputs, per capture, plus its manifest.
    manifest = load_manifest(config.profiling)           # capture -> flashed weights
    captures = sorted(manifest)
    reporter.stage(f"loading {len(captures)} profiling captures "
                   f"from {config.profiling.name}")
    traces, inputs = [], []
    for k in captures:
        folder = config.profiling / f"k{k}"
        # mapped, not resident: a 128-capture campaign is 2.6 GB of float32
        traces.append(load_traces(folder, config.profiling_traces, config.window,
                                  reporter, mmap=True))
        inputs.append(load_inputs(folder, config.profiling_traces, config.prof_column))
    return manifest, captures, traces, inputs


def profile(config: Config, reporter: Reporter | None = None) -> Profile:
    # Build POIs and templates from a profiling campaign (no attack traces yet).
    reporter = reporter or Reporter()
    manifest, captures, traces, inputs = load_campaign(config, reporter)

    reporter.stage(f"locating each neuron's multiply ({config.poi_method})")
    locate = POI_METHODS.get(config.poi_method)
    if locate is None:
        raise ValueError(f"unknown poi_method {config.poi_method!r}, "
                         f"expected one of {', '.join(POI_METHODS)}")
    profiles = {                                          # one profile per neuron
        n: locate(traces, inputs, [manifest[k][n] for k in captures], config.hypotheses)
        for n in range(config.neurons)
    }
    if config.poi_range is not None:
        lo, hi = config.poi_range
        lo, hi = lo - config.window[0], hi - config.window[0]      # into profile indices
        for prof in profiles.values():
            prof[:max(0, lo)] = -np.inf
            prof[min(len(prof), max(0, hi)):] = -np.inf
        reporter.detail(f"searching for points only in {config.poi_range}")
    primary = assign_pois(profiles, config.poi_separation)   # one POI per neuron, in order
    reporter.detail(f"points of interest, in execution order: {primary}")

    reporter.stage(f"building templates keyed on {config.template_key}")
    key = template_key(config.template_key)
    pois, templates = [], []
    for neuron in reporter.track(range(config.neurons), "neurons", total=config.neurons):
        chosen = (primary[neuron:neuron + 1] if config.pois_per_neuron == 1
                  else extra_pois(profiles[neuron], primary[neuron],
                                  config.pois_per_neuron, config.poi_spacing))
        values = np.concatenate([(manifest[k][neuron] * inputs[i]).astype(np.int64)   # v = w*x
                                 for i, k in enumerate(captures)])
        leakage = np.concatenate([t[:, chosen].astype(np.float64) for t in traces])   # trace at POIs
        pois.append(chosen)
        templates.append(build(key(values), leakage))

    return Profile(source=config.profiling, column=config.prof_column,
                   window=config.window, pois=pois, templates=templates,
                   key=config.template_key, method=config.poi_method)


def recover(profile: Profile, config: Config,
            reporter: Reporter | None = None) -> list[NeuronResult]:
    # Score one column's attack set against an already-built profile.
    reporter = reporter or Reporter()
    if profile.neurons != config.neurons:
        raise ValueError(f"profile covers {profile.neurons} neurons, "
                         f"config asks for {config.neurons}")
    if profile.window != config.window:                  # POIs are indices into the window
        raise ValueError(f"profile was built on window {profile.window}, "
                         f"config uses {config.window}")
    # a mismatch here would score one variant's traces with another's templates
    # and report it as the variant the config names
    if (profile.key, profile.method) != (config.template_key, config.poi_method):
        raise ValueError(f"profile is {profile.method}/{profile.key}, config asks for "
                         f"{config.poi_method}/{config.template_key}")

    reporter.stage(f"loading attack traces from {config.attack.name}")
    traces = load_traces(config.attack, config.attack_traces, config.window, reporter)
    inputs = load_inputs(config.attack, config.attack_traces, config.column)
    truth = ground_truth(config.firmware_config, config.column)     # scoring only
    # Refuse on a stamp mismatch rather than warn. Five of this project's worst
    # time sinks were the same mistake - traces scored against a state they were
    # not captured under - and every one of them produced a plausible-looking
    # table, so a yellow line among six per-neuron status rows is not enough.
    # `new-target` and `train-target` both overwrite the pristine header, which
    # is how an old attack directory ends up being scored against a new network.
    # Pass --force on the newer `siphon run` path for deliberate cross-model work.
    stamp = config.attack / "target.sha"
    import hashlib
    current = hashlib.sha256(config.firmware_config.read_bytes()).hexdigest()[:16]
    if not stamp.exists():
        reporter.detail(f"[yellow]{config.attack.name} carries no target.sha, so "
                        "the network it was captured from cannot be checked; the "
                        "truth column may not be theirs[/yellow]")
    elif stamp.read_text().strip() != current:
        raise StaleData(
            f"{config.attack.name} was captured from network "
            f"{stamp.read_text().strip()} but {config.firmware_config.name} now "
            f"holds {current}, so the truth column is not theirs. Recapture the "
            f"attack set, or restore the header these traces belong to.")

    reporter.stage("scoring hypotheses")
    key = template_key(profile.key)              # must match how they were built
    results = []
    for neuron in range(config.neurons):
        pois = profile.pois[neuron]
        templates = profile.templates[neuron]
        scores = score(templates, traces[:, pois].astype(np.float64),
                       inputs, config.hypotheses, key=key)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])      # best likelihood first
        # `score` assigns -inf to a hypothesis whose class has no template, so
        # if a campaign is too sparse for this neuron EVERY candidate is -inf
        # and ranked[0] is an arbitrary dict-order pick with a nan margin. It
        # renders as an ordinary wrong weight, indistinguishable from a near
        # miss. joint.py already guards this; so does this path now.
        if not math.isfinite(ranked[0][1]):
            raise RuntimeError(
                f"neuron {neuron}: none of the {len(config.hypotheses)} "
                f"hypotheses has templates for every value it needs, so there "
                f"is nothing to rank. The campaign is too sparse here, or the "
                f"point of interest is on the wrong neuron.")
        results.append(NeuronResult(
            neuron=neuron,
            poi=pois,
            truth=truth[neuron],
            recovered=ranked[0][0],
            margin=ranked[0][1] - ranked[1][1],
            templates=len(templates),
            coverage=coverage(templates, config.hypotheses, inputs, key=key),
        ))
    return results


def run(config: Config, reporter: Reporter | None = None) -> list[NeuronResult]:
    # Profile then recover in one call.
    return recover(profile(config, reporter), config, reporter)


def vote(profiles: list[Profile], config: Config,
         reporter: Reporter | None = None) -> list[NeuronResult]:
    # Recover with several campaigns and take the majority per neuron.
    #
    # This is a free cross-check, NOT a correctness requirement. The earlier
    # rationale - "the weakest neuron's profile is a plateau, so one campaign's
    # argmax can flip a weight" - was an artifact of the model-based POI search:
    # the plateau sat in the model's profile, not in the leakage. With points
    # chosen by SNR over the known v, one campaign gives 60/60 on full traces
    # and 60/60 on each of six bootstrap resamples, with 0 unstable cells of 60
    # where there were 4 (notes/23-poi-fix.md). Voting is kept because it costs
    # nothing once the campaigns exist and it can still catch a bad campaign.
    per = [recover(p, config, reporter) for p in profiles]
    out = []
    for group in zip(*per):                              # same neuron across campaigns
        votes = [r.recovered for r in group]
        winner = Counter(votes).most_common(1)[0][0]
        best = max((r for r in group if r.recovered == winner), key=lambda r: r.margin)
        out.append(replace(best, votes=votes))
    return out
