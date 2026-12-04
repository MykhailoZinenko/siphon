# Command-line interface. capture-* touches the device; everything else reads disk.
# Every command: header -> numbered stages -> results table -> artefact line (ui.Session).
from __future__ import annotations

import json
from pathlib import Path

import typer

from . import paths, report, ui
from .config import Config

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="Template-based extraction of quantized neural-network weights")

HYPOTHESES = tuple(range(-7, 8))            # zero is a legal weight
WINDOW_FULL = (0, 24430)
WINDOW_L1 = (0, 10000)
WINDOW_L2 = (7000, 9500)
CLONE_M0, CLONE_SHIFT = 687194767, 4        # 1/s = 50 while profiling activations
L2_BIASES = [-24, -12, 0, 12, 24]
# zero included: without a template for v = 0 a zero weight cannot be recovered
L2_WEIGHTS = [0, 1, 2, 3, 4, 5, 6, 7, -1, -2, -3, -4, -5, -6, -7]


# ---------------------------------------------------------------- helpers ---

def _configs(given: list[Path]) -> list[tuple[Path, Config]]:
    """Expand directories to the YAML files inside, ordered by input column."""
    files: list[Path] = []
    for item in given:
        p = paths.existing(item, "config")
        files.extend(sorted(p.glob("*.yaml")) if p.is_dir() else [p])
    if not files:
        raise typer.BadParameter("no configs found")
    return sorted(((f, Config.load(f)) for f in files), key=lambda pair: pair[1].column)


def _recovered(results: Path):
    from .sweep import recovered_weights
    return recovered_weights(paths.existing(results, "layer-1 results"))


def _nonlinearity(params: Path):
    fit = json.loads(paths.existing(params, "activation results").read_text())["neurons"]
    ordered = sorted(fit, key=lambda n: n["neuron"])
    return [(n["inv_scale"], n["bias"]) for n in ordered]


def _layer2_weights(results: Path):
    import numpy as np
    return np.array(json.loads(paths.existing(results, "layer-2 results").read_text())["weights"])


def _header() -> Path:
    from .config import PACKAGE_ROOT
    return PACKAGE_ROOT / "firmware" / "source" / "network_config.h"


# --------------------------------------------------------------- capture ----

@app.command("capture-campaign")
def capture_campaign(config: Path = typer.Option(..., "--config", "-c"),
                     out: Path = typer.Option(None, "--out",
                                              help="override the config's campaign directory"),
                     count: int = typer.Option(1000, "--count", "-n"),
                     context: str = typer.Option("target", "--context",
                                                 help="the other nine columns: target|zero|random"),
                     seed: int = typer.Option(1, "--seed",
                                              help="draw for --context random"),
                     params: str = typer.Option("target", "--params",
                                                help="whose bias/requant: target|clone|bias|requant")):
    """Layer-1 profiling campaign: 8 flashes, the whole column varied each time (so v=w*x is covered)."""
    from .campaign import captures_for, column_for
    from .capture import Step, execute

    cfg = Config.load(paths.existing(config, "config"))
    CAPTURES = captures_for(cfg.hypotheses)
    where = paths.out(out) if out else cfg.profiling
    # "clone" is a device the attacker owns outright: he knows neither the
    # victim's biases nor its requantisation, so he flashes his own.
    # "bias" and "requant" change one of the two, to tell which one the
    # accumulator templates actually depend on.
    clone_bias = (("L1_B", (0,) * cfg.neurons),)
    clone_scale = (("L1_M0", (CLONE_M0,) * cfg.neurons),
                   ("L1_N", (CLONE_SHIFT,) * cfg.neurons))
    choices = {"target": (), "clone": clone_bias + clone_scale,
               "bias": clone_bias, "requant": clone_scale}
    if params not in choices:
        raise typer.BadParameter(f"unknown params {params!r}, expected {'|'.join(choices)}")
    arrays = choices[params]

    plan, manifest = [], {}
    for k in range(CAPTURES):
        values = column_for(k, cfg.neurons, CAPTURES)
        manifest[k] = values
        rows = _campaign_rows(cfg, values, context, seed)
        plan.append(Step(label=f"capture {k}", out=where / f"k{k}",
                         count=count, column=cfg.column, rows=rows, arrays=arrays,
                         note=f"column {cfg.column} = {values}"
                              + ("" if context == "target" else f", rest {context}")
                              + ("" if params == "target" else f", clone {params}")))

    with ui.Session("layer-1 profiling campaign",
                    subtitle=[f"column {cfg.column}, {CAPTURES} flashes x {count} traces",
                              f"other columns: {context}"
                              + (f" (seed {seed})" if context == "random" else ""),
                              f"into {where}"],
                    sources=paths.existing(config), hardware=True,
                    total_stages=CAPTURES) as s:
        execute(plan, s)
        (where / "manifest.txt").write_text(
            "".join(f"{k} {' '.join(map(str, v))}\n" for k, v in manifest.items()))
        (where / "context.txt").write_text(          # what the rest of the network held
            f"context {context}\nseed {seed}\ncolumn {cfg.column}\nparams {params}\n"
            + "".join(" ".join(map(str, row)) + "\n"
                      for _, _, row in plan[0].rows))
        s.done("campaign complete", artefact=where)


def _weight_rows(cfg: Config) -> list[list[int]]:
    """L1_W as it stands in the header."""
    import re
    from .firmware import patch_in_progress
    busy = patch_in_progress()
    if busy:                                     # a crashed run can leave it patched
        raise typer.BadParameter(
            f"network_config.h is patched by {busy}; a campaign built from it would "
            f"keep that campaign's weights as its context")
    text = cfg.firmware_config.read_text()
    block = re.search(r"L1_W\[NET_L1\]\[NET_INPUTS\]\s*=\s*\{(.*?)\};", text, re.S).group(1)
    return [[int(v) for v in row.split(",")] for row in re.findall(r"\{([^}]*)\}", block)]


def _row_with(cfg: Config, neuron: int, column: int, value: int) -> tuple[int, ...]:
    """One row of L1_W with a single entry replaced, read from the header."""
    row = _weight_rows(cfg)[neuron]
    row[column] = value
    return tuple(row)


def _campaign_rows(cfg: Config, values: list[int], context: str,
                   seed: int) -> tuple[tuple[str, int, tuple[int, ...]], ...]:
    """L1_W for one capture: the attacked column varied, the rest per `context`.

    "target" leaves the victim's own weights in place, which is the campaign the
    thesis measured and which needs write access to the victim. "zero" and
    "random" instead profile a device the attacker owns, so the context no longer
    matches the victim's - which is the assumption under test.
    """
    if context == "target":
        return tuple(("L1_W", o, _row_with(cfg, o, cfg.column, values[o]))
                     for o in range(cfg.neurons))
    if context not in ("zero", "random"):
        raise typer.BadParameter(f"unknown context {context!r}, expected target|zero|random")

    import random
    width = len(_weight_rows(cfg)[0])
    rng = random.Random(seed)                 # redrawn per capture: the context is constant
    rows = []
    for neuron in range(cfg.neurons):
        row = [0] * width if context == "zero" else [rng.randint(-7, 7) for _ in range(width)]
        row[cfg.column] = values[neuron]      # only the attacked weight varies across captures
        rows.append(("L1_W", neuron, tuple(row)))
    return tuple(rows)


@app.command("capture-joint")
def capture_joint(config: Path = typer.Option(..., "--config", "-c"),
                  out: Path = typer.Option(None, "--out"),
                  count: int = typer.Option(500, "--count", "-n"),
                  context: str = typer.Option("zero", "--context",
                                              help="the other nine columns: target|zero|random"),
                  seed: int = typer.Option(1, "--seed"),
                  params: str = typer.Option("clone", "--params",
                                             help="requantisation: clone (the attacker's own) "
                                                  "or target (to isolate it from the bias)")):
    """Joint (weight, bias) campaign on a device the attacker owns: sweep the bias, rotate the weight."""
    from .campaign import joint_schedule
    from .capture import Step, execute

    cfg = Config.load(paths.existing(config, "config"))
    where = paths.out(out) if out else cfg.profiling
    schedule = joint_schedule(cfg.neurons)

    plan = []
    for k, (bias, values) in enumerate(schedule):
        plan.append(Step(
            label=f"capture {k}", out=where / f"k{k}", count=count, column=cfg.column,
            rows=_campaign_rows(cfg, values, context, seed),
            # the attacker owns this device, so its requantisation is his own too
            arrays=(("L1_B", (bias,) * cfg.neurons),) + (
                () if params == "target" else
                (("L1_M0", (CLONE_M0,) * cfg.neurons),
                 ("L1_N", (CLONE_SHIFT,) * cfg.neurons))),
            note=f"b = {bias:+d}, column {cfg.column} = {values}, rest {context}"
                 f"{'' if params == 'target' else ', clone requant'}"))

    with ui.Session("joint (weight, bias) campaign",
                    subtitle=[f"column {cfg.column}, {len(plan)} flashes x {count} traces",
                              f"biases {schedule[0][0]:+d}..{schedule[-1][0]:+d}, "
                              f"other columns {context}",
                              f"into {where}"],
                    sources=paths.existing(config), hardware=True,
                    total_stages=len(plan)) as s:
        execute(plan, s)
        (where / "manifest.txt").write_text(
            "".join(f"{k} {' '.join(map(str, v))}\n"
                    for k, (_, v) in enumerate(schedule)))
        (where / "biases.txt").write_text(
            "".join(f"{k} {b}\n" for k, (b, _) in enumerate(schedule)))
        (where / "context.txt").write_text(
            f"context {context}\nseed {seed}\ncolumn {cfg.column}\nparams {params}\n"
            f"biases {' '.join(str(b) for b, _ in schedule)}\n")
        s.done("joint campaign complete", artefact=where)


@app.command("capture-attack")
def capture_attack(config: Path = typer.Option(..., "--config", "-c"),
                   count: int = typer.Option(1000, "--count", "-n")):
    """Layer-1 attack sets: real weights in place, one flash, only the input column changes."""
    from .capture import Step, execute

    loaded = _configs([config])
    pending = [c for _, c in loaded if not paths.has_traces(c.attack)]
    skipped = [c for _, c in loaded if paths.has_traces(c.attack)]

    with ui.Session("layer-1 attack sets",
                    subtitle=[f"{len(pending)} columns x {count} traces, one flash"],
                    sources=[p for p, _ in loaded], hardware=bool(pending),
                    total_stages=1 if pending else None) as s:
        if skipped:
            s.detail("already captured: " + ", ".join(f"column {c.column}" for c in skipped))
        if not pending:
            s.done("nothing to capture", ok=True)
            return
        execute([Step(label=f"column {c.column}", out=c.attack, count=count,
                      column=c.column) for c in pending], s)
        s.done(f"{len(pending)} attack sets captured")


@app.command("capture-sweep")
def capture_sweep(results: Path = typer.Option(..., "--from", help="layer-1 results.json"),
                  out: Path = typer.Option(..., "--out"),
                  count: int = typer.Option(3000, "--count", "-n"),
                  span: str = typer.Option("-60,420", "--span")):
    """Accumulator sweep (real params): inputs that drive every neuron across all 8 activations."""
    from .capture import Step, execute
    from .sweep import craft

    out = paths.out(out)
    lo, hi = (int(v) for v in span.split(","))
    vectors, accs = craft(_recovered(results), count, (lo, hi))
    reach = ", ".join(f"n{o}:{accs[:, o].min()}..{accs[:, o].max()}"
                      for o in range(accs.shape[1]))

    with ui.Session("accumulator sweep",
                    subtitle=[f"{count} traces into {out}", f"acc {reach}"],
                    sources=paths.existing(results), hardware=True,
                    total_stages=1) as s:
        execute([Step(label="sweep", out=out, count=count, vectors=vectors)], s)
        s.done("sweep captured", artefact=out)


@app.command("capture-activation")
def capture_activation(results: Path = typer.Option(..., "--from"),
                       out: Path = typer.Option(..., "--out"),
                       count: int = typer.Option(3000, "--count", "-n"),
                       m0: int = typer.Option(CLONE_M0, "--m0"),
                       shift: int = typer.Option(CLONE_SHIFT, "--shift")):
    """Activation profile on the clone with known (b=0, s): labels a on every trace. Same inputs as capture-sweep."""
    import numpy as np

    from .capture import Step, execute
    from .sweep import craft

    out = paths.out(out)
    vectors, accs = craft(_recovered(results), count)
    neurons = accs.shape[1]
    patches = (("L1_B", (0,) * neurons), ("L1_M0", (m0,) * neurons),
               ("L1_N", (shift,) * neurons))

    with ui.Session("activation profile (clone)",
                    subtitle=[f"{count} traces into {out}",
                              f"b = 0, 1/s = {2.0 ** (31 + shift) / m0:.2f}"],
                    sources=paths.existing(results), hardware=True,
                    total_stages=1) as s:
        execute([Step(label="profile", out=out, count=count, vectors=vectors,
                      arrays=patches,
                      note=f"clone: b = 0, 1/s = {2.0 ** (31 + shift) / m0:.2f}")], s)
        labels = np.clip((accs.astype(np.int64) * m0 + (1 << (31 + shift - 1)))
                         >> (31 + shift), 0, 7)
        np.savetxt(out / "activations.txt", labels, fmt="%d")
        (out / "profile.json").write_text(json.dumps(
            {"bias": 0, "m0": m0, "shift": shift,
             "inv_scale": 2.0 ** (31 + shift) / m0}, indent=2))
        s.done("activation profile captured", artefact=out)


@app.command("capture-layer2")
def capture_layer2(results: Path = typer.Option(..., "--from"),
                   params: Path = typer.Option(..., "--params"),
                   out: Path = typer.Option(..., "--out"),
                   count: int = typer.Option(1000, "--count", "-n"),
                   levels: int = typer.Option(4, "--levels"),
                   repeats: int = typer.Option(2, "--repeats"),
                   seed: int = typer.Option(0, "--seed")):
    """Layer-2 campaign: hidden hot spot, 14 weight values per input in random orders, then the attack set."""
    import numpy as np

    from .capture import Step, execute
    from .sweep import hidden_hotspot

    out = paths.out(out)
    weights = _recovered(results)
    vectors, tags = hidden_hotspot(weights, _nonlinearity(params), count, levels=levels)
    rng = np.random.default_rng(seed)
    schedule = np.stack([rng.permutation(np.tile(L2_WEIGHTS, repeats))
                         for _ in range(weights.shape[0])], axis=1)
    pairs = sorted({tuple(t) for t in tags})

    plan = [Step(label=f"capture {k}", out=out / f"k{k}", count=count, vectors=vectors,
                 rows=(("L2_W", 0, tuple(int(v) for v in row)),),
                 note=f"L2_W = {[int(v) for v in row]}")
            for k, row in enumerate(schedule)]
    plan.append(Step(label="attack set", out=out / "attack", count=count, vectors=vectors))

    with ui.Session("layer-2 campaign",
                    subtitle=[f"{len(schedule)} flashes + attack set, {count} traces each",
                              f"{len(pairs)} reachable (input, activation) pairs"],
                    sources=paths.existing(results), hardware=True,
                    total_stages=len(schedule) + 1) as s:
        out.mkdir(parents=True, exist_ok=True)
        np.savetxt(out / "tags.txt", tags, fmt="%d")
        execute(plan, s)
        (out / "manifest.txt").write_text("".join(
            f"{k} {' '.join(str(int(v)) for v in row)}\n" for k, row in enumerate(schedule)))
        s.done("layer-2 campaign complete", artefact=out)


@app.command("capture-l2bias")
def capture_l2bias(results: Path = typer.Option(..., "--from"),
                   out: Path = typer.Option(..., "--out"),
                   count: int = typer.Option(3000, "--count", "-n"),
                   values: str = typer.Option(",".join(map(str, L2_BIASES)), "--values")):
    """Layer-2 bias campaign: a spread of known biases flashed on the clone (one bias would not tile acc2+b2)."""
    from .capture import Step, execute
    from .sweep import craft

    out = paths.out(out)
    biases = [int(v) for v in values.split(",")]
    vectors, _ = craft(_recovered(results), count)
    plan = [Step(label=f"bias {b:+d}", out=out / f"b{i}", count=count, vectors=vectors,
                 arrays=(("L2_B", (b,)),), note=f"L2_B = {b:+d}")
            for i, b in enumerate(biases)]

    with ui.Session("layer-2 bias campaign",
                    subtitle=[f"{len(biases)} flashes x {count} traces, biases {biases}"],
                    sources=paths.existing(results), hardware=True,
                    total_stages=len(biases)) as s:
        out.mkdir(parents=True, exist_ok=True)
        execute(plan, s)
        (out / "manifest.txt").write_text(
            "".join(f"{i} {b}\n" for i, b in enumerate(biases)))
        s.done("bias campaign complete", artefact=out)


@app.command("new-target")
def new_target(seed: int = typer.Option(..., "--seed"),
               truth: Path = typer.Option(..., "--truth"),
               weight_min: int = typer.Option(-7, "--weight-min"),
               weight_max: int = typer.Option(7, "--weight-max"),
               flash_device: bool = typer.Option(True, "--flash/--no-flash")):
    """Write a fresh random network into the device (becomes the new pristine); truth saved for scoring only."""
    from .capture import session
    from .target import flash, generate, save_truth

    truth = paths.out(truth)
    model = generate(seed, weights=(weight_min, weight_max))
    with ui.Session(f"new target network (seed {seed})",
                    subtitle=[f"replaces the network on the device",
                              f"truth -> {truth}"],
                    sources=_header(), hardware=flash_device, total_stages=2) as s:
        s.stage("writing the header and rebuilding")
        hex_path = flash(model, s.detail)
        truth.parent.mkdir(parents=True, exist_ok=True)
        save_truth(model, truth)
        if flash_device:
            s.stage("flashing")
            with session(hex_path, s.detail):
                pass
        s.table(["parameter", "value"], [
            ["L1_W row 0", model["L1_W"][0]],
            ["L1_B", model["L1_B"]],
            ["L2_W", model["L2_W"]],
            ["L2_B", model["L2_B"]],
            ["1/scale", [round(v, 1) for v in model["inv_scale"]]],
        ])
        s.done("target written", artefact=truth)


@app.command("train-target")
def train_target(truth: Path = typer.Option(..., "--truth"),
                 seeds: int = typer.Option(10, "--seeds",
                                           help="train this many, flash the most accurate"),
                 flash_device: bool = typer.Option(True, "--flash/--no-flash")):
    """Train a target that USES its hidden layer (XOR of signs), then flash the most accurate. See notes/25-phase2.md."""
    from . import train as tr
    from .capture import session
    from .target import flash, save_truth

    truth = paths.out(truth)
    with ui.Session("train and flash a Phase-2 target",
                    subtitle=[f"XOR-of-signs, best of {seeds} seeds",
                              f"truth -> {truth}"],
                    sources=_header(), hardware=flash_device, total_stages=3) as s:
        s.stage(f"training {seeds} networks in the quantised forward model")
        best = None
        for seed in range(seeds):
            model = tr.train(seed=seed)
            ev = tr.evaluate(model, seed=seed)
            s.detail(f"seed {seed}: task {ev['task_accuracy']:.3f}, "
                     f"linear {ev['linear_accuracy']:.3f}, "
                     f"hidden usage {ev['hidden_usage']:.2f}")
            if best is None or ev["task_accuracy"] > best[1]["task_accuracy"]:
                best = (model, ev)
        model, ev = best

        s.stage("writing the header and rebuilding")
        hex_path = flash(model, s.detail)
        truth.parent.mkdir(parents=True, exist_ok=True)
        save_truth(model, truth)
        if flash_device:
            s.stage("flashing")
            with session(hex_path, s.detail):
                pass
        s.table(["property", "value"], [
            ["task accuracy (trained net)", f"{ev['task_accuracy']:.3f}"],
            ["linear-model baseline", f"{ev['linear_accuracy']:.3f}"],
            ["hidden activations off the rails", f"{ev['hidden_usage']:.3f}"],
            ["activation histogram 0..7", ev["activation_hist"]],
            ["L2_W", model["L2_W"]],
        ])
        s.done("Phase-2 target flashed", artefact=truth)


@app.command("phase2")
def phase2(recovered: Path = typer.Option(..., "--recovered", help="extract model.json"),
           truth: Path = typer.Option(..., "--truth", help="the trained target")):
    """Score a recovered Phase-2 model on the task's own inputs (where the hidden units sit on their thresholds)."""
    from . import train as tr

    rec = json.loads(paths.existing(recovered, "recovered model").read_text())
    tru = json.loads(paths.existing(truth, "truth").read_text())
    with ui.Session("Phase-2 evaluation on the task distribution",
                    subtitle=["recovered vs flashed network, XOR-of-signs inputs"],
                    hardware=False, total_stages=1) as s:
        s.stage("scoring on task inputs")
        rep = tr.task_report(tru, rec)
        s.table(["against the trained network", "result"], [
            ["trained net task accuracy", f"{rep['true_task_accuracy']:.3%}"],
            ["recovered net task accuracy", f"{rep['recovered_task_accuracy']:.3%}"],
            ["decision agreement on task", f"{rep['decision_agreement']:.3%}"],
            ["samples", rep["samples"]],
        ])
        s.done(f"decisions match on {rep['decision_agreement']:.3%} of task inputs")


# -------------------------------------------------------------- analysis ----

@app.command()
def layer(config: list[Path] = typer.Option(..., "--config", "-c"),
          profile_with: list[Path] = typer.Option([], "--profile", "-p",
                                                  help="vote across these campaigns")):
    """Recover layer-1 weights for every configured column; pass several campaigns with -p to vote."""
    from .attack import profile, recover, vote

    loaded = _configs(config)
    panel = [Config.load(paths.existing(p, "campaign config")) for p in profile_with]
    campaigns = {(c.profiling, c.prof_column) for c in (panel or [c for _, c in loaded])}

    with ui.Session("layer-1 weights",
                    subtitle=[f"{len(loaded)} columns, {len(campaigns)} campaign(s)"
                              + (", majority vote" if len(panel) > 1 else "")],
                    sources=[p for p, _ in loaded],
                    total_stages=len(loaded) + 1) as s:
        s.stage("building templates")
        cache: dict[tuple, object] = {}
        panel_profiles = [profile(c, s.sub) for c in panel]
        results, configs = [], []
        for _, cfg in loaded:
            # the knobs are part of the profile, not just the campaign it came from
            key = (cfg.profiling, cfg.prof_column, cfg.poi_method, cfg.template_key)
            if not panel and key not in cache:
                cache[key] = profile(cfg, s.sub)
            s.stage(f"column {cfg.column}")
            res = vote(panel_profiles, cfg, s.sub) if panel else recover(cache[key], cfg, s.sub)
            results.append(res)
            configs.append(cfg)

    neurons = configs[0].neurons
    s.table(["neuron"] + [f"x{c.column}" for c in configs],
            [[str(n)] + [_cell(res[n]) for res in results] for n in range(neurons)])
    split = [(c.column, r.neuron, r.votes) for c, res in zip(configs, results)
             for r in res if r.votes and r.agreement < len(r.votes)]
    for col, n, votes in split:
        ui.console.print(f"[dim]  * x{col} neuron {n}: votes "
                         + ", ".join(f"{v:+d}" for v in votes) + "[/dim]")

    report.write_layer(s.run, configs, results, panel or None)
    ok = sum(r.correct for res in results for r in res)
    total = sum(len(res) for res in results)
    s.done(f"{ok}/{total} weights recovered", ok=ok == total,
           artefact=s.run.report)
    raise typer.Exit(0 if ok == total else 1)


def _cell(r) -> str:
    text = f"{r.recovered:+d}" + ("*" if r.votes and r.agreement < len(r.votes) else "")
    if r.truth is None:
        return text
    return f"[green]{text}[/green]" if r.correct else f"[red]{text}[/red]"


@app.command()
def activation(results: Path = typer.Option(..., "--from"),
               profile_dir: Path = typer.Option(..., "--profile"),
               target_dir: Path = typer.Option(..., "--target"),
               count: int = typer.Option(3000, "--count", "-n")):
    """Recover per-neuron bias and scale by max-likelihood over (b, s) against the 8 activation templates."""
    import numpy as np

    from .activation import NeuronFit, fit_neuron, leak_points
    from .extract import L2_READS, POI1
    from .core.traces import load_traces

    profile_dir = paths.existing(profile_dir, "activation profile")
    target_dir = paths.existing(target_dir, "target sweep")
    weights = _recovered(results)
    labels = np.loadtxt(profile_dir / "activations.txt").astype(int)
    pin = np.loadtxt(profile_dir / "inputs.txt").astype(int)[:count]
    tin = np.loadtxt(target_dir / "inputs.txt").astype(int)[:count]
    if not (pin == tin).all():
        raise typer.BadParameter(
            "profile and target were captured with different inputs; the "
            "saturated activation classes will not match")

    neurons = weights.shape[0]
    with ui.Session("layer-1 bias and scale",
                    subtitle=[f"profile {profile_dir.name}, target {target_dir.name}",
                              f"{count} traces"],
                    sources=paths.existing(results), total_stages=2) as s:
        s.stage("loading sweeps")
        prof = load_traces(profile_dir, count, WINDOW_FULL, s.sub).astype(np.float64)
        tgt = load_traces(target_dir, count, WINDOW_FULL, s.sub).astype(np.float64)
        acc = (pin @ weights.T).astype(float)
        s.stage("fitting the activation model")
        inv_grid = np.arange(15.0, 80.01, 0.05)
        bias_grid = np.arange(-80.0, 80.01, 1.0)         # phase-2 biases reach -63
        fits = []
        for n in s.track(range(neurons), "neurons", total=neurons):
            allowed = np.zeros(prof.shape[1], bool)      # layer 2's reads of hidden_q only;
            allowed[L2_READS[0]:L2_READS[1]] = True       #   the acc region contaminates (b, s)
            pois = leak_points(prof, labels[:count, n], acc[:, n], allowed)
            inv, bias = fit_neuron(prof[:, pois], labels[:count, n], tgt[:, pois],
                                   acc[:, n], inv_grid, bias_grid)
            fits.append(NeuronFit(n, pois, inv, bias))

    s.table(["neuron", "POIs", "1/s", "scale", "bias"],
            [[f.neuron, len(f.pois), f"{f.inv_scale:.2f}", f"{f.scale:.5f}",
              f"{f.bias:+d}"] for f in fits])
    report.write_activation(s.run, fits, profile_dir, target_dir)
    s.done(f"{len(fits)} neurons fitted", artefact=s.run.report)


@app.command()
def layer2(data: Path = typer.Option(..., "--data"),
           count: int = typer.Option(1000, "--count", "-n")):
    """Recover layer-2 weights from a hidden-activation campaign (templates keyed on v; correlation cannot)."""
    import numpy as np

    from .layer2 import recover
    from .core.traces import ground_truth_l2, load_manifest, load_traces

    data = paths.existing(data, "layer-2 campaign")
    tags = np.loadtxt(data / "tags.txt").astype(int)
    manifest = load_manifest(data)
    truth = ground_truth_l2(_header()) if _header().exists() else None

    with ui.Session("layer-2 weights",
                    subtitle=[f"{len(manifest)} captures from {data.name}"],
                    sources=data / "manifest.txt", total_stages=2) as s:
        s.stage("loading the campaign")
        prof = {k: load_traces(data / f"k{k}", count, WINDOW_L2, s.sub)
                for k in s.track(sorted(manifest), "captures", total=len(manifest))}
        atk = load_traces(data / "attack", count, WINDOW_L2, s.sub)
        s.stage("scoring hypotheses")
        results, kept = recover(prof, atk, tags, manifest, HYPOTHESES, truth=truth)

    dropped = sorted(set(manifest) - set(kept))
    if dropped:
        ui.console.print(f"[yellow]  dropped glitched captures: {dropped}[/yellow]")
    s.table(["input", "POIs", "templates", "coverage", "recovered", "true", "margin", ""],
            [[r.index, len(r.pois), r.templates, f"{r.coverage:.0%}",
              f"{r.recovered:+d}", "-" if r.truth is None else f"{r.truth:+d}",
              f"{r.margin:,.0f}", "" if r.correct is None else ui.mark(r.correct)]
             for r in results])
    report.write_layer2(s.run, results, data, dropped)
    ok = sum(bool(r.correct) for r in results)
    s.done(f"{ok}/{len(results)} layer-2 weights recovered",
           ok=ok == len(results), artefact=s.run.report)
    raise typer.Exit(0 if ok == len(results) else 1)


@app.command()
def l2bias(results: Path = typer.Option(..., "--from"),
           params: Path = typer.Option(..., "--params"),
           weights2: Path = typer.Option(..., "--weights2"),
           data: Path = typer.Option(..., "--data"),
           target: Path = typer.Option(..., "--target"),
           count: int = typer.Option(3000, "--count", "-n")):
    """Recover the second layer's bias from a `capture-l2bias` profile."""
    import numpy as np

    from .layer2 import recover_bias
    from .sweep import craft
    from .core.traces import load_traces

    data = paths.existing(data, "bias campaign")
    target = paths.existing(target, "target sweep")
    flashed = {int(l.split()[0]): int(l.split()[1])
               for l in (data / "manifest.txt").read_text().splitlines()}
    rec = _nonlinearity(params)
    _, accs = craft(_recovered(results), count)
    A = np.stack([np.clip(np.floor((accs[:, o] + b) / inv + 0.5), 0, 7)
                  for o, (inv, b) in enumerate(rec)], 1).astype(int)
    acc2 = (A @ _layer2_weights(weights2)).astype(np.int64)

    with ui.Session("layer-2 bias",
                    subtitle=[f"profiling biases {sorted(flashed.values())}"],
                    sources=data / "manifest.txt", total_stages=2) as s:
        s.stage("loading the campaign")
        prof = {i: load_traces(data / f"b{i}", count, WINDOW_L2, s.sub)
                for i in s.track(sorted(flashed), "captures", total=len(flashed))}
        atk = load_traces(target, count, WINDOW_L2, s.sub)
        s.stage("scoring hypotheses")
        bias, _ = recover_bias(prof, flashed, atk, acc2)

    s.table(["parameter", "value"], [["layer-2 bias", f"{bias:+d}"]])
    s.run.results.write_text(json.dumps({"bias": bias}, indent=2))
    s.run.report.write_text(
        f"# Layer 2 bias\n\nRecovered **{bias:+d}**.\n\n"
        f"- profiling biases: {sorted(flashed.values())}\n"
        f"- the intermediate is `acc2 + b2`; one profiling bias is not enough,\n"
        f"  a hypothesis shifts the value out of the profiled set.\n")
    s.done(f"layer-2 bias {bias:+d}", artefact=s.run.report)


@app.command()
def pois(config: Path = typer.Option(..., "--config", "-c"),
         tolerance: int = typer.Option(10, "--tolerance",
                                       help="samples within which two methods agree")):
    """Where SNR and TVLA each put the neurons' leak points, and whether they agree."""
    from .attack import POI_METHODS, load_campaign
    from .core.poi import assign_pois

    cfg = Config.load(paths.existing(config, "config"))
    with ui.Session("points of interest",
                    subtitle=[f"campaign {cfg.profiling.name}, column {cfg.prof_column}",
                              "SNR over |v| against Welch t, pooled and within capture"],
                    sources=paths.existing(config),
                    total_stages=1 + len(POI_METHODS)) as s:
        manifest, captures, traces, inputs = load_campaign(cfg, s)
        chosen = {}
        for name, locate in POI_METHODS.items():
            s.stage(f"{name} profile per neuron")
            profiles = {n: locate(traces, inputs, [manifest[k][n] for k in captures])
                        for n in range(cfg.neurons)}
            chosen[name] = (assign_pois(profiles, cfg.poi_separation), profiles)

    names = list(POI_METHODS)
    s.table(["neuron"] + names + [f"gap to {names[0]}"],
            [[str(n)] + [f"{chosen[m][0][n]} ({chosen[m][1][n][chosen[m][0][n]]:.1f})"
                         for m in names]
             + [", ".join(str(abs(chosen[m][0][n] - chosen[names[0]][0][n]))
                          for m in names[1:])]
             for n in range(cfg.neurons)])
    reference = chosen[names[0]][0]
    for m in names[1:]:
        agree = sum(abs(a - b) <= tolerance for a, b in zip(chosen[m][0], reference))
        ui.console.print(f"[dim]  {m}: {agree}/{cfg.neurons} neurons within "
                         f"{tolerance} samples of {names[0]}[/dim]")
    s.done("sample choices compared")


@app.command()
def joint(config: Path = typer.Option(..., "--config", "-c"),
          bias_range: int = typer.Option(64, "--bias-range",
                                         help="hypotheses span -R..R")):
    """Recover (weight, bias) per neuron from a joint campaign: nothing of the victim's assumed."""
    import numpy as np

    from . import joint as jt
    from .core.poi import assign_pois
    from .core.traces import ground_truth, ground_truth_bias, load_inputs, load_manifest, load_traces

    cfg = Config.load(paths.existing(config, "config"))
    biases = {int(line.split()[0]): int(line.split()[1])
              for line in (cfg.profiling / "biases.txt").read_text().splitlines()}
    manifest = load_manifest(cfg.profiling)
    captures = sorted(manifest)

    with ui.Session("joint (weight, bias) recovery",
                    subtitle=[f"column {cfg.column}, {len(captures)} captures",
                              f"hypotheses: 15 weights x {2 * bias_range + 1} biases"],
                    sources=paths.existing(config), total_stages=3) as s:
        s.stage(f"loading {len(captures)} captures from {cfg.profiling.name}")
        traces, inputs = [], []
        for k in captures:
            folder = cfg.profiling / f"k{k}"
            traces.append(load_traces(folder, cfg.profiling_traces, cfg.window,
                                      s.sub, mmap=True))
            inputs.append(load_inputs(folder, cfg.profiling_traces, cfg.prof_column))

        s.stage("locating each neuron's accumulate")
        accs = {n: jt.accumulators(inputs, [manifest[k][n] for k in captures],
                                   [biases[k] for k in captures])
                for n in range(cfg.neurons)}
        profiles = {n: jt.acc_profile(traces, accs[n]) for n in range(cfg.neurons)}
        pois = assign_pois(profiles, cfg.poi_separation)
        s.detail(f"points of interest, in execution order: {pois}")

        s.stage("building accumulator templates and scoring (w, b)")
        templates, attack_leak = [], []
        attack = load_traces(cfg.attack, cfg.attack_traces, cfg.window, s.sub)
        attack_inputs = load_inputs(cfg.attack, cfg.attack_traces, cfg.column)
        for n in range(cfg.neurons):
            values = np.concatenate(accs[n])
            leakage = np.concatenate([t[:, pois[n]].astype(np.float64) for t in traces])
            templates.append(jt.build(values, leakage))
            attack_leak.append(attack[:, pois[n]].astype(np.float64))
        results = jt.recover(templates, attack_leak, pois, attack_inputs,
                             range(-7, 8), range(-bias_range, bias_range + 1))

    truth_w = ground_truth(cfg.firmware_config, cfg.column)
    truth_b = ground_truth_bias(cfg.firmware_config)
    rows = []
    for r in results:
        ok_w, ok_b = r.weight == truth_w[r.neuron], r.bias == truth_b[r.neuron]
        rows.append([str(r.neuron),
                     f"[{'green' if ok_w else 'red'}]{r.weight:+d}[/]",
                     f"{truth_w[r.neuron]:+d}",
                     f"[{'green' if ok_b else 'red'}]{r.bias:+d}[/]",
                     f"{truth_b[r.neuron]:+d}",
                     f"{r.margin:.0f}", f"{r.covered:.2f}"])
    s.table(["neuron", "w", "true w", "b", "true b", "margin", "covered"], rows)

    ok_w = sum(r.weight == truth_w[r.neuron] for r in results)
    ok_b = sum(r.bias == truth_b[r.neuron] for r in results)
    s.done(f"{ok_w}/{len(results)} weights, {ok_b}/{len(results)} biases",
           ok=ok_w == len(results))
    raise typer.Exit(0 if ok_w == len(results) else 1)


@app.command()
def transfer(config: list[Path] = typer.Option(..., "--config", "-c")):
    """Cross-profile every campaign against every attack set: does one column's templates recover another?"""
    from dataclasses import replace

    from .attack import profile, recover

    loaded = _configs(config)
    columns = [c.column for _, c in loaded]
    with ui.Session("template transfer",
                    subtitle=[f"{len(columns)}x{len(columns)} matrix over columns {columns}"],
                    sources=[p for p, _ in loaded],
                    total_stages=len(columns) + 1) as s:
        s.stage("building one profile per campaign")
        profiles = {c.column: profile(c, s.sub) for _, c in loaded}
        by_column = {c.column: c for _, c in loaded}
        grid = {}
        for p in columns:
            s.stage(f"campaign x{p} against every attack set")
            for a in columns:
                res = recover(profiles[p], replace(by_column[a], profiling_column=p), s.sub)
                grid[(p, a)] = (sum(r.correct for r in res), res)

    s.table(["profiling \\ attack"] + [f"x{a}" for a in columns],
            [[f"x{p}"] + [f"{grid[(p, a)][0]}/{len(grid[(p, a)][1])}" for a in columns]
             for p in columns])
    report.write_transfer(s.run, columns, grid)
    off = [v for (p, a), v in grid.items() if p != a]
    perfect = sum(ok == len(res) for ok, res in off)
    s.done(f"{perfect}/{len(off)} transfers recovered every weight",
           ok=perfect == len(off), artefact=s.run.report)
    raise typer.Exit(0 if perfect == len(off) else 1)


@app.command()
def extract(campaign: list[str] = typer.Option(..., "--campaign",
                                               help="DIR:COLUMN, repeatable; several are voted"),
            work: Path = typer.Option(..., "--work"),
            truth: Path = typer.Option(None, "--truth", help="known network, scoring only"),
            attack_traces: int = typer.Option(1000, "--attack-traces"),
            sweep_traces: int = typer.Option(3000, "--sweep-traces"),
            l2_traces: int = typer.Option(1000, "--l2-traces"),
            l2_repeats: int = typer.Option(2, "--l2-repeats"),
            span: str = typer.Option("-60,420", "--span",
                                     help="accumulator sweep window; use a symmetric "
                                          "span (e.g. -350,350) when W1 rows are "
                                          "sign-flipped pairs, or the shared window "
                                          "collapses to saturation"),
            offline: bool = typer.Option(False, "--offline",
                                         help="refuse to touch the device")):
    """Extract a whole 10-6-1 network: captures what is missing, reuses what is not."""
    import numpy as np

    from . import extract as ex
    from .capture import Step, execute
    from .sweep import craft, hidden_hotspot

    campaigns = []
    for item in campaign:
        directory, _, column = item.partition(":")
        if not column:
            raise typer.BadParameter(f"expected DIR:COLUMN, got {item!r}")
        campaigns.append((paths.existing(directory, "layer-1 campaign"), int(column)))
    work = paths.out(work)
    work.mkdir(parents=True, exist_ok=True)
    truth = paths.existing(truth, "truth") if truth else None

    def need(path: Path) -> bool:
        if paths.has_traces(path):
            return False
        if offline:
            raise typer.BadParameter(f"--offline but {path} has no traces")
        return True

    with ui.Session("full extraction",
                    subtitle=[f"{len(campaigns)} campaign(s): "
                              + ", ".join(f"{d.name}:x{c}" for d, c in campaigns)
                              + (", majority vote" if len(campaigns) > 1 else ""),
                              f"work {work}"],
                    sources=[d / "manifest.txt" for d, _ in campaigns],
                    total_stages=8) as s:
        cols = {c: work / f"attack_c{c}" for c in range(10)}
        todo = [c for c in cols if need(cols[c])]
        s.stage(f"layer-1 attack sets ({len(todo)} to capture, {10 - len(todo)} on disk)")
        if todo:
            execute([Step(label=f"column {c}", out=cols[c], count=attack_traces, column=c)
                     for c in todo], s.sub)

        s.stage("recovering layer-1 weights")
        W1 = ex.layer1_weights(campaigns, cols, _header(),
                               min(300, attack_traces), s.sub)
        W1a = np.array(W1)
        s.detail(f"W1 = {W1}")

        sweep_lo, sweep_hi = (int(v) for v in span.split(","))
        vectors, accs = craft(W1a, sweep_traces, (sweep_lo, sweep_hi))
        sweep, actdir = work / "sweep", work / "act_profile"
        s.stage("accumulator sweep and activation profile")
        if need(sweep):
            execute([Step(label="sweep", out=sweep, count=sweep_traces,
                          vectors=vectors)], s.sub)
        if need(actdir):
            execute([Step(label="clone profile", out=actdir, count=sweep_traces,
                          vectors=vectors,
                          arrays=(("L1_B", (0,) * 6), ("L1_M0", (ex.CLONE_M0,) * 6),
                                  ("L1_N", (ex.CLONE_SHIFT,) * 6)),
                          note="clone: b = 0, 1/s = 50")], s.sub)
            labels = np.clip((accs.astype(np.int64) * ex.CLONE_M0
                              + (1 << (31 + ex.CLONE_SHIFT - 1))) >> (31 + ex.CLONE_SHIFT), 0, 7)
            np.savetxt(actdir / "activations.txt", labels, fmt="%d")

        s.stage("recovering layer-1 bias and scale")
        b1, s1 = ex.layer1_nonlinearity(actdir, sweep, W1a, sweep_traces, s.sub)
        s.detail(f"b1 = {b1}, 1/s = {[round(v, 2) for v in s1]}")

        l2dir = work / "layer2"
        s.stage("layer-2 campaign")
        if need(l2dir / "attack"):
            hot, tags = hidden_hotspot(W1a, list(zip(s1, b1)), l2_traces)
            rng = np.random.default_rng(0)
            schedule = np.stack([rng.permutation(np.tile(L2_WEIGHTS, l2_repeats))
                                 for _ in range(6)], axis=1)
            l2dir.mkdir(parents=True, exist_ok=True)
            np.savetxt(l2dir / "tags.txt", tags, fmt="%d")
            plan = [Step(label=f"capture {k}", out=l2dir / f"k{k}", count=l2_traces,
                         vectors=hot, rows=(("L2_W", 0, tuple(int(v) for v in row)),),
                         note=f"L2_W = {[int(v) for v in row]}")
                    for k, row in enumerate(schedule)]
            plan.append(Step(label="attack set", out=l2dir / "attack",
                             count=l2_traces, vectors=hot))
            execute(plan, s.sub)
            (l2dir / "manifest.txt").write_text("".join(
                f"{k} {' '.join(str(int(v)) for v in row)}\n"
                for k, row in enumerate(schedule)))

        s.stage("recovering layer-2 weights")
        W2 = ex.layer2_weights(l2dir, l2_traces, s.sub)
        s.detail(f"W2 = {W2}")

        bdir = work / "l2bias"
        s.stage("layer-2 bias campaign")
        if need(bdir / "b0"):
            bdir.mkdir(parents=True, exist_ok=True)
            execute([Step(label=f"bias {b:+d}", out=bdir / f"b{i}", count=sweep_traces,
                          vectors=vectors, arrays=(("L2_B", (b,)),),
                          note=f"L2_B = {b:+d}")
                     for i, b in enumerate(ex.L2_BIASES)], s.sub)
            (bdir / "manifest.txt").write_text(
                "".join(f"{i} {b}\n" for i, b in enumerate(ex.L2_BIASES)))

        s.stage("recovering layer-2 bias")
        A = np.stack([np.clip(np.floor((accs[:, o] + b) / inv + 0.5), 0, 7)
                      for o, (inv, b) in enumerate(zip(s1, b1))], 1).astype(int)
        b2 = ex.layer2_bias(bdir, sweep, (A @ np.array(W2)).astype(np.int64),
                            sweep_traces, s.sub)
        s.detail(f"b2 = {b2}")

    model = ex.Model(l1_w=W1, l1_bias=b1, l1_inv_scale=s1, l2_w=W2, l2_bias=b2)
    (s.run.root / "model.json").write_text(model.to_json())
    s.table(["neuron"] + [f"x{c}" for c in range(len(W1[0]))] + ["bias", "1/scale"],
            [[n] + [f"{v:+d}" for v in W1[n]] + [f"{b1[n]:+d}", f"{s1[n]:.2f}"]
             for n in range(len(W1))])
    s.table(["layer 2"] + [f"a{n}" for n in range(len(W2))] + ["bias"],
            [["weights"] + [f"{v:+d}" for v in W2] + [f"{b2:+d}"]])

    card = ex.score(model, json.loads(truth.read_text())) if truth else None
    report.write_extraction(s.run, model, card, truth)
    if card:
        s.table(["against the known network", "result"], [
            ["layer-1 weights", f"{card['l1_weights']}/{card['l1_weights_total']}"],
            ["layer-1 biases exact", f"{card['l1_bias_exact']}/6"],
            ["layer-2 weights", f"{card['l2_weights']}/{card['l2_weights_total']}"],
            ["layer-2 bias exact", "yes" if card["l2_bias_exact"] else "no"],
            ["hidden vector exact", f"{card['hidden_vector_exact']:.3%}"],
            ["decision agreement", f"{card['decision_agreement']:.3%}"]])
        s.done(f"decisions match on {card['decision_agreement']:.3%} of inputs",
               artefact=s.run.root / "model.json")
    else:
        s.done("extraction complete", artefact=s.run.root / "model.json")


# ------------------------------------------------------------------ info ----

@app.command()
def status(config: list[Path] = typer.Option([], "--config", "-c"),
           work: Path = typer.Option(None, "--work")):
    """What data exists, and what the last run of each stage said."""
    from . import runs
    from .core.traces import ground_truth

    ui.banner("pipeline status")
    if config:
        rows = []
        for _, cfg in _configs(config):
            try:
                truth = (", ".join(f"{w:+d}" for w in ground_truth(cfg.firmware_config, cfg.column))
                         if cfg.firmware_config.exists() else "-")
            except RuntimeError:                 # a capture holds the header
                truth = "[yellow]capture running[/yellow]"
            rows.append([f"column {cfg.column}", paths.traces_in(cfg.attack),
                         len(list(cfg.profiling.glob("k*"))), truth])
        ui.console.print("")
        ui.table(["target", "attack traces", "campaign captures", "true weights"], rows)
    if work:
        work = paths.out(work)
        rows = [[f"attack_c{c}", paths.traces_in(work / f"attack_c{c}") or "-"]
                for c in range(10)]
        rows += [[name, paths.traces_in(work / name) or "-"]
                 for name in ("sweep", "act_profile", "layer2/attack", "l2bias/b0")]
        ui.console.print(f"\n[bold]{work}[/bold]")
        ui.table(["stage", "traces"], rows)

    ui.console.print("\n[bold]recent runs[/bold]")
    recent = sorted((runs.PACKAGE_ROOT / "runs").glob("*/"), reverse=True)[:8]
    rows = []
    for r in recent:
        res = r / "results.json"
        summary = "-"
        if res.exists():
            try:
                data = json.loads(res.read_text())
                summary = (f"{data['recovered']}/{data['total']}" if "recovered" in data
                           else next((f"{k} = {v}" for k, v in data.items()
                                      if isinstance(v, (int, float))), "done"))
            except Exception:
                summary = "unreadable"
        rows.append([r.name, summary])
    ui.table(["run", "result"], rows)




# ------------------------------------------------------- setup and doctor ---
# The six-verb surface: setup / doctor / capture / run / check / show. The
# CW-Lite commands above predate it and are being replaced target by target.

@app.command("setup")
def setup_cmd(
    device: str = typer.Option(None, "--device", help="capture hardware"),
    target: str = typer.Option(None, "--target", help="what the device computes"),
    method: str = typer.Option(None, "--method", help="attack algorithm"),
    name: str = typer.Option(None, "--name", help="what to call this setup"),
    data: str = typer.Option("data", "--data", help="trace root inside the package"),
):
    """Choose device, target and method, and make the result the active setup."""
    from .core.methods import methods as method_registry
    from .devices import devices as device_registry
    from .setup import Setup, available
    from .targets import targets as target_registry

    def choose(registry, given, what):
        if given is not None:
            if given not in registry:
                raise typer.BadParameter(
                    f"unknown {what} {given!r}; available: {', '.join(registry.names())}")
            return given
        ui.console.print(f"\n[bold]{what}[/bold]")
        options = registry.summaries()
        for i, (key, summary) in enumerate(options.items(), 1):
            ui.console.print(f"  {i}. [cyan]{key}[/cyan]  [dim]{summary}[/dim]")
        keys = list(options)
        pick = typer.prompt(f"select {what} [1-{len(keys)}]", default="1")
        try:
            return keys[int(pick) - 1] if pick.isdigit() else pick
        except (ValueError, IndexError):
            raise typer.BadParameter(f"not a valid {what} selection: {pick!r}")

    chosen_device = choose(device_registry, device, "device")
    chosen_target = choose(target_registry, target, "target")
    chosen_method = choose(method_registry, method, "method")
    chosen_name = name or typer.prompt("name for this setup", default=chosen_target)

    saved = Setup(name=chosen_name, device=chosen_device, target=chosen_target,
                  method=chosen_method, data=data)
    saved.save(make_active=True)
    ui.console.print()
    ui.table(["field", "value"], [[k, v] for k, v in saved.describe()])
    ui.console.print(f"\n[green]saved[/green] {ui.short(saved.path)} and made it active")
    ui.console.print(f"[dim]setups: {', '.join(available())}[/dim]")


@app.command("use")
def use_cmd(name: str = typer.Argument(..., help="setup to activate")):
    """Switch the active setup."""
    from .setup import use
    setup = use(name)
    ui.table(["field", "value"], [[k, v] for k, v in setup.describe()])


@app.command("doctor")
def doctor_cmd(
    setup_name: str = typer.Option(None, "--setup", help="setup to check"),
    board: bool = typer.Option(True, "--board/--no-board",
                               help="flash and run the target's known answers"),
):
    """Check that device, toolchain, firmware codegen and target all work."""
    from . import doctor as checks
    from .setup import Setup

    setup = Setup.load(setup_name) if setup_name else Setup.active()
    device, target, _ = setup.build()

    ui.banner("doctor", [f"{setup.name}: {setup.device} / {setup.target}"])
    binary = target.toolchain() if hasattr(target, 'toolchain') else 'arm-none-eabi-gcc'
    results = [checks.toolchain(binary), checks.scope_present()]
    if hasattr(target, "listings"):
        from .targets.husky_mnist import HEADER, PRISTINE
        results.append(checks.pristine_matches_live(HEADER, PRISTINE))

    try:
        target.build()
        built, reference = target.listings()
        results.append(checks.codegen_unchanged(built, reference))
    except Exception as exc:                                    # noqa: BLE001
        results.append(checks.Check("codegen", False, f"build failed: {exc}"))

    if board and all(c.ok for c in results):
        results.append(checks.known_answers(target, device, target.reference_cases()))
    elif board:
        results.append(checks.Check("known answers", False,
                                    "skipped: an earlier check failed"))

    ui.table(["check", "", "detail"],
             [[c.name, ui.mark(c.ok), c.detail] for c in results])
    ok = all(c.ok for c in results)
    ui.console.print(f"\n{'[green]ready[/green]' if ok else '[red]not ready[/red]'}")
    raise typer.Exit(0 if ok else 1)


@app.command("show")
def show_cmd(what: str = typer.Argument("status", help="status | setups | units | data")):
    """Inspect the active setup, the available setups, units or captured data."""
    from .core.provenance import Stamp
    from .setup import Setup, active_name, available

    if what == "setups":
        rows = [[n + (" [green](active)[/green]" if n == active_name() else "")]
                for n in available()]
        ui.table(["setup"], rows or [["none yet - run `siphon setup`"]])
        return

    setup = Setup.active()
    if what == "status":
        ui.table(["field", "value"], [[k, v] for k, v in setup.describe()])
        return
    if what == "units":
        _, target, _ = setup.build()
        units = target.units()
        ui.console.print(f"{len(units)} units: {units[0].label} .. {units[-1].label}")
        ui.console.print(f"[dim]hypotheses per unit: {len(units[0].hypotheses)}[/dim]")
        return
    if what == "data":
        root = setup.data_root
        rows = []
        for folder in sorted(p for p in root.glob("*/") if p.is_dir()):
            stamp = Stamp.read(folder)
            npy = folder / "traces.npy"
            traces = (__import__("numpy").load(npy, mmap_mode="r").shape[0]
                      if npy.exists() else len(list(folder.glob("trace_*.txt"))))
            rows.append([folder.name, str(traces),
                         stamp.target if stamp else "[yellow]unstamped[/yellow]",
                         stamp.firmware if stamp else "-"])
        ui.table(["directory", "traces", "target", "firmware"],
                 rows or [["no data yet", "-", "-", "-"]])
        return
    raise typer.BadParameter(f"unknown subject {what!r}")


@app.command("capture")
def capture_cmd(
    stage: str = typer.Argument(..., help="profile | attack | spread | bias"),
    units: str = typer.Option("0", "--units", help="e.g. 0 | 0,1,61 | :32 | all"),
    traces: int = typer.Option(500, "--traces"),
    values: str = typer.Option("0:127", "--values",
                               help="profile only: flashed weights, lo:hi or a list"),
    context: str = typer.Option("target", "--context",
                                help="other weights: target | random | zero"),
    context_sets: int = typer.Option(4, "--context-sets",
                                     help="how many distinct random sets"),
    crossed: bool = typer.Option(False, "--crossed",
                                 help="capture every weight value under EVERY set, so "
                                      "the set is decorrelated from the weight"),
    seed: int = typer.Option(0, "--seed"),
    resume: bool = typer.Option(False, "--resume",
                                help="skip captures already on disk whose stamp "
                                     "matches, for a campaign that was interrupted"),
    tag: str = typer.Option("clone", "--tag",
                            help="spread only: names the campaign directory"),
    per_value: int = typer.Option(0, "--per-value",
                                  help="spread only: probe this many indices per "
                                       "distinct flashed weight, instead of --units"),
    span: int = typer.Option(0, "--span",
                             help="spread only: confine the covering weight set "
                                  "to the first N indices, leaving the rest of "
                                  "the loop as legal points for all of them"),
    per_class: int = typer.Option(35, "--per-class",
                                  help="bias only: traces per accumulator value. "
                                       "35 is the measured floor on this target"),
    bias_span: int = typer.Option(16256, "--bias-span",
                                  help="bias only: half-width the probes need, "
                                       "max|w|*max|q| (128*127 for HOT_SPOT)"),
    per_block: int = typer.Option(2, "--per-block",
                                  help="bias only: flashed biases per compatible "
                                       "256-wide block. Only values sharing the "
                                       "victim's block compile to the same "
                                       "instructions"),
    link_index: int = typer.Option(1, "--link-index",
                                   help="bias only: a second probed index, flashed "
                                        "at --link-weight, whose wide-range keys "
                                        "link distant flashes directly"),
    link_weight: int = typer.Option(127, "--link-weight"),
    filler: str = typer.Option("random", "--filler",
                               help="bias only: what the 782 non-probed weights "
                                    "hold - 'random' (one fixed dense set, as "
                                    "spread7 used) or 'zero'. With the inputs "
                                    "zeroed the accumulator is the same either "
                                    "way, but the loop loads all 784 and only "
                                    "the dense campaigns recover"),
    bias_blind: int = typer.Option(2048, "--bias-blind",
                                   help="bias only: extra margin, so the victim's "
                                        "bias is searched rather than pinned"),
    setup_name: str = typer.Option(None, "--setup"),
):
    """Capture traces from the device: `profile` flashes known weights, `attack` does not."""
    from . import capture_plan
    from .setup import Setup

    setup = Setup.load(setup_name) if setup_name else Setup.active()
    device, target, _ = setup.build()
    chosen = _units(target, units)

    if stage == "profile":
        if len(chosen) != 1:
            raise typer.BadParameter("profile attacks one unit at a time")
        flashed = _values(values)
        plan = capture_plan.profile_plan(target, chosen[0], flashed, traces,
                                         setup.data_root, resume=resume)
        if context != "target":
            # The other 783 weights are not the victim's. With the inputs zeroed
            # they multiply by zero, so they should not matter - but they are
            # still loaded every iteration, so this is measured, not assumed.
            import numpy as np
            rng = np.random.default_rng(seed)
            index = chosen[0].id[0]
            sets = [ {i: 0 for i in range(784) if i != index} if context == "zero"
                     else {i: int(v) for i, v in
                           enumerate(rng.integers(-128, 128, 784)) if i != index}
                     for _ in range(max(1, context_sets)) ]
            if crossed:
                # Every value under every set. Rotating one set per capture ties
                # the set to the weight value one-to-one, which is the same
                # confound as the layer-2 Latin square on the CW-Lite: "depends
                # on my weight" and "depends on the set" become numerically
                # identical. Crossing them is the only way to ask the question.
                import copy
                crossed_plan = []
                for n, capture in enumerate(plan):
                    for k, ctx in enumerate(sets):
                        c = copy.deepcopy(capture)
                        c.flash["weights"] = {**ctx, **capture.flash["weights"]}
                        c.out = c.out.parent / f"{c.out.name}_s{k}"
                        c.label += f" [set {k}]"
                        crossed_plan.append(c)
                plan = crossed_plan
            else:
                for n, capture in enumerate(plan):
                    capture.flash["weights"] = {**sets[n % len(sets)],
                                                **capture.flash["weights"]}
                    capture.label += f" [{context} set {n % len(sets)}]"
    elif stage == "attack":
        plan = capture_plan.attack_plan(target, chosen, traces, setup.data_root)
    elif stage == "spread":
        # One flash, many probed indices. The weight set is ours, so it is
        # recorded here rather than read off the device.
        weights = capture_plan.spread_weights(len(target.units()), seed=seed,
                                              span=span or None)
        if per_value:
            wanted = set(capture_plan.spread_probes(weights, per_value, seed,
                                                    span=span or None))
            chosen = [u for u in target.units() if u.id[0] in wanted]
        plan = capture_plan.spread_plan(target, chosen, traces, setup.data_root,
                                        weights, tag)
    elif stage == "bias":
        # The bias is SWEPT and becomes part of the hypothesis, so the campaign
        # uses nothing of the victim: our weights (a single 1), our zero image,
        # our bias. See capture_plan.bias_plan.
        if len(chosen) != 1:
            raise typer.BadParameter("the bias sweep profiles one index at a time")
        index = chosen[0].id[0]
        center = target.truth()["corrected_bias"] if context == "target" else 0
        levels = capture_plan.blocked_levels(center, bias_span + bias_blind,
                                             per_block)
        from .targets.husky_mnist import HOT_SPOT
        plan = capture_plan.bias_plan(target, index, levels, per_class,
                                      setup.data_root, tag,
                                      inputs=len(target.units()), seed=seed,
                                      link_index=link_index if link_index >= 0 else None,
                                      link_weight=link_weight,
                                      link_values=HOT_SPOT, link_per_class=per_class,
                                      filler=filler)
    else:
        raise typer.BadParameter("stage must be 'profile', 'attack', 'spread' or 'bias'")

    with ui.Session(f"capture {stage}",
                    subtitle=[f"{setup.name}: {setup.device} / {setup.target}",
                              f"{len(plan)} captures x {traces} traces"],
                    total_stages=len(plan)) as s:
        capture_plan.run(plan, device, target, setup.name, s.sub, resume=resume)
        s.done(f"{sum(c.traces for c in plan)} traces into {ui.short(setup.data_root)}",
               ok=True)


def _units(target, selector: str):
    """Resolve a unit selector: "all", ":32", "0,1,61", "0"."""
    everything = target.units()
    if selector == "all":
        return everything
    if selector.startswith(":"):
        return everything[:int(selector[1:])]
    wanted = [int(v) for v in selector.split(",") if v.strip()]
    by_id = {u.id[0]: u for u in everything}
    missing = [w for w in wanted if w not in by_id]
    if missing:
        raise typer.BadParameter(f"no such unit(s): {missing}")
    return [by_id[w] for w in wanted]


def _values(spec: str) -> list[int]:
    """Flashed weight values: "0:127" or "0,1,2,-3"."""
    if ":" in spec:
        lo, hi = (int(v) for v in spec.split(":"))
        return list(range(lo, hi + 1))
    return [int(v) for v in spec.split(",") if v.strip()]


@app.command("run")
def run_cmd(
    units: str = typer.Option("0", "--units", help="e.g. 0 | 0,1,61 | :32 | all"),
    points: int = typer.Option(5, "--points", help="POIs per unit"),
    spacing: int = typer.Option(4, "--spacing"),
    traces: int = typer.Option(None, "--traces", help="attack traces to use"),
    profiling_traces: int = typer.Option(None, "--profiling-traces"),
    method_name: str = typer.Option(None, "--method", help="override the setup's method"),
    force: bool = typer.Option(False, "--force", help="score despite a stamp mismatch"),
    region: str = typer.Option(None, "--region",
                               help="override the POI search span, lo:hi"),
    pois: str = typer.Option(None, "--pois",
                             help="force these samples as the POIs, e.g. 264,268,660"),
    setup_name: str = typer.Option(None, "--setup"),
):
    """Recover the attacked weights from captured profile and attack traces."""
    import numpy as np
    from .core import dataset
    from .core.methods import methods as method_registry
    from .core.provenance import Stamp, require_match
    from .setup import Setup

    setup = Setup.load(setup_name) if setup_name else Setup.active()
    device, target, method = setup.build()
    if method_name:
        method = method_registry.get(method_name)
    method.points, method.spacing = points, spacing
    chosen = _units(target, units)
    truth = target.truth()["weights"]
    region_override = (tuple(int(v) for v in region.split(":")) if region else None)
    forced_pois = ([int(v) for v in pois.split(",")] if pois else None)

    # An attack set must come from the pristine firmware we are scoring against.
    expected = Stamp(setup=setup.name, device=device.name, target=target.name,
                     stage="attack", firmware=target.firmware_digest(live=False),
                     samples=device.samples, traces=0)

    rows, results = [], []
    with ui.Session("recover",
                    subtitle=[f"{setup.name}: {method.name} ({method.section})",
                              f"{len(chosen)} unit(s), {points} point(s) at spacing {spacing}"],
                    total_stages=len(chosen)) as s:
        for unit in chosen:
            index = unit.id[0]
            s.stage(f"w[{index}]")
            values, prof_traces, prof_inputs = dataset.load_profile(
                setup.data_root, index, profiling_traces)
            attack_dir = setup.data_root / f"attack_i{index}"
            issues = require_match(attack_dir, expected, force=force)
            for issue in issues:
                s.sub.detail(f"[yellow]stamp mismatch:[/yellow] {issue}")
            atk, atk_x = dataset.load_capture(attack_dir, traces)

            region = target.regions(unit)
            if forced_pois is not None:
                pass          # the search is skipped entirely below
            if region_override is not None:
                from .core.spec import Region
                region = Region(span=region_override, period=region.period,
                                note=f"forced {region_override}")
            pois = (list(forced_pois) if forced_pois is not None
                    else method.locate(prof_traces, prof_inputs, values, region))
            s.sub.detail(f"points {pois}  from {len(values)} flashed values")
            model = method.fit(prof_traces, prof_inputs, values, pois,
                               value_of=target.value)
            got = method.score(model, atk, atk_x, unit.hypotheses, target.value,
                               unit=unit, pois=pois, truth=truth[index])
            results.append(got)
            if got.gated:
                s.sub.detail(f"[yellow]{got.gated} of {got.offered} hypotheses "
                             f"dropped for template coverage[/yellow]")
            rows.append([unit.label, f"{got.secret:+d}", f"{got.truth:+d}",
                         f"{got.error:+d}", f"{got.margin:.0f}", str(len(model)),
                         f"{got.considered}/{got.offered}", str(got.traces_used)])

    # `scored` matters: a rank or a win is only ever out of what was scored, and
    # thin classes can silently remove most of the candidate set (NEXT.md 24.11).
    ui.table(["unit", "recovered", "truth", "error", "margin", "templates",
              "scored", "traces"], rows)
    ok = sum(r.correct for r in results)
    near = sum(abs(r.error) <= 2 for r in results)
    ui.console.print(f"\n{ok}/{len(results)} exact, {near}/{len(results)} within +-2")
    raise typer.Exit(0 if ok == len(results) else 1)


@app.command("check")
def check_cmd(
    units: str = typer.Option("0", "--units"),
    setup_name: str = typer.Option(None, "--setup"),
):
    """Verify captured data: does every flash match the weight its stamp claims?"""
    import numpy as np
    from .core import dataset
    from .core.provenance import Stamp
    from .setup import Setup
    from .targets import cheader

    setup = Setup.load(setup_name) if setup_name else Setup.active()
    _, target, _ = setup.build()
    rows = []

    for unit in _units(target, units):
        index = unit.id[0]
        try:
            values, sources = dataset.profile_captures(setup.data_root, index)
        except FileNotFoundError as exc:
            rows.append([f"profile w[{index}]", ui.mark(False), str(exc)])
            continue
        clean, bad = 0, []
        for value, folder in zip(values, sources):
            stamp = Stamp.read(folder)
            want = target.expected_digest({"weights": {index: value}})
            if stamp.firmware == want:
                clean += 1
            else:
                bad.append(f"{folder.name} (flashed {value})")
        rows.append([f"profile w[{index}]", ui.mark(not bad),
                     f"{clean}/{len(values)} flashes match their stamp"
                     + (f"; contaminated: {', '.join(bad[:4])}" if bad else "")])

        attack = setup.data_root / f"attack_i{index}"
        stamp = Stamp.read(attack)
        if stamp is None:
            rows.append([f"attack w[{index}]", ui.mark(False), "no attack set"])
        else:
            pristine_ok = stamp.firmware == target.firmware_digest(live=False)
            rows.append([f"attack w[{index}]", ui.mark(pristine_ok),
                         f"{stamp.traces} traces, "
                         + ("captured pristine" if pristine_ok
                            else f"firmware {stamp.firmware} is NOT the pristine "
                                 f"{target.firmware_digest(live=False)}")])

    ui.table(["dataset", "", "detail"], rows)
    ok = all("[green]" in r[1] for r in rows)
    ui.console.print(f"\n{'[green]data is consistent[/green]' if ok else '[red]problems above[/red]'}")
    raise typer.Exit(0 if ok else 1)


if __name__ == "__main__":
    app()
