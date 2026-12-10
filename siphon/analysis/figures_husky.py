"""Figures for the target-B (Husky MNIST) results, from the data on disk.

Each figure here carries one claim made in the thesis, and is generated from the
campaign and attack traces rather than redrawn by hand. Memory: only the handful
of sample columns a figure needs is ever materialised.

    venv/bin/python siphon/analysis/figures_husky.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from siphon.core import dataset                                       # noqa: E402
from siphon.setup import Setup                                        # noqa: E402

OUT = Path("figures/husky")
OFFSET = 18000
BRANCH, GRADED = 28536, 28516

# The scientific part is typeset in two columns (multicols), so a figure is
# about 3.3 inches wide. Sizing for that here rather than scaling a wide figure
# down in LaTeX, which is what makes axis labels unreadable in a printed thesis.
COL = 3.3
plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
})


def columns(folder, samples, offset):
    mapped, xs = dataset.load_capture(folder, mmap=True)
    out = np.array(mapped[:, [s - offset for s in samples]], dtype=np.float64)
    del mapped
    return out, xs


def loop_timing(out: Path) -> None:
    """Where the loop is, drawn from the exported profile rather than by hand.

    The curve comes from figures/husky/data/loop_timing_snr.csv, which
    figure_data.py writes, so the figure and the numbers published beside it
    cannot drift apart.
    """
    data = np.loadtxt("figures/husky/data/loop_timing_snr.csv", delimiter=",")
    sample, snr = data[:, 0], data[:, 1]
    start, end, branch, period = 248, 28472, 28536, 36

    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 2.6))
    a.semilogy(sample, np.maximum(snr, 1e-3), lw=0.4, color="0.3")
    a.axvspan(start, end, color="tab:green", alpha=0.10, lw=0)
    a.axvline(branch, color="tab:red", lw=0.7, ls="--")
    a.annotate("requantisation\nbranch (one bit)", (branch, snr[branch]),
               xytext=(17000, 300), fontsize=6, color="tab:red",
               arrowprops=dict(arrowstyle="->", color="tab:red", lw=0.7))
    a.annotate(f"784 multiply-accumulates, {period} samples each",
               (start + 1500, 60), fontsize=6, color="tab:green")
    a.set_ylabel("SNR over $q$")
    a.set_xlabel("sample within the trigger")

    lo, hi = 150, 700
    b.plot(sample[lo:hi], snr[lo:hi], lw=0.8, color="0.3")
    b.axvline(start, color="tab:blue", lw=0.8, ls="--")
    b.annotate(f"loop starts, sample {start}", (start, snr[lo:hi].max() * 0.75),
               xytext=(300, snr[lo:hi].max() * 0.85), fontsize=6,
               color="tab:blue",
               arrowprops=dict(arrowstyle="->", color="tab:blue", lw=0.7))
    b.annotate("flat: the stimulus is not\nin the accumulator yet",
               (195, 0.05), xytext=(300, snr[lo:hi].max() * 0.45),
               fontsize=6, color="0.4",
               arrowprops=dict(arrowstyle="->", color="0.6", lw=0.7))
    for k in range(1, 12):
        b.axvline(start + k * period, color="0.8", lw=0.4, zorder=0)
    b.set_ylabel("SNR over $q$")
    b.set_xlabel("sample within the trigger")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "loop_timing.png")
    plt.close(fig)
    print("loop_timing.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    setup = Setup.load("mnist-tail")
    _, target, _ = setup.build()
    truth = np.array(target.truth()["weights"])
    root = setup.data_root
    found = dataset.spread_captures(root, "spread7")

    # ---------------------------------------------------------------- fig 0
    loop_timing(OUT)

    # ---------------------------------------------------------------- fig 1
    # Where the leak is, and why the strongest leak is the wrong one.
    snr = np.load(root / "spread_spread7" / "snr_profile_25868bf02fc8.npy")
    res = np.load(root / "spread_spread7" / "resolution_profile_25868bf02fc8.npy")
    lo, hi = 28400 - OFFSET, 28800 - OFFSET
    x = np.arange(lo, hi) + OFFSET
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 2.3), sharex=True)
    a.semilogy(x, np.maximum(snr[lo:hi], 1e-3), lw=0.9, color="0.25")
    a.set_ylabel("SNR over $v$")
    a.tick_params(labelbottom=False)
    a.axvline(BRANCH, color="tab:red", lw=0.8, ls="--")
    a.annotate("rounding branch\n(one bit)", (BRANCH, snr[BRANCH - OFFSET]),
               xytext=(28560, 25), fontsize=6, color="tab:red",
               arrowprops=dict(arrowstyle="->", color="tab:red", lw=0.7))
    b.plot(x, res[lo:hi], lw=0.9, color="0.25")
    b.axvline(BRANCH, color="tab:red", lw=0.8, ls="--")
    b.axvline(GRADED, color="tab:blue", lw=0.8, ls=":")
    b.annotate("resolves neighbouring\nvalues", (GRADED, res[GRADED - OFFSET]),
               xytext=(28560, 0.44), fontsize=6, color="tab:blue",
               arrowprops=dict(arrowstyle="->", color="tab:blue", lw=0.7))
    b.set_ylabel("adjacent-class\nseparation / noise")
    b.set_xlabel("sample within the trigger")
    b.tick_params(axis="x", rotation=30)
    fig.align_ylabels()
    fig.savefig(OUT / "poi_criteria.png")
    plt.close(fig)
    print("poi_criteria.png")

    # ---------------------------------------------------------------- fig 2
    # The same two samples as a function of the accumulator: one bit vs graded.
    tot = {BRANCH: {}, GRADED: {}}
    cnt = {}
    for _, value, folder in found:
        cols, xs = columns(folder, [BRANCH, GRADED], OFFSET)
        for row, q in zip(cols, xs):
            v = int(value) * int(q)
            cnt[v] = cnt.get(v, 0) + 1
            for k, s in enumerate((BRANCH, GRADED)):
                tot[s][v] = tot[s].get(v, 0.0) + row[k]
    keep = sorted(v for v in cnt if cnt[v] >= 20)
    fig, axes = plt.subplots(2, 1, figsize=(COL, 2.4), sharex=True)
    for ax, s, title, colour in ((axes[0], BRANCH, f"sample {BRANCH}, SNR 250", "tab:red"),
                                 (axes[1], GRADED, f"sample {GRADED}, SNR 0.66", "tab:blue")):
        ax.plot(keep, [tot[s][v] / cnt[v] for v in keep], ".", ms=1.6, color=colour)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("mean leakage")
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel("accumulator value $v = w\\,q$")
    fig.savefig(OUT / "branch_vs_graded.png")
    plt.close(fig)
    print("branch_vs_graded.png")

    # ---------------------------------------------------------------- fig 3
    # Recovery error over the whole neuron, with and without the refit.
    plain = json.loads(Path("siphon/runs/spread7_recovered784.json").read_text())
    refit = json.loads(Path("siphon/runs/spread7_recovered784_refit.json").read_text())
    errs = {}
    for name, got in (("without refit", plain), ("with refit", refit)):
        errs[name] = np.array([got[str(i)] - int(truth[i])
                               for i in range(784) if str(i) in got])
    fig, ax = plt.subplots(figsize=(COL, 1.6))
    bins = np.arange(-7.5, 8.5, 1)
    for name, style in (("without refit", dict(color="0.65")),
                        ("with refit", dict(color="tab:blue", alpha=0.75))):
        e = errs[name]
        ax.hist(np.clip(e, -7, 7), bins=bins,
                label=f"{name}: {int((e == 0).sum())}/{len(e)} exact", **style)
    ax.set_xlabel("recovered minus true weight")
    ax.set_ylabel("weights")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(OUT / "weight_error.png")
    plt.close(fig)
    print("weight_error.png")

    # ---------------------------------------------------------------- fig 4
    # Behaviour: how far the reconstruction's output is from the original's.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate_neuron import forward
    from siphon.targets import cheader
    from siphon.targets.husky_mnist import PRISTINE
    t = target.truth()
    zp = cheader.read_define(PRISTINE, "HUSKY_FC1_OUTPUT_ZP")
    image = np.array(t["fixed_input"], dtype=np.int64)
    rec = truth.astype(np.int64).copy()
    for i in range(784):
        rec[i] = refit[str(i)]
    rng = np.random.default_rng(0)
    mnist_like = np.array([rng.permutation(image) for _ in range(20000)])
    uniform = rng.integers(-128, 128, (20000, 784))
    sets = (("uniform int8", uniform), ("image-like", mnist_like))
    fig, ax = plt.subplots(figsize=(COL, 1.6))
    width = 0.38
    for k, (name, xs) in enumerate(sets):
        a = forward(truth.astype(np.int64), xs, t["corrected_bias"],
                    t["requant_q31"], t["requant_shift"], zp)
        b = forward(rec, xs, t["corrected_bias"], t["requant_q31"],
                    t["requant_shift"], zp)
        d = np.abs(a - b)
        share = [100 * (d == j).mean() for j in range(4)]
        ax.bar(np.arange(4) + (k - 0.5) * width, share, width,
               label=f"{name} ({share[0]:.2f}% exact)",
               color=("0.35", "tab:blue")[k])
    ax.set_xticks(range(4))
    ax.set_xlabel("output distance (quantisation codes)")
    ax.set_ylabel("share of inputs (%)")
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(OUT / "output_agreement.png")
    plt.close(fig)
    print("output_agreement.png")


if __name__ == "__main__":
    main()
