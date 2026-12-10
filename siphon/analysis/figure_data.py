"""Export the plotted points behind every target-B figure as CSV.

A figure is an argument, and an argument that cannot be checked is worth
little. These files are the exact numbers each curve, bar and dot is drawn
from, so a reader can replot or re-derive them without the traces - which are
28 GB and will not travel.

    venv/bin/python siphon/analysis/figure_data.py

Memory: a capture is memory-mapped and only one is held at a time, and class
statistics are accumulated per class rather than by materialising the campaign
(CLAUDE.md: "A 128-capture campaign does not fit in RAM three times over").
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from siphon.core import dataset                                       # noqa: E402
from siphon.setup import Setup                                        # noqa: E402

OUT = Path("figures/husky/data")
OFFSET = 18000               # spread7 captures start here inside the trigger
BRANCH, GRADED = 28536, 28516


def write(name: str, columns: dict[str, np.ndarray], note: str) -> None:
    """One CSV per figure panel, with the claim it supports in its header."""
    keys = list(columns)
    rows = np.column_stack([np.asarray(columns[k], dtype=np.float64) for k in keys])
    header = note + "\n" + ",".join(keys)
    np.savetxt(OUT / name, rows, delimiter=",", header=header, comments="# ",
               fmt="%.10g")
    print(f"{name}: {rows.shape[0]} rows x {rows.shape[1]} columns")


def snr_over_input(traces, xs) -> np.ndarray:
    """Per-sample SNR over the probed input, WITHIN one capture.

    Within a capture the weight is fixed, so the only thing that varies between
    traces is the probed input q - and therefore the accumulator. Computing it
    inside a capture is what keeps it clear of the flash: a profile pooled over
    captures cannot tell "depends on the accumulator" from "depends on which
    flash this class happens to live in" (CLAUDE.md, the TVLA note).
    """
    values = np.unique(xs)
    means = np.empty((len(values), traces.shape[1]))
    variances = np.empty_like(means)
    for i, v in enumerate(values):
        rows = np.asarray(traces[xs == v], dtype=np.float64)
        means[i] = rows.mean(axis=0)
        variances[i] = rows.var(axis=0)
    return means.var(axis=0) / np.maximum(variances.mean(axis=0), 1e-12)


def loop_timing(root: Path) -> None:
    """Where the leak sits across the whole trigger: the loop-timing figure."""
    campaign = root / "profile_i0_t500"
    captures = sorted(c for c in campaign.iterdir() if (c / "traces.npy").exists())
    total, single = None, None
    for capture in captures:
        traces, xs = dataset.load_capture(capture, mmap=True)
        snr = snr_over_input(traces, xs)
        del traces
        total = snr if total is None else total + snr
        if capture.name == "w17":              # a representative single flash
            single = snr
    mean = total / len(captures)
    write("loop_timing_snr.csv",
          {"sample": np.arange(len(mean)),
           "snr_mean_over_128_flashes": mean,
           "snr_single_flash_w17": single},
          "Fig. loop timing. SNR over the probed input q, per sample of the\n"
          "trigger, computed within each capture and then averaged over the 128\n"
          "flashes of campaign profile_i0_t500 (500 traces each, 14 values of q,\n"
          "inputs zeroed, probed index 0). The second column is one flash alone.\n"
          "Sample 0 is the trigger's rising edge. The loop runs 248..28472 at 36\n"
          "samples per multiply-accumulate; the bias, requantisation and ReLU\n"
          "occupy the 220 samples after it.")
    return mean


def poi_criteria(root: Path) -> None:
    """The two statistics that disagree about which sample to attack."""
    folder = root / "spread_spread7"
    snr = np.load(folder / "snr_profile_25868bf02fc8.npy")
    res = np.load(folder / "resolution_profile_25868bf02fc8.npy")
    write("poi_criteria.csv",
          {"sample": np.arange(len(snr)) + OFFSET,
           "snr_over_v": snr,
           "adjacent_class_separation_over_noise": res},
          "Fig. POI criteria. Campaign spread_spread7 (one flash, 512 probed\n"
          "indices x 250 traces). Column 2 is SNR over the accumulator value v;\n"
          "column 3 is the median step between adjacent classes' means divided by\n"
          "the pooled within-class noise. The highest-SNR sample (28536) is the\n"
          "rounding branch and carries one bit; the samples that resolve\n"
          "neighbouring values sit lower in SNR.")


def branch_vs_graded(root: Path) -> None:
    """One bit against a graded leak, as a function of the accumulator."""
    found = dataset.spread_captures(root, "spread7")
    totals = {BRANCH: {}, GRADED: {}}
    counts: dict[int, int] = {}
    for _, value, folder in found:
        mapped, xs = dataset.load_capture(folder, mmap=True)
        cols = np.array(mapped[:, [BRANCH - OFFSET, GRADED - OFFSET]],
                        dtype=np.float64)
        del mapped
        for row, q in zip(cols, xs):
            v = int(value) * int(q)
            counts[v] = counts.get(v, 0) + 1
            for k, sample in enumerate((BRANCH, GRADED)):
                totals[sample][v] = totals[sample].get(v, 0.0) + row[k]
    keep = sorted(v for v in counts if counts[v] >= 20)
    write("branch_vs_graded.csv",
          {"accumulator_value_v": np.array(keep),
           "mean_leakage_sample_28536_branch": [totals[BRANCH][v] / counts[v] for v in keep],
           "mean_leakage_sample_28516_graded": [totals[GRADED][v] / counts[v] for v in keep],
           "traces_in_class": [counts[v] for v in keep]},
          "Fig. branch vs graded. Mean leakage at two samples against the\n"
          "accumulator value v = w*q, campaign spread_spread7. Classes with fewer\n"
          "than 20 traces are left out. Sample 28536 takes two levels (the\n"
          "'remainder > half' branch of the requantisation, SNR 250); sample 28516\n"
          "is graded in v (SNR 0.66) and is what separates neighbouring weights.")


def weight_error(truth: np.ndarray) -> None:
    """Every recovered weight against its true value, all 784 of them."""
    plain = json.loads(Path("siphon/runs/spread7_recovered784.json").read_text())
    refit = json.loads(Path("siphon/runs/spread7_recovered784_refit.json").read_text())
    index = sorted(int(i) for i in refit)
    write("weight_recovery_784.csv",
          {"index": np.array(index),
           "true_weight": [int(truth[i]) for i in index],
           "recovered_without_refit": [plain.get(str(i), np.nan) for i in index],
           "recovered_with_refit": [refit[str(i)] for i in index]},
          "Fig. weight error. The 784 weights of the MNIST FC1 neuron: ground\n"
          "truth from the pristine header, and what the attack returned from\n"
          "campaign spread_spread7 with 100 attack traces per index, before and\n"
          "after the second-pass affine recalibration. The histogram in the thesis\n"
          "is the difference between columns 3/4 and column 2.")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup = Setup.load("mnist-tail")
    _, target, _ = setup.build()
    truth = np.array(target.truth()["weights"])
    root = setup.data_root

    mean = loop_timing(root)
    for sample in (240, 248, 268, 14880, 28472, GRADED, BRANCH):
        print(f"   landmark sample {sample}: SNR {mean[sample]:.3f}")
    poi_criteria(root)
    branch_vs_graded(root)
    weight_error(truth)


if __name__ == "__main__":
    main()
