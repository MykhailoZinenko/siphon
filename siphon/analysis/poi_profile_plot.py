"""График SNR-профиля и выбранных точек интереса, кампания 0..15 (14.10.2026).

Верхняя панель: профиль SNR по |v| для каждого из шести нейронов на всём окне,
вертикали — точки, которые выбрал assign_pois (разделение + порядок исполнения).
Нижняя: увеличение на нейроне 1 с тремя точками, которые берутся при
pois_per_neuron=3 — они обязаны лежать в окне +-60 вокруг основной, иначе
вторая точка уезжает к соседнему нейрону.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from siphon.config import Config
from siphon.core.poi import assign_pois, extra_pois, leak_profile
from siphon.core.traces import load_inputs, load_manifest, load_traces

OUT = Path("figures/8_poi_profile.png")
cfg = Config.load(Path("siphon/configs/w15/column0.yaml"))
man = load_manifest(cfg.profiling)
caps = sorted(man)
traces = [load_traces(cfg.profiling / f"k{k}", cfg.profiling_traces, cfg.window) for k in caps]
inputs = [load_inputs(cfg.profiling / f"k{k}", cfg.profiling_traces, cfg.prof_column) for k in caps]

profiles = {n: leak_profile(traces, inputs, [man[k][n] for k in caps], cfg.hypotheses)
            for n in range(cfg.neurons)}
pois = assign_pois(profiles, cfg.poi_separation)
colours = plt.cm.viridis(np.linspace(0.05, 0.85, cfg.neurons))

fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 7),
                                  gridspec_kw={"height_ratios": [2, 1]})

for n in range(cfg.neurons):
    top.plot(profiles[n], lw=0.7, color=colours[n], alpha=0.85, label=f"neuron {n}")
for n, p in enumerate(pois):
    top.axvline(p, color=colours[n], ls="--", lw=1.0, alpha=0.9)
    top.annotate(f"n{n}\n{p}", (p, profiles[n][p]), textcoords="offset points",
                 xytext=(0, 8), ha="center", fontsize=8, color=colours[n])
top.set_xlim(3800, 7800)
top.set_ylabel("SNR over |v|")
top.set_title("Layer-1 SNR profile per neuron, campaign with weights 0..15 "
              "(16 flashes, zeroed neighbours)")
top.legend(ncol=6, fontsize=8, loc="upper left")
top.grid(alpha=0.2)

NEURON = 1
three = extra_pois(profiles[NEURON], pois[NEURON], count=3, separation=5)
lo, hi = pois[NEURON] - 90, pois[NEURON] + 90
bottom.plot(range(lo, hi), profiles[NEURON][lo:hi], lw=1.0, color=colours[NEURON])
for p in three:
    bottom.axvline(p, color="crimson", ls="--", lw=1.0)
    bottom.annotate(str(p), (p, profiles[NEURON][p]), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=8, color="crimson")
bottom.axvspan(pois[NEURON] - 60, pois[NEURON] + 60, color="crimson", alpha=0.06)
bottom.set_xlabel("sample")
bottom.set_ylabel("SNR over |v|")
bottom.set_title(f"neuron {NEURON}, three points within the +-60 window "
                 f"(outside it the next peak belongs to another neuron)")
bottom.grid(alpha=0.2)

fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=160)
print(f"points: {pois}")
print(f"neuron {NEURON} with three points: {three}")
print(f"wrote {OUT}")
