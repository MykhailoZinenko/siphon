"""Почему смещение влияет на выбранную точку, хотя POI "должна быть" на строках 15-16.

Левая ось: SNR по |v| — где вообще есть информация о весе.
Правая ось: чувствительность отсчёта к ПРОШИТОМУ смещению, измеренная на кампании
camp_joint (вес 1 на всех нейронах, вход зафиксирован, меняется только b).

Видно: гребень внутреннего цикла (строки 15-16) к смещению равнодушен, но слабый;
максимум SNR сидит после `acc += bias`, то есть на значении, в которое смещение
уже вошло. Поэтому assign_pois выбирает именно его, и поэтому чужое b ломает атаку.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from siphon.config import Config
from siphon.core.poi import leak_profile
from siphon.core.traces import load_inputs, load_manifest, load_traces

OUT = Path("figures/9_bias_sensitivity.png")
ACC = 4237                                     # neuron 0's selected point
LO, HI = 4090, 4300

# sensitivity to the flashed bias: weight 1 everywhere, one input value, b swept
j = Config.load(Path("siphon/configs/context/joint.yaml"))
jb = {int(l.split()[0]): int(l.split()[1])
      for l in (j.profiling / "biases.txt").read_text().splitlines()}
jm = load_manifest(j.profiling); jc = sorted(jm)
jt = [load_traces(j.profiling / f"k{k}", 500, j.window) for k in jc]
ji = [load_inputs(j.profiling / f"k{k}", 500, 0) for k in jc]
unit = [i for i, k in enumerate(jc) if jm[k][0] == 1]
means = np.stack([jt[i][ji[i] == 3].mean(0) for i in unit])
bs = np.array([jb[jc[i]] for i in unit], float); bs -= bs.mean()
sens = np.abs(means.T @ bs) / (np.sqrt((means.T ** 2).sum(1) * (bs ** 2).sum()) + 1e-12)

# how much weight information each sample carries
c = Config.load(Path("siphon/configs/context/target.yaml"))
cm = load_manifest(c.profiling); cc = sorted(cm)
ct = [load_traces(c.profiling / f"k{k}", 1000, c.window) for k in cc]
ci = [load_inputs(c.profiling / f"k{k}", 1000, 0) for k in cc]
snr = leak_profile(ct, ci, [cm[k][0] for k in cc])

fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(LO, HI)
ax.plot(x, snr[LO:HI], color="#1f4e79", lw=1.2, label="SNR over |v|  (weight information)")
ax.set_ylabel("SNR over |v|", color="#1f4e79")
ax.tick_params(axis="y", labelcolor="#1f4e79")
ax.set_xlabel("sample")

twin = ax.twinx()
twin.plot(x, sens[LO:HI], color="crimson", lw=1.2, alpha=0.8,
          label="sensitivity to the flashed bias")
twin.set_ylabel("|corr| with flashed bias", color="crimson")
twin.tick_params(axis="y", labelcolor="crimson")

ax.axvline(ACC, color="black", ls="--", lw=1.0)
ax.annotate("selected POI 4237\nafter acc += bias",
            (ACC, snr[ACC]), xytext=(-150, -30), textcoords="offset points",
            fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
ridge = LO + int(np.argmax(np.where(sens[LO:ACC - 30] < 0.05, snr[LO:ACC - 30], 0)))
ax.annotate(f"inner loop, lines 15-16\nsample {ridge}, bias-free",
            (ridge, snr[ridge]), xytext=(-40, 60), textcoords="offset points",
            fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))

ax.set_title("Neuron 0: the per-multiply leak is bias-free but weak; "
             "the SNR maximum sits after the bias is added")
lines = ax.get_lines()[:1] + twin.get_lines()[:1]
ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=9)
ax.grid(alpha=0.2)

fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=160)
print(f"ridge sample {ridge}: SNR {snr[ridge]:.1f}, bias sensitivity {sens[ridge]:.3f}")
print(f"POI    sample {ACC}: SNR {snr[ACC]:.1f}, bias sensitivity {sens[ACC]:.3f}")
print(f"wrote {OUT}")
