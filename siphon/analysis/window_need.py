"""Does the +-16766 window serve the BIAS search only, or the WEIGHTS too?

Zero traces. A hypothesis w at bias b is scorable only if EVERY key
`w*q + b` exists as a template class (bias_joint.profile_bias:
`usable = (inside & have[probe]).all(1)`). So count scorable hypotheses
as a function of the assumed true bias, from the flashed set alone.
"""
import sys
from pathlib import Path
import yaml
import numpy as np

root = Path(sys.argv[1])
HOT = [1, 3, 7, 15, 31, 63, 127]
DESIGN = {15: [q for q in (-15, -7, -3, -1, 1, 3, 7, 15)],
          127: sorted([s * v for v in HOT for s in (1, -1)])}

keys = set()
levels = set()
for p in sorted(root.iterdir()):
    s = p / "stamp.yaml"
    if not s.exists():
        continue
    st = yaml.safe_load(s.read_text())
    extra = st.get("extra", {})
    flash = extra.get("flash", {}) or {}
    if "bias" not in flash:
        continue
    b = int(flash["bias"])
    levels.add(b)
    unit = extra.get("unit", [0])[0]
    w = flash.get("weights", {})
    wflash = int(w.get(unit, w.get(str(unit), 1)))
    # the probed stimulus actually captured, read from the trace labels' file
    lab = p / "inputs.txt"
    if lab.exists():
        qs = np.atleast_1d(np.loadtxt(lab, dtype=np.int64))
    else:
        qs = np.array(sorted({int(x) for x in yaml.safe_load(
            (p / "probes.yaml").read_text())}), dtype=np.int64) \
            if (p / "probes.yaml").exists() else None
    if qs is None:
        raise SystemExit(f"no labels for {p}")
    keys |= {int(v) for v in np.unique(wflash * qs + b)}

print(f"{len(levels)} bias levels, {len(keys)} template classes")
dense = sorted(keys)
print(f"key range [{dense[0]}, {dense[-1]}]")

wr = [w for w in range(-128, 128) if w != 0]
for qmax, design in DESIGN.items():
    d = np.array(design, dtype=np.int64)
    reach = 128 * int(np.abs(d).max())
    print(f"\n|q| <= {qmax}: design {design}, reach = 128*max|q| = {reach}")
    # scorable hypotheses vs assumed true bias
    centre = -82631
    rows = []
    for off in (0, 500, 1000, 2000, 4000, 8000, 12000, 16000, 16766,
                17000, 18000, 20000, 30000):
        for sgn in ((1,) if off == 0 else (1, -1)):
            b = centre + sgn * off
            n = sum(1 for w in wr if all((w * q + b) in keys for q in d))
            rows.append((sgn * off, b, n))
    for o, b, n in rows:
        bar = "#" * int(45 * n / 255)
        print(f"  truth{o:+7d}  b={b:>8}  scorable {n:>3}/255  {bar}")
