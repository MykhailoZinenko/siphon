"""Без volatile: шаблоны по накопителю, а не по произведению.

Проверяет два вопроса сразу.

1. Что именно ломает перенос с чужого устройства - смещение или реквантизация.
   Две кампании с одинаковой развёрткой смещений: `sweep_target` оставляет
   реквантизацию жертвы, `sweep_clone` прошивает свою. Разница между ними и
   есть вклад реквантизации.

2. Предложение руководительницы: ключевать шаблоны не всем значением, а его
   частями (байт, хэммингов вес байтов), чтобы классов было меньше. Накопитель
   в слитой сборке живёт в регистре и в память не пишется, так что это способ
   укрупнить классы, а не атака на побайтовую шину.
"""
import numpy as np

from siphon import joint as jt
from siphon.config import Config
from siphon.core.poi import assign_pois
from siphon.core.traces import (ground_truth, ground_truth_bias, load_inputs,
                           load_manifest, load_traces)

KEYS = ("acc", "low8", "hw_bytes", "hw")
BIAS_RANGE = 64


def run(name: str):
    cfg = Config.load(f"siphon/configs/nonvolatile/{name}.yaml")
    biases = {int(l.split()[0]): int(l.split()[1])
              for l in (cfg.profiling / "biases.txt").read_text().splitlines()}
    man = load_manifest(cfg.profiling)
    caps = sorted(man)
    traces = [load_traces(cfg.profiling / f"k{k}", cfg.profiling_traces, cfg.window)
              for k in caps]
    inputs = [load_inputs(cfg.profiling / f"k{k}", cfg.profiling_traces, cfg.prof_column)
              for k in caps]
    attack = load_traces(cfg.attack, cfg.attack_traces, cfg.window)
    attack_inputs = load_inputs(cfg.attack, cfg.attack_traces, cfg.column)
    truth_w = ground_truth(cfg.firmware_config, cfg.column)
    truth_b = ground_truth_bias(cfg.firmware_config)

    accs = {n: jt.accumulators(inputs, [man[k][n] for k in caps], [biases[k] for k in caps])
            for n in range(cfg.neurons)}
    pois = assign_pois({n: jt.acc_profile(traces, accs[n]) for n in range(cfg.neurons)},
                       cfg.poi_separation)
    print(f"\n{name}: points of interest {pois}")
    print(f"{'key':>10} {'classes':>8} {'weights':>9} {'biases':>8}   recovered")

    for mode in KEYS:
        key = jt.key_function(mode)
        results = []
        for n in range(cfg.neurons):
            templates = jt.build(key(np.concatenate(accs[n])),
                                 np.concatenate([t[:, pois[n]].astype(np.float64)
                                                 for t in traces]))
            leak = attack[:, pois[n]].astype(np.float64)
            scores = jt.score(templates, leak, attack_inputs, range(-7, 8),
                              range(-BIAS_RANGE, BIAS_RANGE + 1), key=key)
            results.append(max(scores, key=scores.get) if scores else (None, None))
        ok_w = sum(w == truth_w[n] for n, (w, _) in enumerate(results))
        ok_b = sum(b == truth_b[n] for n, (_, b) in enumerate(results))
        classes = len(jt.build(key(np.concatenate(accs[0])),
                               np.concatenate([t[:, pois[0]].astype(np.float64)
                                               for t in traces])))
        print(f"{mode:>10} {classes:>8} {ok_w:>7}/6 {ok_b:>6}/6   "
              + " ".join(f"({w:+d},{b:+d})" if w is not None else "(-,-)"
                         for w, b in results))
    print(f"{'truth':>10} {'':>8} {'':>9} {'':>8}   "
          + " ".join(f"({w:+d},{b:+d})" for w, b in zip(truth_w, truth_b)))


if __name__ == "__main__":
    for name in ("sweep_target", "sweep_clone"):
        run(name)
