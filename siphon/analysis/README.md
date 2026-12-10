# One-off analyses

Scripts that produced numbers reported in the thesis but never became package
commands. They read captured traces from `siphon/data`, which is not part of
this repository, so they need data captured first. Run them from the project
root:

    venv/bin/python siphon/analysis/<name>.py

| Script | What it establishes |
|---|---|
| `bias_joint.py` | Recovers the victim's bias blind, by making every probed index share one level offset per point. This is the script behind the headline weight and bias figures. |
| `bias_attack.py` | Scores a victim's weight against a bias-swept campaign at a given bias. |
| `bias_design.py` | Cost, coverage and identifiability of a swept-bias campaign before any board time. Reduces identifiability to counting connected components of a graph Laplacian over flashes. |
| `bias_screen.py` | Picks bias levels that all compile to the same instruction sequence, so the constant's encoding cannot be confounded with its value. |
| `bias_transfer.py` | Whether two flashes agree at equal accumulator value, with `--check-codegen` to refuse a confounded pair. |
| `bias_premise_check.py` | Whether post-loop leakage is a function of `acc + b` alone. Two flashes, five minutes of board time, and it gates the whole swept-bias design. |
| `window_need.py` | Whether the blind search window is needed for the bias search alone or for the weights too. Needs no traces: it works from the flashed set. |
| `spread_attack.py` | Scores victim weights against the one-flash, many-indices campaign. |
| `evaluate_neuron.py` | Runs the firmware's own forward arithmetic on the recovered neuron and compares behaviour rather than parameters. |
| `figures_husky.py` | Generates four of the thesis figures from the campaign and attack traces rather than redrawing them by hand. |
| `poi_profile_plot.py` | The signal-to-noise profile with the selected points marked. |
| `bias_sensitivity_plot.py` | Why the bias moves the chosen point even where the signal-to-noise ratio favours another. |
| `filler_codegen.py` | Whether a dense filler weight array moves the code at the post-loop attack points. |
| `nonvolatile_keys.py` | Templates keyed on the accumulator rather than the product, which separates the bias and context confound from the requantisation. |
| `layer2_selfcheck.py` | The valid self-check for layer 2, splitting traces inside each capture: 83 of 84. Leave-one-capture-out is invalid here, because the design makes each capture the only source of its own values. |

Work that did become a command is not here: the transfer matrix
(`siphon transfer`), whole-layer recovery (`siphon layer`), biases and scales
(`siphon activation`) and sweep crafting (`siphon/src/siphon/sweep.py`).
