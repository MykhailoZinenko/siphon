# Plot data

The exact values behind every target-B (Husky MNIST) figure in the thesis, so a
reader can replot or re-derive them without the traces, which are 28 GB.

Regenerate all of it with:

    venv/bin/python siphon/analysis/figure_data.py

Every file is CSV with a commented header giving the campaign it came from and
the claim it supports. Sample numbers count from the trigger's rising edge. The
loop runs from sample 248 to 28472 at 36 samples per multiply-accumulate; the
bias, requantisation and ReLU occupy the 220 samples after it.

| file | figure | rows |
|---|---|---|
| `loop_timing_snr.csv` | loop timing | 29200 |
| `poi_criteria.csv` | point-of-interest criteria | 10800 |
| `branch_vs_graded.csv` | branch against graded leak | 1507 |
| `weight_recovery_784.csv` | weight error histogram | 784 |

## loop_timing_snr.csv

`sample, snr_mean_over_128_flashes, snr_single_flash_w17`

Signal-to-noise ratio over the probed stimulus `q`, per sample, computed
*within* each capture and then averaged over the 128 flashes of campaign
`profile_i0_t500` (500 traces per flash, 14 values of `q`, all 784 inputs
zeroed, probed index 0). The third column is one flash on its own, to show how
much of the structure survives without averaging.

Computing the ratio inside a capture is what keeps it clear of the flash: a
profile pooled across captures cannot separate "depends on the accumulator"
from "depends on which flash this class happens to live in".

Landmarks in the averaged column: the floor is 0.03 and never exceeds 0.031
before sample 248; it lifts at 248, peaks at 5.9 at sample 264 and 4.0 at 268;
per-iteration peaks through the loop have a median of 1.1, a quarter above 2
and a maximum of 8.8; the largest value in the whole trace is 279 at sample
28536, the requantisation's rounding branch. Across the 128 individual captures
sample 268 ranges from 0.29 to 9.8 and sample 28536 from 0.01 to 507.

## poi_criteria.csv

`sample, snr_over_v, adjacent_class_separation_over_noise`

Campaign `spread_spread7` (one flash, 512 probed indices, 250 traces each),
samples 18000 to 28799. The second column ranks samples by signal-to-noise
ratio over the accumulator value; the third is the median step between
neighbouring classes' means divided by the pooled within-class noise. The two
disagree, which is the point of the figure: sample 28536 wins on the first and
loses on the second, because it carries one bit.

## branch_vs_graded.csv

`accumulator_value_v, mean_leakage_sample_28536_branch, mean_leakage_sample_28516_graded, traces_in_class`

Mean leakage at the two samples against the accumulator value `v = w*q`, same
campaign. Classes holding fewer than 20 traces are left out, which leaves 1507.

## weight_recovery_784.csv

`index, true_weight, recovered_without_refit, recovered_with_refit`

All 784 weights of the neuron: ground truth read from the pristine header, and
what the attack returned from `spread_spread7` with 100 attack traces per
index, before and after the second-pass affine recalibration. The histogram in
the thesis is columns 3 and 4 minus column 2.
