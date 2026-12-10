# Layer 1 bias and requantisation scale

`a = clamp(floor((acc + b) * s + 1/2), 0, 7)` - two numbers per neuron.

- profile: `act_profile2` (clone, chosen bias and scale)
- target: `sweep2`
- profile and target share one input set; the saturated activation
  classes do not transfer between different sweeps.

| neuron | POIs | 1/s | scale | bias |
|---|---|---|---|---|
| 0 | 20 | 27.25 | 0.03670 | -5 |
| 1 | 14 | 38.30 | 0.02611 | +6 |
| 2 | 13 | 36.80 | 0.02717 | +8 |
| 3 | 7 | 60.55 | 0.01652 | +18 |
| 4 | 11 | 28.50 | 0.03509 | +0 |
| 5 | 5 | 24.25 | 0.04124 | -2 |
