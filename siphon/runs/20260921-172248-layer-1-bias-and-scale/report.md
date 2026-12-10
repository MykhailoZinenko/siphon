# Layer 1 bias and requantisation scale

`a = clamp(floor((acc + b) * s + 1/2), 0, 7)` - two numbers per neuron.

- profile: `act_profile` (clone, chosen bias and scale)
- target: `sweep`
- profile and target share one input set; the saturated activation
  classes do not transfer between different sweeps.

| neuron | POIs | 1/s | scale | bias |
|---|---|---|---|---|
| 0 | 0 | 15.00 | 0.06667 | -80 |
| 1 | 0 | 15.00 | 0.06667 | -80 |
| 2 | 20 | 23.20 | 0.04310 | -60 |
| 3 | 9 | 26.95 | 0.03711 | -63 |
| 4 | 1 | 25.45 | 0.03929 | -65 |
| 5 | 4 | 33.30 | 0.03003 | -59 |
