# Layer 1, complete

Recovered **4/6** weights across 1 input columns.

- profiling campaigns used: 1 (`camp_f`)
- attack sets: 1, one per input column

## Recovered weight matrix

Cells show the recovered weight; a mismatch with the true weight is marked.

| neuron | x0 |
|---|---|
| 0 | **-5** (true -6) |
| 1 | +1 |
| 2 | -1 |
| 3 | -3 |
| 4 | **+5** (true +3) |
| 5 | -3 |

## Per column

| column | recovered |
|---|---|
| 0 | 4/6 |

## Not recovered

- column 0, neuron 0: expected -6, got -5 (coverage 100%, margin 72,152)
- column 0, neuron 4: expected +3, got +5 (coverage 100%, margin 11,124)
