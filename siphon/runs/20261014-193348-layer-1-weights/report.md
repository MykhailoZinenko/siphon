# Layer 1, complete

Recovered **3/6** weights across 1 input columns.

- profiling campaigns used: 1 (`camp_target`)
- attack sets: 1, one per input column

## Recovered weight matrix

Cells show the recovered weight; a mismatch with the true weight is marked.

| neuron | x0 |
|---|---|
| 0 | -6 |
| 1 | +1 |
| 2 | -1 |
| 3 | **+2** (true -3) |
| 4 | **-2** (true +3) |
| 5 | **-4** (true -3) |

## Per column

| column | recovered |
|---|---|
| 0 | 3/6 |

## Not recovered

- column 0, neuron 3: expected -3, got +2 (coverage 100%, margin 991)
- column 0, neuron 4: expected +3, got -2 (coverage 100%, margin 209)
- column 0, neuron 5: expected -3, got -4 (coverage 100%, margin 59)
