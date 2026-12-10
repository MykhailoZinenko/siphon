# Layer 1, complete

Recovered **1/6** weights across 1 input columns.

- profiling campaigns used: 1 (`camp_c`)
- attack sets: 1, one per input column

## Recovered weight matrix

Cells show the recovered weight; a mismatch with the true weight is marked.

| neuron | x0 |
|---|---|
| 0 | **-5** (true -6) |
| 1 | **+0** (true +1) |
| 2 | **+0** (true -1) |
| 3 | **+0** (true -3) |
| 4 | **+7** (true +3) |
| 5 | -3 |

## Per column

| column | recovered |
|---|---|
| 0 | 1/6 |

## Not recovered

- column 0, neuron 0: expected -6, got -5 (coverage 100%, margin 40,790)
- column 0, neuron 1: expected +1, got +0 (coverage 100%, margin 1,930)
- column 0, neuron 2: expected -1, got +0 (coverage 100%, margin 310)
- column 0, neuron 3: expected -3, got +0 (coverage 100%, margin 743)
- column 0, neuron 4: expected +3, got +7 (coverage 100%, margin 60,117)
