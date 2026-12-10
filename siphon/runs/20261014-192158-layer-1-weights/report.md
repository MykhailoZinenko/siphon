# Layer 1, complete

Recovered **2/6** weights across 1 input columns.

- profiling campaigns used: 1 (`camp_target`)
- attack sets: 1, one per input column

## Recovered weight matrix

Cells show the recovered weight; a mismatch with the true weight is marked.

| neuron | x0 |
|---|---|
| 0 | **-6** (true +0) |
| 1 | +1 |
| 2 | **-1** (true +2) |
| 3 | **-1** (true +3) |
| 4 | +4 |
| 5 | **-4** (true +5) |

## Per column

| column | recovered |
|---|---|
| 0 | 2/6 |

## Not recovered

- column 0, neuron 0: expected +0, got -6 (coverage 100%, margin 142)
- column 0, neuron 2: expected +2, got -1 (coverage 100%, margin 359)
- column 0, neuron 3: expected +3, got -1 (coverage 100%, margin 143)
- column 0, neuron 5: expected +5, got -4 (coverage 100%, margin 34)
