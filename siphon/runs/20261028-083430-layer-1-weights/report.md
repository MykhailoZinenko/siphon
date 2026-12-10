# Layer 1, complete

Recovered **1/6** weights across 1 input columns.

- profiling campaigns used: 1 (`camp_clone`)
- attack sets: 1, one per input column

## Recovered weight matrix

Cells show the recovered weight; a mismatch with the true weight is marked.

| neuron | x0 |
|---|---|
| 0 | **-5** (true -6) |
| 1 | **+2** (true +1) |
| 2 | **-2** (true -1) |
| 3 | **-1** (true -3) |
| 4 | **+7** (true +3) |
| 5 | -3 |

## Per column

| column | recovered |
|---|---|
| 0 | 1/6 |

## Not recovered

- column 0, neuron 0: expected -6, got -5 (coverage 100%, margin 264,901)
- column 0, neuron 1: expected +1, got +2 (coverage 100%, margin 2,004)
- column 0, neuron 2: expected -1, got -2 (coverage 100%, margin 1,270)
- column 0, neuron 3: expected -3, got -1 (coverage 100%, margin 664)
- column 0, neuron 4: expected +3, got +7 (coverage 100%, margin 238,540)
