# Layer 1, complete

Recovered **2/6** weights across 1 input columns.

- profiling campaigns used: 1 (`camp_control`)
- attack sets: 1, one per input column

## Recovered weight matrix

Cells show the recovered weight; a mismatch with the true weight is marked.

| neuron | x0 |
|---|---|
| 0 | -6 |
| 1 | +1 |
| 2 | **-2** (true -1) |
| 3 | **+2** (true -3) |
| 4 | **+0** (true +3) |
| 5 | **-4** (true -3) |

## Per column

| column | recovered |
|---|---|
| 0 | 2/6 |

## Not recovered

- column 0, neuron 2: expected -1, got -2 (coverage 100%, margin 869)
- column 0, neuron 3: expected -3, got +2 (coverage 100%, margin 4,786)
- column 0, neuron 4: expected +3, got +0 (coverage 100%, margin 761)
- column 0, neuron 5: expected -3, got -4 (coverage 100%, margin 191)
