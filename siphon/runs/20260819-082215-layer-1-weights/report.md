# Layer 1, complete

Recovered **60/60** weights across 10 input columns.

- profiling campaigns used: 3 (`campaign_column`, `campaign_column_c0`, `campaign_column_c5`), majority vote
- attack sets: 10, one per input column

## Recovered weight matrix

Cells show the recovered weight; a mismatch with the true weight is marked.

| neuron | x0 | x1 | x2 | x3 | x4 | x5 | x6 | x7 | x8 | x9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | -2 | +4 | -7 | +5 | -2 | -1 | +2 | +2 | -7 | +4 |
| 1 | -3 | -7 | -5 | -2 | -1 | -3 | +2 | -1 | +2 | -1 |
| 2 | -2 | +5 | -1 | +5 | +3 | +4 | +7 | +4 | +3 | -1 |
| 3 | +3 | +3 | -2 | +3 | +1 | -7 | -4 | -7 | -5 | -5 |
| 4 | -1 | -4 | +4 | -6 | +7 | -6 | +4 | -1 | +1 | -1 |
| 5 | +1 | -1 | -3 | +4 | -3 | +4 | -2 | -2 | +7 | -5 |

## Per column

| column | recovered |
|---|---|
| 0 | 6/6 |
| 1 | 6/6 |
| 2 | 6/6 |
| 3 | 6/6 |
| 4 | 6/6 |
| 5 | 6/6 |
| 6 | 6/6 |
| 7 | 6/6 |
| 8 | 6/6 |
| 9 | 6/6 |

## Where the campaigns disagreed

One campaign is not quite enough: the weakest neuron's leak profile is
a plateau, so `argmax` lands arbitrarily and occasionally flips a weight.
Independent campaigns fail on different cells, so the majority clears it.

| cell | votes | taken |
|---|---|---|
| x3 neuron 0 | +6, +5, +5 | +5 |
| x9 neuron 5 | -5, -7, -5 | -5 |
