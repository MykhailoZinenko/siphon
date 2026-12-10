# Layer 1, complete

Recovered **18/18** weights across 3 input columns.

- profiling campaigns used: 1 (`campaign_column`)
- columns whose templates were transferred: 2/3

## Recovered weight matrix

Cells show the recovered weight; a mismatch with the true weight is marked.

| neuron | x0 | x1 | x5 |
|---|---|---|---|
| 0 | -2 | +4 | -1 |
| 1 | -3 | -7 | -3 |
| 2 | -2 | +5 | +4 |
| 3 | +3 | +3 | -7 |
| 4 | -1 | -4 | -6 |
| 5 | +1 | -1 | +4 |

## Per column

| column | profiling campaign | transferred | recovered |
|---|---|---|---|
| 0 | `campaign_column` | yes | 6/6 |
| 1 | `campaign_column` | no | 6/6 |
| 5 | `campaign_column` | yes | 6/6 |
