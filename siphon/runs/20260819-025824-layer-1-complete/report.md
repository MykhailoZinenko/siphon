# Layer 1, complete

Recovered **59/60** weights across 10 input columns.

- profiling campaigns used: 1 (`campaign_column`)
- columns whose templates were transferred: 9/10

## Recovered weight matrix

Cells show the recovered weight; a mismatch with the true weight is marked.

| neuron | x0 | x1 | x2 | x3 | x4 | x5 | x6 | x7 | x8 | x9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | -2 | +4 | -7 | +5 | -2 | -1 | +2 | +2 | -7 | +4 |
| 1 | -3 | -7 | -5 | -2 | -1 | -3 | +2 | -1 | +2 | -1 |
| 2 | -2 | +5 | -1 | +5 | +3 | +4 | +7 | +4 | +3 | -1 |
| 3 | +3 | +3 | -2 | +3 | +1 | -7 | -4 | -7 | -5 | -5 |
| 4 | -1 | -4 | +4 | -6 | +7 | -6 | +4 | -1 | +1 | -1 |
| 5 | +1 | -1 | -3 | +4 | -3 | +4 | -2 | -2 | +7 | **-7** (true -5) |

## Per column

| column | profiling campaign | transferred | recovered |
|---|---|---|---|
| 0 | `campaign_column` | yes | 6/6 |
| 1 | `campaign_column` | no | 6/6 |
| 2 | `campaign_column` | yes | 6/6 |
| 3 | `campaign_column` | yes | 6/6 |
| 4 | `campaign_column` | yes | 6/6 |
| 5 | `campaign_column` | yes | 6/6 |
| 6 | `campaign_column` | yes | 6/6 |
| 7 | `campaign_column` | yes | 6/6 |
| 8 | `campaign_column` | yes | 6/6 |
| 9 | `campaign_column` | yes | 5/6 |

## Not recovered

- column 9, neuron 5: expected -5, got -7 (coverage 100%, margin 184)
