# Template transfer between input columns

Each campaign profiles on one input column; each attack set is captured on
one input column. A cell is the number of weights recovered when the row's
templates score the column's attack traces. Off-diagonal cells are transfers.

| profiling \ attack | x0 | x1 | x5 |
|---|---|---|---|
| x0 | 6/6 | 6/6 | 6/6 |
| x1 | 6/6 | 6/6 | 6/6 |
| x5 | 6/6 | 6/6 | 6/6 |

## Margins

Distance between the winning hypothesis and the runner-up, per neuron.

| profiling | attack | margins |
|---|---|---|
| x0 | x0 | 108,334, 22,344, 27,358, 23,869, 5,369, 4,772 |
| x0 | x1 | 624, 19,801, 889, 31,504, 92,888, 4,878 |
| x0 | x5 | 3,460, 15,826, 4,422, 33,744, 1,326, 357 |
| x1 | x0 | 104,668, 33,626, 23,982, 25,264, 6,476, 4,336 |
| x1 | x1 | 731, 20,999, 1,130, 33,596, 93,352, 4,497 |
| x1 | x5 | 3,420, 23,796, 4,871, 42,196, 1,577, 239 |
| x5 | x0 | 92,055, 19,366, 26,553, 22,329, 4,665, 5,128 |
| x5 | x1 | 703, 18,771, 574, 29,573, 86,344, 5,099 |
| x5 | x5 | 2,745, 13,880, 3,778, 35,036, 1,274, 297 |
