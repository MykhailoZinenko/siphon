# Layer 1, complete

Recovered **4/60** weights across 10 input columns.

- profiling campaigns used: 3 (`campaign_column`, `campaign_column_c0`, `campaign_column_c5`), majority vote
- attack sets: 10, one per input column

## Recovered weight matrix

Cells show the recovered weight; a mismatch with the true weight is marked.

| neuron | x0 | x1 | x2 | x3 | x4 | x5 | x6 | x7 | x8 | x9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | **-2** (true -6) | **+4** (true -3) | **-7** (true +7) | **+5** (true -4) | **-2** (true +6) | **-1** (true +2) | **+2** (true +7) | **+2** (true +6) | -7 | **+4** (true -1) |
| 1 | **-3** (true +1) | **-7** (true +4) | **-5** (true +3) | **-2** (true +1) | **-1** (true +2) | **-3** (true +3) | **+2** (true -7) | **-1** (true +2) | **+2** (true +5) | **-1** (true +7) |
| 2 | **-2** (true -1) | **+5** (true +6) | **-1** (true -7) | **+5** (true +3) | **+3** (true +5) | +4 | **+7** (true -3) | **+4** (true +6) | **+3** (true +2) | **-1** (true +3) |
| 3 | **+3** (true -3) | **+3** (true -2) | **-2** (true -1) | **+3** (true -4) | **+1** (true +7) | **-7** (true +5) | **-4** (true +3) | **-7** (true +5) | **-5** (true -6) | **-5** (true -2) |
| 4 | **-1** (true +3) | **-4** (true +7) | **+4** (true -3) | **-6** (true +3) | **+7** (true +0) | **-6** (true +6) | **+4** (true +0) | **-1** (true -2) | **+1** (true -6) | **-1** (true -5) |
| 5 | **+1** (true -3) | **-1** (true -2) | **-3** (true -4) | **+4** (true +7) | **-3** (true +7) | **+4** (true +7) | **-2** (true +0) | -2 | **+7** (true +1) | -5 |

## Per column

| column | recovered |
|---|---|
| 0 | 0/6 |
| 1 | 0/6 |
| 2 | 0/6 |
| 3 | 0/6 |
| 4 | 0/6 |
| 5 | 1/6 |
| 6 | 0/6 |
| 7 | 1/6 |
| 8 | 1/6 |
| 9 | 1/6 |

## Not recovered

- column 0, neuron 0: expected -6, got -2 (coverage 98%, margin 174,497)
- column 0, neuron 1: expected +1, got -3 (coverage 98%, margin 1,937)
- column 0, neuron 2: expected -1, got -2 (coverage 98%, margin 1,371)
- column 0, neuron 3: expected -3, got +3 (coverage 98%, margin 42,874)
- column 0, neuron 4: expected +3, got -1 (coverage 98%, margin 6,476)
- column 0, neuron 5: expected -3, got +1 (coverage 98%, margin 4,317)
- column 1, neuron 0: expected -3, got +4 (coverage 98%, margin 913)
- column 1, neuron 1: expected +4, got -7 (coverage 98%, margin 104,269)
- column 1, neuron 2: expected +6, got +5 (coverage 98%, margin 82,365)
- column 1, neuron 3: expected -2, got +3 (coverage 98%, margin 56,569)
- column 1, neuron 4: expected +7, got -4 (coverage 98%, margin 93,352)
- column 1, neuron 5: expected -2, got -1 (coverage 98%, margin 4,423)
- column 2, neuron 0: expected +7, got -7 (coverage 98%, margin 1,207)
- column 2, neuron 1: expected +3, got -5 (coverage 98%, margin 94,096)
- column 2, neuron 2: expected -7, got -1 (coverage 98%, margin 1,699)
- column 2, neuron 3: expected -1, got -2 (coverage 98%, margin 6,746)
- column 2, neuron 4: expected -3, got +4 (coverage 98%, margin 59,747)
- column 2, neuron 5: expected -4, got -3 (coverage 98%, margin 2,138)
- column 3, neuron 0: expected -4, got +5 (coverage 98%, margin 1,064)
- column 3, neuron 1: expected +1, got -2 (coverage 98%, margin 1,839)
- column 3, neuron 2: expected +3, got +5 (coverage 98%, margin 106,119)
- column 3, neuron 3: expected -4, got +3 (coverage 98%, margin 59,866)
- column 3, neuron 4: expected +3, got -6 (coverage 98%, margin 1,375)
- column 3, neuron 5: expected +7, got +4 (coverage 98%, margin 1,024)
- column 4, neuron 0: expected +6, got -2 (coverage 98%, margin 165,105)
- column 4, neuron 1: expected +2, got -1 (coverage 98%, margin 1,856)
- column 4, neuron 2: expected +5, got +3 (coverage 98%, margin 2,520)
- column 4, neuron 3: expected +7, got +1 (coverage 98%, margin 8,897)
- column 4, neuron 4: expected +0, got +7 (coverage 98%, margin 101,350)
- column 4, neuron 5: expected +7, got -3 (coverage 98%, margin 2,439)
- column 5, neuron 0: expected +2, got -1 (coverage 98%, margin 2,574)
- column 5, neuron 1: expected +3, got -3 (coverage 98%, margin 1,548)
- column 5, neuron 3: expected +5, got -7 (coverage 98%, margin 56,932)
- column 5, neuron 4: expected +6, got -6 (coverage 98%, margin 1,577)
- column 5, neuron 5: expected +7, got +4 (coverage 98%, margin 1,503)
- column 6, neuron 0: expected +7, got +2 (coverage 98%, margin 162,723)
- column 6, neuron 1: expected -7, got +2 (coverage 98%, margin 1,445)
- column 6, neuron 2: expected -3, got +7 (coverage 98%, margin 50,254)
- column 6, neuron 3: expected +3, got -4 (coverage 98%, margin 31,997)
- column 6, neuron 4: expected +0, got +4 (coverage 98%, margin 64,774)
- column 6, neuron 5: expected +0, got -2 (coverage 98%, margin 185,983)
- column 7, neuron 0: expected +6, got +2 (coverage 98%, margin 148,150)
- column 7, neuron 1: expected +2, got -1 (coverage 98%, margin 2,408)
- column 7, neuron 2: expected +6, got +4 (coverage 98%, margin 91,463)
- column 7, neuron 3: expected +5, got -7 (coverage 98%, margin 63,679)
- column 7, neuron 4: expected -2, got -1 (coverage 98%, margin 5,807)
- column 8, neuron 1: expected +5, got +2 (coverage 98%, margin 1,758)
- column 8, neuron 2: expected +2, got +3 (coverage 98%, margin 2,749)
- column 8, neuron 3: expected -6, got -5 (coverage 98%, margin 16,926)
- column 8, neuron 4: expected -6, got +1 (coverage 98%, margin 6,768)
- column 8, neuron 5: expected +1, got +7 (coverage 98%, margin 725)
- column 9, neuron 0: expected -1, got +4 (coverage 98%, margin 612)
- column 9, neuron 1: expected +7, got -1 (coverage 98%, margin 2,011)
- column 9, neuron 2: expected +3, got -1 (coverage 98%, margin 2,236)
- column 9, neuron 3: expected -2, got -5 (coverage 98%, margin 20,527)
- column 9, neuron 4: expected -5, got -1 (coverage 98%, margin 3,883)
