# Extracted network

```json
{
  "L1_W": [
    [
      -6,
      -3,
      7,
      -4,
      6,
      1,
      7,
      6,
      -7,
      -1
    ],
    [
      1,
      4,
      3,
      1,
      2,
      0,
      -7,
      2,
      5,
      7
    ],
    [
      -1,
      6,
      -7,
      3,
      5,
      -6,
      -3,
      6,
      2,
      3
    ],
    [
      -3,
      -2,
      -1,
      -4,
      7,
      6,
      3,
      5,
      -6,
      -2
    ],
    [
      3,
      7,
      -3,
      3,
      0,
      -7,
      0,
      -2,
      -6,
      -5
    ],
    [
      -3,
      -2,
      -4,
      7,
      7,
      1,
      0,
      -2,
      1,
      -5
    ]
  ],
  "L1_B": [
    4,
    -9,
    1,
    9,
    -16,
    17
  ],
  "L1_inv_scale": [
    55.650000000000574,
    50.80000000000051,
    31.80000000000024,
    29.75000000000021,
    37.100000000000314,
    28.500000000000192
  ],
  "L2_W": [
    0,
    -1,
    -6,
    -5,
    -1,
    0
  ],
  "L2_B": [
    -3
  ],
  "note": "L2 scale not recovered; it does not affect decisions"
}
```

## Against the known network

- layer-1 weights: **60/60**
- layer-1 biases exact: 5/6
- layer-2 weights: **6/6**
- layer-2 bias exact: yes

On 50000 random int8 inputs:

- hidden vector exact: **99.704%**
- individual activations: 99.951%
- **decision agreement: 100.000%**

The layer-2 scale is not recovered and is not needed: requantisation
is monotone, so the decision follows the sign of `acc2 + b2`.
