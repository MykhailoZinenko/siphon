# Extracted network

```json
{
  "L1_W": [
    [
      -2,
      4,
      -7,
      5,
      -2,
      -1,
      2,
      2,
      -7,
      4
    ],
    [
      -3,
      -7,
      -5,
      -2,
      -1,
      -3,
      2,
      -1,
      2,
      -1
    ],
    [
      -2,
      5,
      -1,
      5,
      3,
      4,
      7,
      4,
      3,
      -1
    ],
    [
      3,
      3,
      -2,
      3,
      1,
      -7,
      -4,
      -7,
      -5,
      -5
    ],
    [
      -1,
      -4,
      4,
      -6,
      7,
      -6,
      4,
      -1,
      1,
      -1
    ],
    [
      1,
      -1,
      -3,
      4,
      -3,
      4,
      -2,
      -2,
      7,
      -5
    ]
  ],
  "L1_B": [
    -5,
    6,
    8,
    18,
    0,
    -2
  ],
  "L1_inv_scale": [
    27.250000000000174,
    38.30000000000033,
    36.80000000000031,
    60.55000000000065,
    28.500000000000192,
    24.25000000000013
  ],
  "L2_W": [
    7,
    -4,
    -3,
    -3,
    7,
    6
  ],
  "L2_B": [
    -1
  ],
  "note": "L2 scale not recovered; it does not affect decisions"
}
```

## Against the known network

- layer-1 weights: **60/60**
- layer-1 biases exact: 4/6
- layer-2 weights: **6/6**
- layer-2 bias exact: yes

On 50000 random int8 inputs:

- hidden vector exact: **99.312%**
- individual activations: 99.885%
- **decision agreement: 99.992%**

The layer-2 scale is not recovered and is not needed: requantisation
is monotone, so the decision follows the sign of `acc2 + b2`.
