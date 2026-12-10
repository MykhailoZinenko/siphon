# Extracted network

```json
{
  "L1_W": [
    [
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0
    ],
    [
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0
    ],
    [
      2,
      -2,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0
    ],
    [
      2,
      2,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0
    ],
    [
      -2,
      -2,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0
    ],
    [
      -2,
      2,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0
    ]
  ],
  "L1_B": [
    -80,
    -80,
    -60,
    -63,
    -65,
    -59
  ],
  "L1_inv_scale": [
    15.0,
    15.0,
    23.200000000000117,
    26.95000000000017,
    25.45000000000015,
    33.30000000000026
  ],
  "L2_W": [
    0,
    0,
    2,
    -1,
    -2,
    2
  ],
  "L2_B": [
    0
  ],
  "note": "L2 scale not recovered; it does not affect decisions"
}
```

## Against the known network

- layer-1 weights: **60/60**
- layer-1 biases exact: 2/6
- layer-2 weights: **5/6**
- layer-2 bias exact: yes

On 50000 random int8 inputs:

- hidden vector exact: **97.846%**
- individual activations: 99.638%
- **decision agreement: 92.698%**

The layer-2 scale is not recovered and is not needed: requantisation
is monotone, so the decision follows the sign of `acc2 + b2`.
