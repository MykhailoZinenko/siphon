#ifndef NETWORK_CONFIG_H
#define NETWORK_CONFIG_H

#include <stdint.h>

#define NET_INPUTS 10
#define NET_L1 6
#define NET_L2 1

// input quantization parameters 
static const float INPUT_SCALE = 1.0f;   // inputs are already scaled in the dataset
static const int INPUT_ZERO_POINT = 0; // we use symmetric quantization

// values for layer 1
static const int8_t L1_W[NET_L1][NET_INPUTS] = {
    { 18, -16, -29, -33, -118, -101, 10, -6, 117, -67 },
    { 89, -63, -92, -81, -27, -79, 101, 80, 77, -20 },
    { -121, -63, -14, 23, -13, 26, -32, 37, -121, 105 },
    { 9, -90, 80, -33, 96, -56, 100, -124, -18, -82 },
    { -17, -27, 124, -28, 65, 29, -29, -13, -109, 27 },
    { -27, -71, -87, -94, 101, -44, 95, -104, -111, -35 }
};

static const int32_t L1_B[NET_L1] = { 19, -2, 8, 9, 5, 15 };

static const int32_t L1_M0[NET_L1] = { 52109212, 29153817, 52627672, 33609886, 31630853, 48408308 };
static const int32_t L1_N[NET_L1] = { 4, 4, 4, 4, 4, 4 };

static const int ACT1_SCALE_INV = 0; // we are not using this parameter

// values for layer 2
static const int8_t L2_W[NET_L2][NET_L1] = {
    { -45, -115, -90, 116, -102, 56 }
};

static const int32_t L2_B[NET_L2] = { -1 };

static const int32_t L2_M0[NET_L2] = { 1281899977 };
static const int32_t L2_N[NET_L2] = { 0 };
#endif
