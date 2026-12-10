/* Adapted from Xiaolu Hou's reference MNIST firmware, repository
 * XIAOLUHOU/SCA_on_QNN, directory Husky_implementation (one FC1 neuron,
 * 784 int8 weights, int32 accumulator, Husky/SAM4S).
 *
 * This copy is MODIFIED for this thesis: it adds the 'z' serial command,
 * which zeroes the whole input vector, and the input_base mechanism, which
 * lets a probe override one input index at a time and restores it afterward.
 * See handle_zero() and handle() below.
 *
 * Upstream licence: not established; none is asserted here.
 */
#include <stdint.h>
#include "data.h"
#include "hal.h"
#define SS_VER SS_VER_2_1
#include "simpleserial/simpleserial.h"

/* Fixed input vector, with one element temporarily changed per command. */
static int8_t input_q[HUSKY_FC1_INPUT_SIZE];

/* What a probe restores to. Normally the fixed image, as in the original
   firmware. Command 'z' switches it to all zeros, which is what an attacker who
   supplies whole images can do: an int8 input of 0 contributes w*0 = 0, so the
   accumulator holds only the probed product and the leak is not buried under
   783 other terms. This is a harness capability, not an extra privilege - a
   real attacker chooses the input. */
static int8_t input_base[HUSKY_FC1_INPUT_SIZE];

/* MAC from zero, corrected bias, requantization, and ReLU. */
__attribute__((noinline))
static int8_t neuron_forward(void)
{
    int32_t acc = 0;
    for (uint16_t i = 0; i < HUSKY_FC1_INPUT_SIZE; ++i) {
        acc += (int32_t)input_q[i] * (int32_t)husky_fc1_neuron0_weight_int8[i];
    }
    acc += HUSKY_FC1_CORRECTED_BIAS_INT32;

    /* Q31 requantization: nearest, ties to even. */
    const int64_t product = (int64_t)acc * HUSKY_FC1_REQUANT_Q31;
    const uint64_t abs_product = product < 0
        ? (uint64_t)(-(product + 1)) + 1u : (uint64_t)product;
    const unsigned bits = 31u - HUSKY_FC1_REQUANT_SHIFT;
    uint64_t whole = abs_product >> bits;
    const uint64_t remainder = abs_product & ((UINT64_C(1) << bits) - 1u);
    const uint64_t half = UINT64_C(1) << (bits - 1u);
    if (remainder > half || (remainder == half && (whole & 1u))) ++whole;
    int64_t code = (product < 0 ? -(int64_t)whole : (int64_t)whole)
                   + HUSKY_FC1_OUTPUT_ZP;
    if (code < HUSKY_FC1_OUTPUT_ZP) code = HUSKY_FC1_OUTPUT_ZP;
    if (code < -128) code = -128;
    if (code > 127) code = 127;
    return (int8_t)code;
}

/* SimpleSerial v2.1: 'p', scmd = signed input byte, payload = index (little-endian). */
static uint8_t handle(uint8_t cmd, uint8_t scmd, uint8_t len, uint8_t *buf)
{
    (void)cmd;
    (void)len;
    const uint16_t index = (uint16_t)buf[0] | ((uint16_t)buf[1] << 8);
    input_q[index] = (int8_t)scmd;

    trigger_high();
    uint8_t answer = (uint8_t)neuron_forward();
    trigger_low();

    input_q[index] = input_base[index];
    simpleserial_put('r', 1u, &answer);
    return 0u;
}

/* 'z': scmd 0 restores the fixed image, non-zero zeroes the whole input. */
static uint8_t handle_zero(uint8_t cmd, uint8_t scmd, uint8_t len, uint8_t *buf)
{
    (void)cmd;
    (void)len;
    (void)buf;
    for (uint16_t i = 0; i < HUSKY_FC1_INPUT_SIZE; ++i) {
        input_base[i] = scmd ? (int8_t)0 : husky_fixed_input_int8[i];
        input_q[i] = input_base[i];
    }
    return 0u;
}

int main(void)
{
    platform_init();
    init_uart();
    trigger_setup();
    simpleserial_init();
    for (uint16_t i = 0; i < HUSKY_FC1_INPUT_SIZE; ++i)
        input_base[i] = input_q[i] = husky_fixed_input_int8[i];
    simpleserial_addcmd('p', 2u, handle);
    simpleserial_addcmd('z', 1u, handle_zero);
    while (1) simpleserial_get();
}
