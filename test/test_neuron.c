#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "../src/neuron.h"
#include "../src/value.h"
#include "../src/vector.h"
#include "utils.h"

/*
    Test for Neuron module functionality:
    1. Creates a neuron with specified number of inputs
    2. Tests forward pass with input values
    3. Tests parameter collection
    4. Tests neuron with single input
    5. Tests neuron creation with zero inputs fails
*/

static int tests_passed = 0;

/* Build a 3-input neuron and check that weights, bias, and dimensions are initialized. */
static int scenario_neuron_create_three_inputs(void) {
    Neuron *n = neuron_create(3);
    int ok = (n != NULL && n->nin == 3 && n->weights != NULL && n->bias != NULL);
    if (!ok)
        fail("Failed to create neuron correctly");
    neuron_free(n);
    return ok;
}

/* Run one forward pass with three fixed inputs and compare the scalar output to the manual dot-product formula. */
static int scenario_neuron_forward_three_inputs(void) {
    Neuron *n = neuron_create(3);
    if (n == NULL) {
        fail("neuron_create failed");
        return 0;
    }
    Value *x1 = value_create_leaf(1.0);
    Value *x2 = value_create_leaf(2.0);
    Value *x3 = value_create_leaf(3.0);
    Value *inputs[] = {x1, x2, x3};
    Value *output = neuron_forward(n, inputs);
    if (output == NULL) {
        fail("Forward pass returned NULL");
        value_release(x1);
        value_release(x2);
        value_release(x3);
        neuron_free(n);
        return 0;
    }
    printf("Input values:\n  ");
    value_print_compact(x1);
    printf("\n  ");
    value_print_compact(x2);
    printf("\n  ");
    value_print_compact(x3);
    printf("\n");
    printf("Neuron output: ");
    value_print_compact(output);
    printf("\n");
    double expected_output = (1.0 * n->weights[0]->data + 2.0 * n->weights[1]->data +
                              3.0 * n->weights[2]->data) +
                             n->bias->data;
    int ok = ((int)(output->data * 1000000) == (int)(expected_output * 1000000));
    if (!ok)
        printf("\033[31mFAIL\033[0m: Forward pass returned output: %f (expected: %f)\n", output->data,
               expected_output);
    value_release(x1);
    value_release(x2);
    value_release(x3);
    value_release(output);
    neuron_free(n);
    return ok;
}

/* Collect all trainable parameters (three weights plus bias) and verify the count matches expectations. */
static int scenario_neuron_parameters(void) {
    Neuron *n = neuron_create(3);
    if (n == NULL) {
        fail("neuron_create failed");
        return 0;
    }
    Vector *params = neuron_parameters(n);
    int ok = (params != NULL && params->size == 4);
    if (ok) {
        printf("Number of parameters: %zu (expected: 4)\n", params->size);
        printf("Parameters:\n");
        for (size_t i = 0; i < params->size; i++) {
            printf("  ");
            value_print(params->data[i]);
        }
    } else {
        printf("\033[31mFAIL\033[0m: Parameter collection incorrect (got %zu, expected 4)\n",
               params ? params->size : 0);
    }
    vector_free(params);
    neuron_free(n);
    return ok;
}

/* Minimal case: one input dimension, one forward pass, and a non-NULL output (smoke test for nin == 1). */
static int scenario_neuron_forward_one_input(void) {
    Neuron *n_one = neuron_create(1);
    if (n_one == NULL) {
        fail("neuron_create failed");
        return 0;
    }
    Value *single_input = value_create_leaf(5.0);
    Value *single_inputs[] = {single_input};
    Value *output_one = neuron_forward(n_one, single_inputs);
    if (output_one == NULL) {
        fail("1-input neuron forward pass failed");
        value_release(single_input);
        neuron_free(n_one);
        return 0;
    }
    printf("Single input value: ");
    value_print_compact(single_input);
    printf("\n");
    printf("Neuron output: ");
    value_print_compact(output_one);
    printf("\n");
    value_release(single_input);
    value_release(output_one);
    neuron_free(n_one);
    return 1;
}

/* Constructor now rejects nin == 0, so creation should fail cleanly. */
static int scenario_neuron_create_zero_inputs_rejected(void) {
    Neuron *n = neuron_create(0);
    if (n != NULL) {
        fail("neuron_create(0) should return NULL");
        neuron_free(n);
        return 0;
    }
    return 1;
}

int main(void) {
    printf("\n------------------------\n");
    printf("Testing neuron.c\n");
    printf("------------------------\n\n");

    int total_tests = 5;

    /* ------------------------------------------------------------------ */
    printf("> Test 1: Creating neuron with 3 inputs\n");
    if (scenario_neuron_create_three_inputs()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 2: Testing forward pass with 3 inputs\n");
    if (scenario_neuron_forward_three_inputs()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 3: Testing parameter collection\n");
    if (scenario_neuron_parameters()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 4: Testing neuron with 1 input\n");
    if (scenario_neuron_forward_one_input()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 5: Testing neuron_create rejects zero inputs\n");
    if (scenario_neuron_create_zero_inputs_rejected()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    printf(">>> Tests passed: %d/%d\n", tests_passed, total_tests);
    return (tests_passed == total_tests) ? 0 : 1;
}
