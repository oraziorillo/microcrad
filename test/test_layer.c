#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "../src/layer.h"
#include "../src/value.h"
#include "../src/vector.h"
#include "utils.h"

/*
    Tests for Layer module functionality:
    1. Creates a layer with specified dimensions
    2. Tests forward pass with input values
    3. Tests parameter collection
    4. Tests layer printing
    5. Tests layer with single neuron
    6. Tests layer with many neurons
    7. Rejects zero-input layers
    8. Rejects zero-output layers
*/

static int tests_passed = 0;

/* Create a layer with two neurons over three inputs and validate neuron shapes. */
static int scenario_layer_create_two_neurons(void) {
    Layer *l = layer_create(3, 2);
    int ok = (l != NULL && l->nout == 2 && l->neurons != NULL);
    if (ok) {
        ok = (l->neurons[0] != NULL && l->neurons[0]->nin == 3 && l->neurons[1] != NULL &&
              l->neurons[1]->nin == 3);
    }
    if (ok)
        printf("Layer created: nout=%u, each neuron has nin=%u\n", l->nout, l->neurons[0]->nin);
    else
        fail("Failed to create layer correctly");
    layer_free(l);
    return ok;
}

/* Forward through both neurons; compare each output to the manual pre-ReLU sum (then ReLU clamp). */
static int scenario_layer_forward_two_neurons(void) {
    Layer *l = layer_create(3, 2);
    if (l == NULL) {
        fail("layer_create failed");
        return 0;
    }
    Value *x1 = value_create_leaf(1.0);
    Value *x2 = value_create_leaf(2.0);
    Value *x3 = value_create_leaf(3.0);
    Value *inputs[] = {x1, x2, x3};
    Value **outputs = layer_forward(l, inputs);
    int ok = (outputs != NULL && outputs[0] != NULL && outputs[1] != NULL);
    if (ok) {
        for (uint32_t i = 0; i < l->nout; i++) {
            Neuron *ni = l->neurons[i];
            double expected = 0.0;
            for (uint32_t j = 0; j < ni->nin; j++)
                expected += ni->weights[j]->data * inputs[j]->data;
            expected += ni->bias->data;
            if (expected < 0)
                expected = 0.0;
            if ((int)(outputs[i]->data * 1000000) != (int)(expected * 1000000)) {
                ok = 0;
                printf("\033[31mFAIL\033[0m: Output[%u] = %f (expected %f)\n", i, outputs[i]->data,
                       expected);
                break;
            }
        }
    }
    if (ok && outputs != NULL) {
        printf("Output[0]: ");
        value_print_compact(outputs[0]);
        printf("\n");
        printf("Output[1]: ");
        value_print_compact(outputs[1]);
        printf("\n");
    } else if (outputs == NULL) {
        fail("Forward pass returned NULL");
    }
    value_release(x1);
    value_release(x2);
    value_release(x3);
    if (outputs != NULL) {
        for (uint32_t i = 0; i < l->nout; i++)
            value_release(outputs[i]);
        free(outputs);
    }
    layer_free(l);
    return ok;
}

/* layer_parameters should return eight values: two neurons times (three weights plus one bias each). */
static int scenario_layer_parameters(void) {
    Layer *l = layer_create(3, 2);
    if (l == NULL) {
        fail("layer_create failed");
        return 0;
    }
    Vector *params = layer_parameters(l);
    int expected_params = 2 * (3 + 1);
    int ok = (params != NULL && (int)params->size == expected_params);
    if (ok) {
        printf("Number of parameters: %zu (expected: %d)\n", params->size, expected_params);
        printf("Parameters:\n");
        for (size_t i = 0; i < params->size; i++) {
            printf("  [%zu] ", i);
            value_print(params->data[i]);
        }
    } else {
        printf("\033[31mFAIL\033[0m: Parameter collection incorrect (got %zu, expected %d)\n",
               params ? params->size : 0, expected_params);
    }
    vector_free(params);
    layer_free(l);
    return ok;
}

/* Exercise layer_print for human-readable output (pass is by inspection in the log). */
static int scenario_layer_print(void) {
    Layer *l = layer_create(3, 2);
    if (l == NULL) {
        fail("layer_create failed");
        return 0;
    }
    printf("Printing layer:\n");
    layer_print(l, "hidden", 0);
    layer_free(l);
    return 1;
}

/* One output neuron: compare forward output to the same manual ReLU formula as above. */
static int scenario_layer_single_neuron(void) {
    Layer *l_single = layer_create(3, 1);
    int ok = (l_single != NULL && l_single->nout == 1 && l_single->neurons[0]->nin == 3);
    if (!ok) {
        fail("Failed to create single-neuron layer");
        layer_free(l_single);
        return 0;
    }
    Value *x1 = value_create_leaf(1.0);
    Value *x2 = value_create_leaf(2.0);
    Value *x3 = value_create_leaf(3.0);
    Value *inputs[] = {x1, x2, x3};
    Value **out_single = layer_forward(l_single, inputs);
    if (out_single == NULL || out_single[0] == NULL) {
        fail("Single neuron forward pass returned NULL");
        value_release(x1);
        value_release(x2);
        value_release(x3);
        layer_free(l_single);
        return 0;
    }
    Neuron *ns = l_single->neurons[0];
    double expected = 0.0;
    for (uint32_t j = 0; j < ns->nin; j++)
        expected += ns->weights[j]->data * inputs[j]->data;
    expected += ns->bias->data;
    if (expected < 0)
        expected = 0.0;
    ok = ((int)(out_single[0]->data * 1000000) == (int)(expected * 1000000));
    if (ok) {
        printf("Single neuron output: ");
        value_print_compact(out_single[0]);
        printf("\n");
    } else {
        printf("\033[31mFAIL\033[0m: Single neuron output = %f (expected %f)\n", out_single[0]->data,
               expected);
    }
    for (uint32_t i = 0; i < l_single->nout; i++)
        value_release(out_single[i]);
    free(out_single);
    value_release(x1);
    value_release(x2);
    value_release(x3);
    layer_free(l_single);
    return ok;
}

/* Wider layer: five neurons over two inputs; check forward outputs exist and parameter count is 15. */
static int scenario_layer_wide_five_outputs(void) {
    Layer *l_wide = layer_create(2, 5);
    int ok = (l_wide != NULL && l_wide->nout == 5);
    if (!ok) {
        fail("Failed to create wide layer");
        layer_free(l_wide);
        return 0;
    }
    Value *w1 = value_create_leaf(0.5);
    Value *w2 = value_create_leaf(-0.3);
    Value *wide_inputs[] = {w1, w2};
    Value **out_wide = layer_forward(l_wide, wide_inputs);
    if (out_wide == NULL) {
        fail("Wide layer forward pass returned NULL");
        value_release(w1);
        value_release(w2);
        layer_free(l_wide);
        return 0;
    }
    int all_valid = 1;
    for (uint32_t i = 0; i < 5; i++) {
        if (out_wide[i] == NULL) {
            all_valid = 0;
            break;
        }
    }
    if (!all_valid) {
        fail("Some wide layer outputs are NULL");
        for (uint32_t i = 0; i < 5; i++)
            if (out_wide[i])
                value_release(out_wide[i]);
        free(out_wide);
        value_release(w1);
        value_release(w2);
        layer_free(l_wide);
        return 0;
    }
    Vector *wide_params = layer_parameters(l_wide);
    ok = (wide_params != NULL && (int)wide_params->size == 15);
    if (ok) {
        printf("Wide layer: 5 neurons, %zu parameters (expected 15)\n", wide_params->size);
        for (uint32_t i = 0; i < 5; i++)
            printf("  Output[%u] = %f\n", i, out_wide[i]->data);
    } else {
        printf("\033[31mFAIL\033[0m: Wide layer parameter count incorrect (got %zu, expected 15)\n",
               wide_params ? wide_params->size : 0);
    }
    vector_free(wide_params);
    for (uint32_t i = 0; i < 5; i++)
        value_release(out_wide[i]);
    free(out_wide);
    value_release(w1);
    value_release(w2);
    layer_free(l_wide);
    return ok;
}

/* Constructor should reject zero input width rather than delegating an invalid shape downstream. */
static int scenario_layer_create_zero_inputs_rejected(void) {
    Layer *l = layer_create(0, 1);
    if (l != NULL) {
        fail("layer_create(0, 1) should return NULL");
        layer_free(l);
        return 0;
    }
    return 1;
}

/* Constructor should reject zero output width instead of creating an unusable empty layer. */
static int scenario_layer_create_zero_outputs_rejected(void) {
    Layer *l = layer_create(1, 0);
    if (l != NULL) {
        fail("layer_create(1, 0) should return NULL");
        layer_free(l);
        return 0;
    }
    return 1;
}

int main(void) {
    printf("\n------------------------\n");
    printf("Testing layer.c\n");
    printf("------------------------\n\n");

    int total_tests = 8;

    /* ------------------------------------------------------------------ */
    printf("> Test 1: Creating layer with 3 inputs and 2 neurons\n");
    if (scenario_layer_create_two_neurons()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 2: Testing forward pass with 3 inputs through 2-neuron layer\n");
    if (scenario_layer_forward_two_neurons()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 3: Testing parameter collection\n");
    if (scenario_layer_parameters()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 4: Testing layer_print\n");
    if (scenario_layer_print()) {
        printf("\033[32mPASS\033[0m (visual inspection)\n");
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 5: Testing layer with single neuron (3 inputs, 1 output)\n");
    if (scenario_layer_single_neuron()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 6: Testing layer with many neurons (2 inputs, 5 outputs)\n");
    if (scenario_layer_wide_five_outputs()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 7: Testing layer_create rejects zero inputs\n");
    if (scenario_layer_create_zero_inputs_rejected()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 8: Testing layer_create rejects zero outputs\n");
    if (scenario_layer_create_zero_outputs_rejected()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    printf(">>> Tests passed: %d/%d\n", tests_passed, total_tests);
    return (tests_passed == total_tests) ? 0 : 1;
}
