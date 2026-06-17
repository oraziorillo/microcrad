#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "../src/mlp.h"
#include "../src/value.h"
#include "../src/vector.h"
#include "utils.h"

/*
    Tests for MLP module functionality:
    1. Creates an MLP with specified architecture
    2. Tests forward pass through the full network
    3. Tests parameter collection
    4. Tests MLP printing
    5. Tests single-layer MLP
    6. Tests deeper MLP (multiple layers)
    7. Rejects zero-input networks
    8. Rejects NULL layer-width arrays
    9. Rejects zero-layer networks
    10. Rejects layers with zero outputs
    11. Preserves caller-owned inputs across repeated forwards
 */

static int tests_passed = 0;

static void release_outputs(Value **outputs, uint32_t nout) {
    if (outputs == NULL)
        return;
    for (uint32_t i = 0; i < nout; i++)
        value_release(outputs[i]);
    free(outputs);
}

/* Two-layer network 3 -> 4 -> 2: verify layer count and per-neuron input widths after construction. */
static int scenario_mlp_create_architecture_3_4_2(void) {
    uint32_t nouts_1[] = {4, 2};
    MLP *mlp = mlp_create(3, nouts_1, 2);
    int ok = (mlp != NULL && mlp->n_layers == 2 && mlp->layers != NULL);
    if (ok) {
        ok = (mlp->layers[0] != NULL && mlp->layers[0]->nout == 4);
        if (ok) {
            for (uint32_t i = 0; i < 4; i++) {
                if (mlp->layers[0]->neurons[i]->nin != 3) {
                    ok = 0;
                    break;
                }
            }
        }
        if (ok)
            ok = (mlp->layers[1] != NULL && mlp->layers[1]->nout == 2);
    }
    if (ok) {
        printf("MLP created: %u layers\n", mlp->n_layers);
        printf("  Layer 0: %u neurons, each with %u inputs\n", mlp->layers[0]->nout,
               mlp->layers[0]->neurons[0]->nin);
        printf("  Layer 1: %u neurons, each with %u inputs\n", mlp->layers[1]->nout,
               mlp->layers[1]->neurons[0]->nin);
    } else {
        fail("Failed to create MLP correctly");
    }
    mlp_free(mlp);
    return ok;
}

/* End-to-end forward on the same architecture; final activations should be non-negative after ReLU. */
static int scenario_mlp_forward_relu_outputs(void) {
    uint32_t nouts_1[] = {4, 2};
    MLP *mlp = mlp_create(3, nouts_1, 2);
    if (mlp == NULL) {
        fail("mlp_create failed");
        return 0;
    }
    Value *x1 = value_create_leaf(1.0);
    Value *x2 = value_create_leaf(2.0);
    Value *x3 = value_create_leaf(3.0);
    Value *inputs[] = {x1, x2, x3};
    Value **outputs = mlp_forward(mlp, inputs);
    uint32_t final_nout = mlp->layers[mlp->n_layers - 1]->nout;
    int ok = (outputs != NULL);
    if (ok) {
        int all_valid = 1;
        for (uint32_t i = 0; i < final_nout; i++) {
            if (outputs[i] == NULL) {
                all_valid = 0;
                break;
            }
        }
        if (all_valid) {
            printf("Forward pass produced %u outputs:\n", final_nout);
            for (uint32_t i = 0; i < final_nout; i++)
                printf("  Output[%u] = %f\n", i, outputs[i]->data);
            int relu_ok = 1;
            for (uint32_t i = 0; i < final_nout; i++) {
                if (outputs[i]->data < 0.0) {
                    relu_ok = 0;
                    break;
                }
            }
            ok = relu_ok;
            if (!relu_ok)
                fail("Some outputs are negative (ReLU not applied)");
        } else {
            ok = 0;
            fail("Some outputs are NULL");
        }
    } else {
        fail("Forward pass returned NULL");
    }
    value_release(x1);
    value_release(x2);
    value_release(x3);
    if (outputs != NULL) {
        for (uint32_t i = 0; i < final_nout; i++)
            value_release(outputs[i]);
        free(outputs);
    }
    mlp_free(mlp);
    return ok;
}

/* Sum parameter counts from layer_parameters on each layer; catches wiring mistakes in the MLP. */
static int scenario_mlp_parameters_per_layer(void) {
    uint32_t nouts_1[] = {4, 2};
    MLP *mlp = mlp_create(3, nouts_1, 2);
    if (mlp == NULL) {
        fail("mlp_create failed");
        return 0;
    }
    int param_test_ok = 1;
    size_t total_params = 0;
    for (uint32_t i = 0; i < mlp->n_layers; i++) {
        Vector *lp = layer_parameters(mlp->layers[i]);
        if (lp == NULL) {
            fail("Parameter collection failed");
            param_test_ok = 0;
            break;
        }
        size_t expected = (size_t)mlp->layers[i]->nout * (size_t)(mlp->layers[i]->neurons[0]->nin + 1);
        if (lp->size != expected) {
            printf("\033[31mFAIL\033[0m: Layer %u has %zu params (expected %u)\n", i, lp->size,
                   (uint32_t)expected);
            param_test_ok = 0;
            vector_free(lp);
            break;
        }
        total_params += lp->size;
        vector_free(lp);
    }
    if (param_test_ok) {
        printf("Total parameters across all layers: %zu\n", total_params);
        printf("Parameters per layer:\n");
        for (uint32_t i = 0; i < mlp->n_layers; i++) {
            uint32_t np = mlp->layers[i]->nout * (mlp->layers[i]->neurons[0]->nin + 1);
            printf("  Layer %u: %u params (%u neurons x %u weights + %u biases)\n", i, np,
                   mlp->layers[i]->nout, mlp->layers[i]->neurons[0]->nin, mlp->layers[i]->nout);
        }
    }
    mlp_free(mlp);
    return param_test_ok;
}

/* Smoke-test mlp_print so the formatted tree can be eyeballed in test output. */
static int scenario_mlp_print(void) {
    uint32_t nouts_1[] = {4, 2};
    MLP *mlp = mlp_create(3, nouts_1, 2);
    if (mlp == NULL) {
        fail("mlp_create failed");
        return 0;
    }
    printf("Printing MLP:\n");
    mlp_print(mlp);
    mlp_free(mlp);
    return 1;
}

/* Single hidden layer with one output neuron; compare to manual ReLU of the lone neuron's pre-activation. */
static int scenario_mlp_single_output_layer(void) {
    uint32_t nouts_single[] = {1};
    MLP *mlp_single = mlp_create(3, nouts_single, 1);
    int ok = (mlp_single != NULL && mlp_single->n_layers == 1);
    if (ok)
        ok = (mlp_single->layers[0]->nout == 1 && mlp_single->layers[0]->neurons[0]->nin == 3);
    if (!ok) {
        fail("Failed to create single-layer MLP");
        mlp_free(mlp_single);
        return 0;
    }
    Value *x1 = value_create_leaf(1.0);
    Value *x2 = value_create_leaf(2.0);
    Value *x3 = value_create_leaf(3.0);
    Value *inputs[] = {x1, x2, x3};
    Value **out_single = mlp_forward(mlp_single, inputs);
    if (out_single == NULL || out_single[0] == NULL) {
        fail("Single-layer forward pass returned NULL");
        value_release(x1);
        value_release(x2);
        value_release(x3);
        mlp_free(mlp_single);
        return 0;
    }
    Neuron *ns = mlp_single->layers[0]->neurons[0];
    double expected = 0.0;
    for (uint32_t j = 0; j < ns->nin; j++)
        expected += ns->weights[j]->data * inputs[j]->data;
    expected += ns->bias->data;
    if (expected < 0)
        expected = 0.0;
    ok = ((int)(out_single[0]->data * 1000000) == (int)(expected * 1000000));
    if (ok)
        printf("Single-layer MLP output: %f (expected %f)\n", out_single[0]->data, expected);
    else
        printf("\033[31mFAIL\033[0m: Single-layer output = %f (expected %f)\n", out_single[0]->data,
               expected);
    value_release(out_single[0]);
    free(out_single);
    value_release(x1);
    value_release(x2);
    value_release(x3);
    mlp_free(mlp_single);
    return ok;
}

/* Three hidden layers 2 -> 4 -> 4 -> 1 with different inputs; check non-NULL outputs and ReLU non-negativity. */
static int scenario_mlp_deep_three_layers(void) {
    uint32_t nouts_deep[] = {4, 4, 1};
    MLP *mlp_deep = mlp_create(2, nouts_deep, 3);
    int ok = (mlp_deep != NULL && mlp_deep->n_layers == 3);
    if (ok)
        ok = (mlp_deep->layers[0]->nout == 4 && mlp_deep->layers[1]->nout == 4 &&
              mlp_deep->layers[2]->nout == 1);
    if (!ok) {
        fail("Failed to create deep MLP");
        mlp_free(mlp_deep);
        return 0;
    }
    Value *d1 = value_create_leaf(0.5);
    Value *d2 = value_create_leaf(-1.5);
    Value *deep_inputs[] = {d1, d2};
    Value **out_deep = mlp_forward(mlp_deep, deep_inputs);
    uint32_t deep_final_nout = mlp_deep->layers[mlp_deep->n_layers - 1]->nout;
    if (out_deep == NULL) {
        fail("Deep MLP forward pass returned NULL");
        value_release(d1);
        value_release(d2);
        mlp_free(mlp_deep);
        return 0;
    }
    int all_valid = 1;
    for (uint32_t i = 0; i < deep_final_nout; i++) {
        if (out_deep[i] == NULL) {
            all_valid = 0;
            break;
        }
    }
    if (!all_valid) {
        fail("Some deep MLP outputs are NULL");
        for (uint32_t i = 0; i < deep_final_nout; i++)
            if (out_deep[i])
                value_release(out_deep[i]);
        free(out_deep);
        value_release(d1);
        value_release(d2);
        mlp_free(mlp_deep);
        return 0;
    }
    printf("Deep MLP: 3 layers, final output count = %u\n", deep_final_nout);
    for (uint32_t i = 0; i < deep_final_nout; i++)
        printf("  Output[%u] = %f\n", i, out_deep[i]->data);
    int relu_ok = 1;
    for (uint32_t i = 0; i < deep_final_nout; i++) {
        if (out_deep[i]->data < 0.0) {
            relu_ok = 0;
            break;
        }
    }
    if (!relu_ok)
        fail("Deep MLP outputs are negative");
    ok = relu_ok;
    for (uint32_t i = 0; i < deep_final_nout; i++)
        value_release(out_deep[i]);
    free(out_deep);
    value_release(d1);
    value_release(d2);
    mlp_free(mlp_deep);
    return ok;
}

/* Caller-owned inputs must survive forward passes; only intermediate outputs should be released internally. */
static int scenario_mlp_forward_preserves_input_ownership(void) {
    uint32_t nouts[] = {3, 1};
    MLP *mlp = mlp_create(2, nouts, 2);
    if (mlp == NULL) {
        fail("mlp_create failed");
        return 0;
    }

    int ok = 1;
    for (int pass = 0; pass < 2; pass++) {
        Value *x0 = value_create_leaf(0.25 + pass);
        Value *x1 = value_create_leaf(-0.50 + pass);
        Value *inputs[] = {x0, x1};
        Value **outputs = mlp_forward(mlp, inputs);

        if (outputs == NULL || outputs[0] == NULL) {
            fail("Forward pass returned NULL");
            ok = 0;
            value_release(x0);
            value_release(x1);
            release_outputs(outputs, 1);
            break;
        }
        release_outputs(outputs, 1);
        if (x0->ref_count != 1 || x1->ref_count != 1) {
            fail("Input references did not return to caller ownership after releasing outputs");
            ok = 0;
        }
        value_release(x0);
        value_release(x1);
        if (!ok)
            break;
    }

    mlp_free(mlp);
    return ok;
}

/* Constructor should reject zero input width immediately. */
static int scenario_mlp_create_zero_inputs_rejected(void) {
    uint32_t nouts[] = {1};
    MLP *mlp = mlp_create(0, nouts, 1);
    if (mlp != NULL) {
        fail("mlp_create(0, nouts, 1) should return NULL");
        mlp_free(mlp);
        return 0;
    }
    return 1;
}

/* Constructor should reject missing layer-width metadata. */
static int scenario_mlp_create_null_nouts_rejected(void) {
    MLP *mlp = mlp_create(1, NULL, 1);
    if (mlp != NULL) {
        fail("mlp_create(1, NULL, 1) should return NULL");
        mlp_free(mlp);
        return 0;
    }
    return 1;
}

/* Constructor should reject empty network definitions. */
static int scenario_mlp_create_zero_layers_rejected(void) {
    uint32_t nouts[] = {1};
    MLP *mlp = mlp_create(1, nouts, 0);
    if (mlp != NULL) {
        fail("mlp_create(1, nouts, 0) should return NULL");
        mlp_free(mlp);
        return 0;
    }
    return 1;
}

/* Constructor should reject any architecture containing a zero-width output layer. */
static int scenario_mlp_create_zero_output_layer_rejected(void) {
    uint32_t nouts[] = {0};
    MLP *mlp = mlp_create(1, nouts, 1);
    if (mlp != NULL) {
        fail("mlp_create(1, {0}, 1) should return NULL");
        mlp_free(mlp);
        return 0;
    }
    return 1;
}

int main(void) {
    printf("\n------------------------\n");
    printf("Testing mlp.c\n");
    printf("------------------------\n\n");

    int total_tests = 11;

    /* ------------------------------------------------------------------ */
    printf("> Test 1: Creating MLP with architecture [3 -> 4, 2]\n");
    if (scenario_mlp_create_architecture_3_4_2()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 2: Testing forward pass through MLP\n");
    if (scenario_mlp_forward_relu_outputs()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 3: Testing parameter collection via layer_parameters\n");
    if (scenario_mlp_parameters_per_layer()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 4: Testing mlp_print\n");
    if (scenario_mlp_print()) {
        printf("\033[32mPASS\033[0m (visual inspection)\n");
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 5: Testing single-layer MLP (3 inputs -> 1 output)\n");
    if (scenario_mlp_single_output_layer()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 6: Testing deeper MLP (2 inputs -> 4, 4, 1)\n");
    if (scenario_mlp_deep_three_layers()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 7: Testing mlp_create rejects zero inputs\n");
    if (scenario_mlp_create_zero_inputs_rejected()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 8: Testing mlp_create rejects NULL nouts\n");
    if (scenario_mlp_create_null_nouts_rejected()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 9: Testing mlp_create rejects zero layers\n");
    if (scenario_mlp_create_zero_layers_rejected()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 10: Testing mlp_create rejects zero-width output layers\n");
    if (scenario_mlp_create_zero_output_layer_rejected()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 11: Testing caller-owned input lifetime across repeated forwards\n");
    if (scenario_mlp_forward_preserves_input_ownership()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    printf(">>> Tests passed: %d/%d\n", tests_passed, total_tests);
    return (tests_passed == total_tests) ? 0 : 1;
}
