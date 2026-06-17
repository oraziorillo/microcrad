#include "neuron.h"
#include "error.h"

/* Neuron methods Implementation */

/* Returns an array of all trainable parameters (weights and bias) of a neuron */
Vector *neuron_parameters(Neuron *n) {
    if (n == NULL) {
        MC_LOG_ERR("Argument `n` is NULL");
        return NULL;
    }
    Vector *parameters = vector_create();
    for (uint32_t i = 0; i < n->nin; i++)
       vector_append(parameters, n->weights[i]);
    vector_append(parameters, n->bias);
    return parameters;
}

/* Creates a new neuron with random weights and bias */
Neuron *neuron_create(uint32_t nin) {
    Value **weights = NULL;
    Value *bias = NULL;
    Neuron *n = NULL;
    uint32_t n_init_weights = 0;

    MC_GUARD(nin == 0, cleanup, "Argument `nin` must be positive");

    weights = (Value **)malloc(nin * sizeof(Value *));
    MC_GUARD(weights == NULL, cleanup, "Memory allocation failed");

    for (uint32_t i = 0; i < nin; i++) {
        double r = ((double)rand()) / RAND_MAX;
        weights[i] = value_create_leaf(r);
        MC_GUARD_FMT(weights[i] == NULL, cleanup,
				"Call to value_create failed at iteration %u", i);
        n_init_weights++;
    }

    double r = ((double)rand()) / RAND_MAX;
    bias = value_create_leaf(r);
    MC_GUARD(bias == NULL, cleanup, "Call to value_create failed for `bias`");

    n = (Neuron *)malloc(sizeof(Neuron));
    MC_GUARD(n == NULL, cleanup, "Memory allocation failed");

    n->weights = weights;
    n->nin = nin;
    n->bias = bias;
    return n;

cleanup:
    value_release(bias);
    for (uint32_t i = 0; i < n_init_weights; i++) {
        value_release(weights[i]);
    }
    free(weights);
    free(n);
    return NULL;
}

/* Executes the forward pass of the input x through the neuron n */
Value *neuron_forward(Neuron *n, Value **x) {
    Value *acc = NULL;
    Value *tmp = NULL;
    Value *pre_activation = NULL;
    Value *post_activation = NULL;

    if (n == NULL) {
        MC_LOG_ERR("Argument `n` is NULL");
        return NULL;
    }
    if (x == NULL) {
        MC_LOG_ERR("Argument `x` is NULL");
        return NULL;
    }

    acc = value_mul(n->weights[0], x[0]);
    MC_GUARD(acc == NULL, cleanup, "Call to value_mul failed");

    for (uint32_t i = 1; i < n->nin; i++) {
        Value *weighted_input = value_mul(n->weights[i], x[i]);
        tmp = acc;
        MC_GUARD_FMT(weighted_input == NULL, cleanup_with_tmp, 
                 "Call to value_mul failed at iteration %u", i);

        acc = value_add(acc, weighted_input);
        if (acc == NULL) {
            value_release(weighted_input);
            acc = tmp;
            MC_LOG_ERR_FMT("Call to value_add failed at iteration %u", i);
            goto cleanup;
        }

        value_release(tmp);
        value_release(weighted_input);
    }

    pre_activation = value_add(acc, n->bias);
    MC_GUARD(pre_activation == NULL, cleanup, "Call to value_add failed");

    post_activation = value_relu(pre_activation);
    MC_GUARD(post_activation == NULL, cleanup, "Call to value_relu failed");

    value_release(acc);
    value_release(pre_activation);
    return post_activation;

cleanup_with_tmp:
    value_release(tmp);
    acc = NULL;

cleanup:
    value_release(pre_activation);
    value_release(acc);
    return NULL;
}

/* Prints the neuron's weights and bias in a readable format */
void neuron_print(Neuron *n, char* label, uint32_t ind) {
    if (n == NULL) {
        MC_LOG_ERR("Argument `n` is NULL");
        return;
    }
    for (uint32_t i = 0; i < ind; i++)
        printf("  ");
    printf("Neuron.%s(weights=[", label);
    value_print_compact(n->weights[0]);
    for (uint32_t i = 1; i < n->nin; i++) {
        printf(", ");
        value_print_compact(n->weights[i]);
    }
    printf("], bias=");
    value_print_compact(n->bias);
    printf(")\n");
}

/* Prints a compact summary of the neuron */
void neuron_print_compact(Neuron *n, char *label, uint32_t ind) {
    if (n == NULL) {
        MC_LOG_ERR("Argument `n` is NULL");
        return;
    }
    for (uint32_t i = 0; i < ind; i++)
        printf("  ");
    printf("Neuron.%s(nin=%d)\n", label, n->nin);
}

/* Frees a Neuron structure */
void neuron_free(Neuron *n) {
    if (n == NULL) {
        MC_LOG_ERR("Argument `n` is NULL");
        return;
    }
    for (uint32_t i = 0; i < n->nin; i++) {
        value_release(n->weights[i]);
    }
    free(n->weights);
    value_release(n->bias);
    free(n);
}
