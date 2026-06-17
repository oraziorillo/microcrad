#include "layer.h"
#include "error.h"

/* Layer methods implementation */

/* Returns an array of all trainable parmeters of a layer */
Vector *layer_parameters(Layer *l) {
    if (l == NULL) {
        MC_LOG_ERR("Argument `l` is NULL");
        return NULL;
    }
    Vector *parameters = vector_create();
    for (uint32_t i = 0; i < l->nout; i++) {
        parameters = vector_concat(parameters, neuron_parameters(l->neurons[i]));
    }
    return parameters;
}

/* Creates a new layer with random weights and bias */
Layer *layer_create(uint32_t nin, uint32_t nout) {
    Layer *l = NULL;
    uint32_t n_init_neurons = 0;

    MC_GUARD(nin == 0, cleanup, "Argument `nin` must be positive");
    MC_GUARD(nout == 0, cleanup, "Argument `nout` must be positive");

    l = (Layer *)malloc(sizeof(Layer));
    MC_GUARD(l == NULL, cleanup, "Memory allocation failed");
    l->neurons = NULL;

    l->neurons = (Neuron **)malloc(nout * sizeof(Neuron *));
    MC_GUARD(l->neurons == NULL, cleanup, "Memory allocation failed");

    for (uint32_t i = 0; i < nout; i++) {
        l->neurons[i] = neuron_create(nin);
        MC_GUARD_FMT(l->neurons[i] == NULL, cleanup, "Call to neuron_create failed at iteration %u", i);
        n_init_neurons++;
    }
    l->nout = nout;
    return l;

cleanup:
    if (l != NULL && l->neurons != NULL) {
    for (uint32_t i = 0; i < n_init_neurons; i++)
        neuron_free(l->neurons[i]);
    }
    if (l != NULL) {
        free(l->neurons);
    }
    free(l);
    return NULL;
}

/* Executes the forward pass of the input x through the layer l */
Value **layer_forward(Layer *l, Value **x) {
    Value **out = NULL;
    uint32_t n_init_out = 0;

    if (l == NULL) {
        MC_LOG_ERR("Argument `l` is NULL");
        return NULL;
    }
    if (x == NULL) {
        MC_LOG_ERR("Argument `x` is NULL");
        return NULL;
    }

    out = (Value **)malloc(l->nout * sizeof(Value *));
    MC_GUARD(out == NULL, cleanup, "Memory allocation failed");

    for (uint32_t i = 0; i < l->nout; i++) {
        out[i] = neuron_forward(l->neurons[i], x);
        MC_GUARD_FMT(out[i] == NULL, cleanup, "Call to neuron_forward failed at iteration %u", i);
        n_init_out++;
    }
    return out;

cleanup:
    if (out != NULL) {
        for (uint32_t j = 0; j < n_init_out; j++) {
            value_release(out[j]);
        }
        free(out);
    }
    return NULL;
}

/* Prints the layer's neurons in a readable format */
void layer_print(Layer *l, char *label, uint32_t ind) {
    if (l == NULL) {
        MC_LOG_ERR("Argument `l` is NULL");
        return;
    }
    for (uint32_t i = 0; i < ind; i++)
        printf("  ");
    printf("Layer.%s(\n", label);
    char neuron_label[8];
    for (uint32_t i = 0; i < l->nout; i++) {
        snprintf(neuron_label, sizeof(neuron_label), "%d", i);
        neuron_print_compact(l->neurons[i], neuron_label, ind + 1);
    }
    printf(")\n");
}

/* Prints a compact summary of the layer */
void layer_print_compact(Layer *l, char *label, uint32_t ind) {
    if (l == NULL) {
        MC_LOG_ERR("Argument `l` is NULL");
        return;
    }
    for (uint32_t i = 0; i < ind; i++)
        printf("  ");
    printf("Layer.%s(nout=%d)\n", label, l->nout);
}

/* Frees a Layer structure */
void layer_free(Layer *l) {
    if (l == NULL) {
        MC_LOG_ERR("Argument `l` is NULL");
        return;
    }
    for (uint32_t i = 0; i < l->nout; i++) {
        neuron_free(l->neurons[i]);
    }
    free(l->neurons);
    free(l);
}
