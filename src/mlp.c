#include "mlp.h"
#include "error.h"

/* MLP methods implementation */

/* Returns an array of all trainable parameters of the MLP */
Vector *mlp_parameters(MLP *mlp) {
    if (mlp == NULL) {
        MC_LOG_ERR("Argument `mlp` is NULL");
        return NULL;
    }
    Vector *parameters = vector_create();
    for (uint32_t i = 0; i < mlp->n_layers; i++) {
        parameters = vector_concat(parameters, layer_parameters(mlp->layers[i]));
    }
    return parameters;
}

/* Creates a new MLP with random weights and bias */
MLP *mlp_create(uint32_t nin, uint32_t *nouts, uint32_t n_layers) {
    Layer **layers = NULL;
    MLP *mlp = NULL;
    uint32_t n_init_layers = 0;

    MC_GUARD(nin == 0, cleanup, "Argument `nin` must be positive");
    MC_GUARD(nouts == NULL, cleanup, "Argument `nouts` is NULL");
    MC_GUARD(n_layers == 0, cleanup, "Argument `n_layers` must be positive");

    layers = (Layer **)malloc(n_layers * sizeof(Layer *));
    MC_GUARD(layers == NULL, cleanup, "Memory allocation failed");

    for (uint32_t i = 0; i < n_layers; i++) {
        uint32_t lnin = i == 0 ? nin : nouts[i - 1];
        uint32_t lnout = nouts[i];
        layers[i] = layer_create(lnin, lnout);
        MC_GUARD_FMT(layers[i] == NULL, cleanup, "Call to layer_create failed at iteration %u", i);
        n_init_layers++;
    }

    mlp = (MLP *)malloc(sizeof(MLP));
    MC_GUARD(mlp == NULL, cleanup, "Memory allocation failed");

    mlp->layers = layers;
    mlp->n_layers = n_layers;
    return mlp;

cleanup:
    for (uint32_t i = 0; i < n_init_layers; i++) {
        layer_free(layers[i]);
    }
    free(layers);
    free(mlp);
    return NULL;
}

/* Forwards input x through the MLP mlp */
Value **mlp_forward(MLP *mlp, Value **x) {
    if (mlp == NULL) {
        MC_LOG_ERR("Argument `mlp` is NULL");
        return NULL;
    }
    if (x == NULL) {
        MC_LOG_ERR("Argument `x` is NULL");
        return NULL;
    }
    Value **out = x;
    for (uint32_t i = 0; i < mlp->n_layers; i++) {
		Value **tmp = out;
        out = layer_forward(mlp->layers[i], out);
		if (out == NULL) {
			if (i > 0) {
				for (uint32_t j = 0; j < mlp->layers[i - 1]->nout; j++)
					value_release(tmp[j]);
				free(tmp);
			}
			return NULL;
		}
		// release the intermediate values in each layer to avoid leaking memory
		if (i > 0) {
			for (uint32_t j = 0; j < mlp->layers[i - 1]->nout; j++)
				value_release(tmp[j]);
			free(tmp);
		}
    }
    return out;
}

/* Prints the MLP in a readable format */
void mlp_print(MLP *mlp) {
    if (mlp == NULL) {
        MC_LOG_ERR("Argument `mlp` is NULL");
        return;
    }
    printf("MLP([\n");
    char layer_label[8];
    for (uint32_t i = 0; i < mlp->n_layers; i++) {
        if (i == mlp->n_layers - 1)
            snprintf(layer_label, sizeof(layer_label), "out");
        else
            snprintf(layer_label, sizeof(layer_label), "h%d", i + 1);
        layer_print_compact(mlp->layers[i], layer_label, 1);
    }
    printf(")]\n");
}

/* Frees a MLP structure */
void mlp_free(MLP *mlp) {
    if (mlp == NULL) {
        MC_LOG_ERR("Argument `mlp` is NULL");
        return;
    }
    for (uint32_t i = 0; i < mlp->n_layers; i++) {
        layer_free(mlp->layers[i]);
    }
    free(mlp->layers);
    free(mlp);
}
