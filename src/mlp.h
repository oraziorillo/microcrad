#ifndef MLP_H
#define MLP_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "layer.h"
#include "vector.h"

/* Represents a Multi-Layer Perceptron */
typedef struct {
	Layer **layers;
    uint32_t n_layers;
} MLP;

Vector *mlp_parameters(MLP *mlp);
MLP *mlp_create(uint32_t nin, uint32_t *nouts, uint32_t n_layers);
/* Preconditions: `mlp` and `x` must be non-NULL, and `x` must contain the
 * input width expected by the first layer. */
Value **mlp_forward(MLP *mlp, Value **x);
void mlp_print(MLP *mlp);
void mlp_free(MLP *mlp);

#endif
