#ifndef LAYER_H
#define LAYER_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "neuron.h"
#include "vector.h"

/* Layer implementation */

/* Represents a single layer of a neural network consisting of a set of neurons */
typedef struct {
	Neuron **neurons;
	uint32_t nout;  //number of neurons
} Layer;

Vector *layer_parameters(Layer *l);
Layer *layer_create(uint32_t nin, uint32_t nout);
/* Preconditions: `l` and `x` must be non-NULL, and `x` must contain the input
 * width expected by every neuron in the layer. */
Value **layer_forward(Layer *l, Value **x);
void layer_print(Layer *l, char *label, uint32_t ind);
void layer_print_compact(Layer *l, char *label, uint32_t ind);
void layer_free(Layer *l);

#endif // LAYER_H
