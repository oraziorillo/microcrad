#ifndef NEURON_H
#define NEURON_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "vector.h"
#include "value.h"

/* Represents a single neuron with trainable weights and bias */
typedef struct {
    Value **weights;
    Value *bias;
    uint32_t nin;  //number of inputs, which is equivalent to number of weights
} Neuron;

Vector *neuron_parameters(Neuron *n);
Neuron *neuron_create(uint32_t nin);
/* Preconditions: `n` and `x` must be non-NULL, and `x` must point to at least
 * `n->nin` Value pointers owned by the caller. */
Value *neuron_forward(Neuron *n, Value **x);
void neuron_print(Neuron *n, char* label, uint32_t ind);
void neuron_print_compact(Neuron *n, char *label, uint32_t ind);
void neuron_free(Neuron *n);

#endif // NEURON_H
