#ifndef VECTOR_H
#define VECTOR_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <stdint.h>

#include "value.h"

#define BLOCK_SIZE 64

/* Represents a dynamic array (vector) that stores pointers to Value objects.
 * The vector automatically grows in capacity as needed, allocating memory in
 * blocks of size BLOCK_SIZE. */
typedef struct {
    size_t size;        // Current number of elements in the vector
    size_t capacity;    // Maximum number of elements that can be stored before reallocation
    Value **data;       // Array of pointers to Value objects
} Vector;

Vector *vector_create(void);
/* Preconditions: `v` must be non-NULL and `i < v->size`. */
Value *vector_get(Vector *v, size_t i);
int vector_append(Vector *v, Value *item);
Vector *vector_concat(Vector *v1, Vector *v2);
void vector_free(Vector *v);

#endif // VECTOR_H
