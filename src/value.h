#ifndef VALUE_H
#define VALUE_H

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

/* Represents a node in the computation graph for automatic differentiation.
 * Each Value stores a scalar and tracks its dependencies (previous nodes)
 * to enable backpropagation through the computational graph.
 * Uses reference counting for automatic memory management. */
typedef struct Value {
    uint32_t ref_count;           // Number of references to this Value (for memory management)
    uint32_t n_prevs;             // Number of previous nodes in the computation graph
    double data;                  // The scalar value stored in this node
    double extra_data;            // Extra data for certain operations 
                                  // (e.g., exponent in power operation)
    struct Value **prev;          // Array of pointers to previous nodes in the computation
    int32_t op_code;               // Symbol of the operation the value resulted from
    uint32_t magic;               // Debug canary used to catch some invalid or stale Value pointers
    double grad;                  // Gradient of the function represented by the current value
} Value;

Value *value_create(double v, uint32_t n_prevs, Value **prev);
Value *value_create_leaf(double data);
void value_retain(Value *v);
void value_release(Value *v);
Value *value_add(Value *v1, Value *v2);
Value *value_mul(Value *v1, Value *v2);
/* Preconditions: `b` must be non-NULL. Negative bases are only supported with
 * integer exponents. */
Value *value_pow(Value *b, double e);
Value *value_exp(Value *v);
/* Preconditions: `v` must be non-NULL and `v->data` must be strictly positive. */
Value *value_log(Value *v);
Value *value_relu(Value *v);
/* Preconditions: `v` must be non-NULL. Callers are responsible for zeroing any
 * gradients they do not want to accumulate before invoking backward. */
int value_backward(Value *v);
void value_print(Value *v);
void value_print_compact(Value *v);
char *op_code_to_op_sign(int32_t op_code);

#endif // VALUE
