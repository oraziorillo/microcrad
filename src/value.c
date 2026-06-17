#include "simpleset.h"
#include "error.h"
#include "vector.h"
#include "value.h"

#define VALID 0xDEADDEAD
#define INVALID 0x0

#define DEFAULT_OP_CODE 0
#define ADD_OP_CODE 1
#define MUL_OP_CODE 2
#define POW_OP_CODE 3
#define EXP_OP_CODE 4
#define LOG_OP_CODE 5
#define RELU_OP_CODE 6

/* Creates a new Value with the given data and optional previous nodes for autograd.
 * If n_prevs is 0 or prev is NULL, creates a Value with no previous nodes. */
Value *value_create(double data, uint32_t n_prevs, Value **prev) {
    Value *v = (Value *)malloc(sizeof(Value));
    if (v == NULL) {
        MC_LOG_ERR("Memory allocation failed");
        return NULL;
    }
    v->data = data;
    v->ref_count = 1;
    v->magic = VALID;
    v->n_prevs = (n_prevs > 0 && prev != NULL) ? n_prevs : 0;
    v->prev = (n_prevs > 0 && prev != NULL) ? prev : NULL;
	v->extra_data = 0.0;
    v->op_code = DEFAULT_OP_CODE;
    v->grad = 0.0;
    return v;
}

/* Creates a leaf Value with no previous nodes. */
Value *value_create_leaf(double data) {
    return value_create(data, 0, NULL);
}

/* Increments the reference count to prevent premature deallocation */
void value_retain(Value *v) {
    if (v == NULL) {
        MC_LOG_ERR("Argument `v` is NULL");
        return;
    }
    // Check that this Value hasn't been freed
    if (v->magic != VALID) {
        MC_LOG_ERR("Argument `v` is an invalid or stale Value pointer");
        return;
    }
    v->ref_count++;
}

/* Decrements the reference count and frees memory when count reaches zero.
 * Recursively releases previous nodes in the computation graph. */
void value_release(Value *v) {
    if (v == NULL) {
        return;
    }
    // Check that this Value hasn't been freed
    if (v->magic != VALID) {
        MC_LOG_ERR("Argument `v` is an invalid or stale Value pointer");
        return;
    }
    v->ref_count--;
    // If still referenced elsewhere, don't free yet
    if (v->ref_count > 0)
        return;
    v->magic = INVALID;
    // Recursively release all previous nodes in the graph
    for (uint32_t i = 0; i < v->n_prevs; i++) {
        value_release(v->prev[i]);
    }
    // Free the array of previous nodes and the Value itself
    free(v->prev);
    free(v);
}

/* Adds two Values and returns a new Value with both as previous nodes */
Value *value_add(Value *v1, Value *v2) {
    Value **prev = NULL;
    Value *result = NULL;

    if (v1 == NULL) {
        MC_LOG_ERR("Argument `v1` is NULL");
        return NULL;
    }
    if (v2 == NULL) {
        MC_LOG_ERR("Argument `v2` is NULL");
        return NULL;
    }

    prev = (Value **)malloc(2 * sizeof(Value *));
    MC_GUARD(prev == NULL, cleanup, "Memory allocation failed");

    prev[0] = v1;
    value_retain(v1);
    prev[1] = v2;
    value_retain(v2);

    result = value_create(v1->data + v2->data, 2, prev);
    MC_GUARD(result == NULL, cleanup, "Call to value_create failed");

    result->op_code = ADD_OP_CODE;
    return result;

cleanup:
    if (prev != NULL) {
        value_release(v1);
        value_release(v2);
        free(prev);
    }
    return NULL;
}

/* Multiplies two Values and returns a new Value with both as previous nodes */
Value *value_mul(Value *v1, Value *v2) {
    Value **prev = NULL;
    Value *result = NULL;

    if (v1 == NULL) {
        MC_LOG_ERR("Argument `v1` is NULL");
        return NULL;
    }
    if (v2 == NULL) {
        MC_LOG_ERR("Argument `v2` is NULL");
        return NULL;
    }

    prev = (Value **)malloc(2 * sizeof(Value *));
    MC_GUARD(prev == NULL, cleanup, "Memory allocation failed");

    prev[0] = v1;
    value_retain(v1);
    prev[1] = v2;
    value_retain(v2);

    result = value_create(v1->data * v2->data, 2, prev);
    MC_GUARD(result == NULL, cleanup, "Call to value_create failed");

    result->op_code = MUL_OP_CODE;
    return result;

cleanup:
    if (prev != NULL) {
        value_release(v1);
        value_release(v2);
        free(prev);
    }
    return NULL;
}

/* Elevates a value to the power of e */
Value *value_pow(Value *b, double e) {
    Value **prev = NULL;
    Value *result = NULL;

    /* Only supporting numbers as exponents for now */
    if (b == NULL) {
        MC_LOG_ERR("Argument `b` is NULL");
        return NULL;
    }
    if (b->data < 0 && e != floor(e)) {
        MC_LOG_ERR_FMT("Illegal operation: %f**%f", b->data, e);
        return NULL;
    }

    prev = (Value **)malloc(sizeof(Value *));
    MC_GUARD(prev == NULL, cleanup, "Memory allocation failed");

    prev[0] = b;
    value_retain(b);

    result = value_create(pow(b->data, e), 1, prev);
    MC_GUARD(result == NULL, cleanup, "Call to value_create failed");

    result->extra_data = e;
    result->op_code = POW_OP_CODE;
    return result;

cleanup:
    if (prev != NULL) {
        value_release(b);
        free(prev);
    }
    return NULL;
}

/* Computes the exponential of a Value */
Value *value_exp(Value *v) {
    Value **prev = NULL;
    Value *result = NULL;

    if (v == NULL) {
        MC_LOG_ERR("Argument `v` is NULL");
        return NULL;
    }

    prev = (Value **)malloc(sizeof(Value *));
    MC_GUARD(prev == NULL, cleanup, "Memory allocation failed");

    prev[0] = v;
    value_retain(v);

    result = value_create(exp(v->data), 1, prev);
    MC_GUARD(result == NULL, cleanup, "Call to value_create failed");

    result->op_code = EXP_OP_CODE;
    return result;

cleanup:
    if (prev != NULL) {
        value_release(v);
        free(prev);
    }
    return NULL;
}

/* Computes the natural logarithm of a Value */
Value *value_log(Value *v) {
    Value **prev = NULL;
    Value *result = NULL;

    if (v == NULL) {
        MC_LOG_ERR("Argument `v` is NULL");
        return NULL;
    }
    if (v->data <= 0) {
        MC_LOG_ERR_FMT("Illegal operation: log(%f)", v->data);
        return NULL;
    }

    prev = (Value **)malloc(sizeof(Value *));
    MC_GUARD(prev == NULL, cleanup, "Memory allocation failed");

    prev[0] = v;
    value_retain(v);

    result = value_create(log(v->data), 1, prev);
    MC_GUARD(result == NULL, cleanup, "Call to value_create failed");

    result->op_code = LOG_OP_CODE;
    return result;

cleanup:
    if (prev != NULL) {
        value_release(v);
        free(prev);
    }
    return NULL;
}

/* Applies the ReLU activation function to the input argument */
Value *value_relu(Value *v) {
    Value **prev = NULL;
    Value *result = NULL;

    if (v == NULL) {
        MC_LOG_ERR("Argument `v` is NULL");
        return NULL;
    }

    prev = (Value **)malloc(sizeof(Value *));
    MC_GUARD(prev == NULL, cleanup, "Memory allocation failed");

    prev[0] = v;
    value_retain(v);

    result = value_create(v->data > 0 ? v->data : 0.0, 1, prev);
    MC_GUARD(result == NULL, cleanup, "Call to value_create failed");

    result->op_code = RELU_OP_CODE;
    return result;

cleanup:
    if (prev != NULL) {
        value_release(v);
        free(prev);
    }
    return NULL;
}

/* Helper function (recursive) to compute the topological graph of `v` (see _build_topo).
 * Returns 0 on success, -1 on failure. */
static int _build_topo_rec(Value *v, SimpleSet *visited, Vector *topo) {
    int contained = set_contains(visited, v);
    if (contained == -1) {
        MC_LOG_ERR("Call to set_contains failed");
        return -1;
    } else if (contained == 0) {
        if (set_add(visited, v) == -1) {
            MC_LOG_ERR("Call to set_add failed");
            return -1;
        }
        for (uint32_t i = 0; i < v->n_prevs; i++) {
            if (_build_topo_rec(v->prev[i], visited, topo) == -1) {
                MC_LOG_ERR_FMT("Call to _build_topo_rec failed at iteration %u", i);
                return -1;
            }
        }
        if (vector_append(topo, v) == -1) {
            MC_LOG_ERR("Call to vector_append failed");
            return -1;
        }
    }
    return 0;
}

/* Builds the topological ordering of all values that `v` depends on.
 * Returns the vector containing the topologically ordered values. */
static Vector *_build_topo(Value *v) {
    SimpleSet *visited = set_create();
    Vector *topo = NULL;

    if (visited == NULL) {
        MC_LOG_ERR("Call to set_create failed");
        return NULL;
    }

    topo = vector_create();
    MC_GUARD(topo == NULL, cleanup, "Call to vector_create failed");

    MC_GUARD(_build_topo_rec(v, visited, topo) == -1, cleanup,
             "Call to _build_topo_rec failed");

    set_free(visited);
    return topo;

cleanup:
    set_free(visited);
    if (topo != NULL) {
        vector_free(topo);
    }
    return NULL;
}

/* Propagates gradients backward from `v`.
 * Returns 0 on success, -1 on failure. */
int value_backward(Value *v) {
	Vector *topo = _build_topo(v);
	if (topo == NULL) {
		return -1;
	}
	v->grad = 1;
	for (size_t i = topo->size-1; i != 0; i--) {
		Value *node = topo->data[i];
		switch (node->op_code) {
			case ADD_OP_CODE:
				for (uint32_t j = 0; j < node->n_prevs; j++) 
					node->prev[j]->grad += node->grad;
				break;
			case MUL_OP_CODE:
				for (uint32_t j = 0; j < node->n_prevs; j++) 
					node->prev[j]->grad += node->grad * node->prev[1-j]->data;
				break;
			case POW_OP_CODE:
				node->prev[0]->grad += node->grad * node->extra_data * pow(node->prev[0]->data, (node->extra_data-1));
				break;
            case EXP_OP_CODE:
                node->prev[0]->grad += node->grad * node->data;
                break;
            case LOG_OP_CODE:
                node->prev[0]->grad += node->grad / node->prev[0]->data;
                break;
			case RELU_OP_CODE:
				node->prev[0]->grad += node->data > 0.0 ? node->grad : 0.0;
				break;
			default:    
				break;
		}
	}
	vector_free(topo);
	return 0;
}

/* Prints the Value's data and its previous nodes' data */
void value_print(Value *v) {
    if (v == NULL) {
        MC_LOG_ERR("Argument `v` is NULL");
        return;
    }
    printf("Value(data=%f, op=%s, prev=[", v->data,  op_code_to_op_sign(v->op_code));
    if (v->n_prevs > 0)
        printf("%f", v->prev[0]->data);
    for (uint32_t i = 1; i < v->n_prevs; i++) {
        printf(", %f", v->prev[i]->data);
    }
    printf("])\n");
}

/* Prints just the Value's data */
void value_print_compact(Value *v) {
    if (v == NULL) {
        MC_LOG_ERR("Argument `v` is NULL");
        return;
    }
    printf("%f", v->data);
}

char *op_code_to_op_sign(int32_t op_code) {
    switch (op_code) {
        case ADD_OP_CODE:
            return "+";
        case MUL_OP_CODE:
            return "*";
        case POW_OP_CODE:
            return "**";
        case EXP_OP_CODE:
			return "exp";
        case LOG_OP_CODE:
	    	return "log";
        case RELU_OP_CODE:
			return "relu";
        default:
            return "none";
    }
}
