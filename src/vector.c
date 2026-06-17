#include "vector.h"
#include "error.h"

/* Creates a new empty Vector with initial capacity of BLOCK_SIZE.
 * Returns a pointer to the newly allocated Vector, or NULL on allocation failure. */
Vector *vector_create(void) {
    Vector *v = (Vector *)malloc(sizeof(Vector));
    if (v == NULL) {
        MC_LOG_ERR("Memory allocation failed");
        return NULL;
    }
    v->data = (Value **)malloc(BLOCK_SIZE * sizeof(Value *));
    if (v->data == NULL) {
        MC_LOG_ERR("Memory allocation failed");
        free(v);
        return NULL;
    }
    v->capacity = BLOCK_SIZE;
    v->size = 0;
    return v;
}

Value *vector_get(Vector *v, size_t i) {
    if (v == NULL) {
        MC_LOG_ERR("Argument `v` is NULL");
        return NULL;
    }
    if (i >= v->size) {
        MC_LOG_ERR_FMT("Attempted access to elem %zu, which is >= v->size (%zu)", i, v->size);
        return NULL;
    }
    return v->data[i];
}

/* Appends a Value pointer to the end of the vector.
 * Automatically increases capacity by BLOCK_SIZE if the vector is full.
 * Increments the reference count of the appended Value to prevent premature deallocation. */
int vector_append(Vector *v, Value *item) {
    if (v == NULL) {
        MC_LOG_ERR("Argument `v` is NULL");
        return -1;
    }
    if (item == NULL) {
        MC_LOG_ERR("Argument `item` is NULL");
        return -1;
    }
    if (v->size == v->capacity) {
        size_t new_capacity = v->capacity + BLOCK_SIZE;
        Value **new_data = realloc(v->data, new_capacity * sizeof(Value *));
        if (new_data == NULL) {
			MC_LOG_ERR("Memory allocation failed");
            return -1;
        }
        v->data = new_data;
        v->capacity = new_capacity;
    }
    value_retain(item);
    v->data[v->size] = item;
    v->size++;
	return 0;
}

/* Concatenates v2 onto the end of v1 and returns v1.
 * If v1 is empty, frees v1 and returns v2.
 * Frees v2 after concatenation. */
Vector *vector_concat(Vector *v1, Vector *v2) {
    if (v1 == NULL) {
        MC_LOG_ERR("Argument `v1` is NULL");
        return NULL;
    }
    if (v2 == NULL) {
        MC_LOG_ERR("Argument `v2` is NULL");
        return NULL;
    }
    if (v1->size == 0) {
        vector_free(v1);
        return v2;
    }
    if (v2->size == 0) {
		vector_free(v2);
		return v1;
    }
    Vector *c = vector_create();
    if (c == NULL) {
        MC_LOG_ERR("Call to vector_create failed");
        return NULL;
    }
	for (size_t i = 0; i < v1->size; i++) {
		if (vector_append(c, v1->data[i]) == -1) {
			vector_free(c);
			return NULL;
		}
	}
	for (size_t i = 0; i < v2->size; i++) {
		if (vector_append(c, v2->data[i]) == -1) {
			vector_free(c);
			return NULL;
		}
	}
	vector_free(v1);
	vector_free(v2);
	return c;
}

/* Frees the vector and all its stored Value objects.
 * Decrements the reference count of each Value in the vector. */
void vector_free(Vector *v) {
    if (v == NULL) {
        MC_LOG_ERR("Argument `v` is NULL");
        return;
    }
    for (size_t i = 0; i < v->size; i++) {
        value_release(v->data[i]);
    }
    free(v->data);
    free(v);
}
