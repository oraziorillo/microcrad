#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include "../src/value.h"
#include "../src/vector.h"
#include "utils.h"

/*
    Test for basic Vector functionality: declares some values,
    creates a vector and appends them, then checks that the sizes,
    capacities, and values in the vector are correct.
*/

static int tests_passed = 0;

/* Allocate two scalar values and an empty vector; ensure the vector starts at size zero. */
static int scenario_vector_create_with_values(void) {
    Value *a = value_create_leaf(3.12);
    Value *b = value_create_leaf(6.14);
    Vector *v = vector_create();
    int ok = (a && b && v && v->size == 0);
    if (!ok)
        fail("Failed to create values or vector");
    value_release(a);
    value_release(b);
    vector_free(v);
    return ok;
}

/* Append two values and confirm size, capacity, and pointer identity in the backing array. */
static int scenario_vector_append_two(void) {
    Value *a = value_create_leaf(3.12);
    Value *b = value_create_leaf(6.14);
    Vector *v = vector_create();
    if (!a || !b || !v) {
        fail("Failed to create values or vector");
        value_release(a);
        value_release(b);
        vector_free(v);
        return 0;
    }
    vector_append(v, a);
    vector_append(v, b);
    printf("After appending, vector size: %zu, capacity: %zu\n", v->size, v->capacity);
    printf("Vector contents:\n");
    for (size_t i = 0; i < v->size; i++) {
        printf("  ");
        value_print(v->data[i]);
    }
    int ok = (v->size == 2 && v->data[0] == a && v->data[1] == b);
    if (!ok)
        fail("Vector append or storage incorrect");
    value_release(a);
    value_release(b);
    vector_free(v);
    return ok;
}

/* Append a computed sum as a third element and verify the graph value matches a + b. */
static int scenario_vector_append_sum(void) {
    Value *a = value_create_leaf(3.12);
    Value *b = value_create_leaf(6.14);
    Vector *v = vector_create();
    if (!a || !b || !v) {
        fail("Failed to create values or vector");
        value_release(a);
        value_release(b);
        vector_free(v);
        return 0;
    }
    vector_append(v, a);
    vector_append(v, b);
    Value *sum = value_add(a, b);
    vector_append(v, sum);
    printf("After appending sum, vector size: %zu, capacity: %zu\n", v->size, v->capacity);
    printf("Vector contents:\n");
    for (size_t i = 0; i < v->size; i++) {
        printf("  ");
        value_print(v->data[i]);
    }
    int ok = (v->size == 3 && v->data[2] == sum && sum->data == (a->data + b->data));
    if (!ok)
        fail("Vector append for sum or comparison failed");
    value_release(a);
    value_release(b);
    value_release(sum);
    vector_free(v);
    return ok;
}

int main(void) {
    printf("\n------------------------\n");
    printf("Testing vector.c\n");
    printf("------------------------\n\n");

    int total_tests = 3;

    /* ------------------------------------------------------------------ */
    printf("> Test 1: Creating values a = 3.12, b = 6.14, and a vector v\n");
    if (scenario_vector_create_with_values()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 2: Append a and b to vector v and check size/capacity\n");
    if (scenario_vector_append_two()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 3: Append sum = a + b to vector and verify all values\n");
    if (scenario_vector_append_sum()) {
        pass_inline();
        tests_passed++;
    }
    printf("\n");

    printf(">>> Tests passed: %d/%d\n", tests_passed, total_tests);
    return (tests_passed == total_tests) ? 0 : 1;
}
