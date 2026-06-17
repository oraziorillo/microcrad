#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../src/value.h"
#include "utils.h"

/*
    Tests for Value module functionality (26 numbered test cases; 81 assertions):

    Tests 1–6:   Forward pass — create, add, mul, pow, relu
    Tests 7–26:  Backward pass — gradients, chains, fan-out, multi-path, MSE-like loss
*/

#define EPSILON 1e-6

static int tests_passed = 0;
static int total_tests = 0;

#define RUN_BACKWARD_OR_ABORT(v)                       \
    do {                                               \
        if (value_backward((v)) == -1) {               \
            fail("value_backward failed");             \
            return;                                    \
        }                                              \
    } while (0)

/* Floating-point equality for gradient checks (avoids strict bitwise compare). */
static int approx_eq(double a, double b) {
    return fabs(a - b) < EPSILON;
}

/* One forward-pass assertion: increments global assertion counters. */
static void check(const char *name, int condition) {
    total_tests++;
    if (condition) {
        pass_inline();
        tests_passed++;
    } else {
        fail(name);
    }
}

/* One gradient assertion against an expected partial derivative. */
static void check_grad(const char *label, Value *v, double expected) {
    total_tests++;
    if (approx_eq(v->grad, expected)) {
        printf("  %s grad = %f \033[32mPASS\033[0m\n", label, v->grad);
        tests_passed++;
    } else {
        printf("  %s grad = %f, expected %f \033[31mFAIL\033[0m\n", label, v->grad, expected);
    }
}

/* Forward pass: create a leaf scalar and check its stored data. */
static void scenario_value_forward_scalar_10(void) {
    Value *a = value_create_leaf(10);
    value_print(a);
    check("a->data != 10", a->data == 10);
    value_release(a);
}

/* Forward pass: second independent leaf for use in binary op tests. */
static void scenario_value_forward_scalar_12(void) {
    Value *b = value_create_leaf(12);
    value_print(b);
    check("b->data != 12", b->data == 12);
    value_release(b);
}

/* Forward pass: addition node should evaluate to the sum of its operands. */
static void scenario_value_forward_add(void) {
    Value *a = value_create_leaf(10);
    Value *b = value_create_leaf(12);
    Value *sum = value_add(a, b);
    value_print(sum);
    check("sum->data != 22", sum->data == 22);
    value_release(sum);
    value_release(a);
    value_release(b);
}

/* Forward pass: multiplication node should evaluate to the product. */
static void scenario_value_forward_mul(void) {
    Value *a = value_create_leaf(10);
    Value *b = value_create_leaf(12);
    Value *prod = value_mul(a, b);
    value_print(prod);
    check("prod->data != 120", prod->data == 120);
    value_release(prod);
    value_release(a);
    value_release(b);
}

/* Forward pass: integer power uses the pow op and matches expected magnitude. */
static void scenario_value_forward_pow(void) {
    Value *a = value_create_leaf(10);
    Value *p = value_pow(a, 3);
    value_print(p);
    check("p->data != 1000", p->data == 1000);
    value_release(p);
    value_release(a);
}

/* Forward pass: ReLU is identity when the input is already positive. */
static void scenario_value_forward_relu(void) {
    Value *a = value_create_leaf(10);
    Value *relu = value_relu(a);
    value_print(relu);
    check("relu->data != 10", relu->data == 10);
    value_release(relu);
    value_release(a);
}

/* Backward: z = x + y gives unit gradients to both leaves. */
static void scenario_backward_add(void) {
    Value *x = value_create_leaf(3.0);
    Value *y = value_create_leaf(7.0);
    Value *z = value_add(x, y);
    printf("values created\n");
    RUN_BACKWARD_OR_ABORT(z);
    printf("backward passed\n");
    check_grad("z", z, 1.0);
    check_grad("x", x, 1.0);
    check_grad("y", y, 1.0);
    value_release(z);
    value_release(x);
    value_release(y);
}

/* Backward: product rule for z = x * y at fixed numeric values. */
static void scenario_backward_mul(void) {
    Value *x = value_create_leaf(3.0);
    Value *y = value_create_leaf(5.0);
    Value *z = value_mul(x, y);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("x", x, 5.0);
    check_grad("y", y, 3.0);
    value_release(z);
    value_release(x);
    value_release(y);
}

/* Backward: power rule for z = x^3 at x = 2. */
static void scenario_backward_pow(void) {
    Value *x = value_create_leaf(2.0);
    Value *z = value_pow(x, 3.0);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("x", x, 12.0);
    value_release(z);
    value_release(x);
}

/* Backward: ReLU derivative is one on the active (positive) branch. */
static void scenario_backward_relu_positive(void) {
    Value *x = value_create_leaf(5.0);
    Value *z = value_relu(x);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("x", x, 1.0);
    value_release(z);
    value_release(x);
}

/* Backward: ReLU derivative is zero when the input is negative. */
static void scenario_backward_relu_negative(void) {
    Value *x = value_create_leaf(-3.0);
    Value *z = value_relu(x);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("x", x, 0.0);
    value_release(z);
    value_release(x);
}

/* Backward: chain rule through z = (x + y) * y (add then multiply). */
static void scenario_backward_chain_mul_after_add(void) {
    Value *x = value_create_leaf(2.0);
    Value *y = value_create_leaf(4.0);
    Value *s = value_add(x, y);
    Value *z = value_mul(s, y);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("x", x, 4.0);
    check_grad("y", y, 10.0);
    value_release(z);
    value_release(s);
    value_release(x);
    value_release(y);
}

/* Backward: same leaf used twice in z = x + x accumulates gradient 2. */
static void scenario_backward_fan_out_add(void) {
    Value *x = value_create_leaf(3.0);
    Value *z = value_add(x, x);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("x", x, 2.0);
    value_release(z);
    value_release(x);
}

/* Backward: z = x * x with shared x (derivative 2x). */
static void scenario_backward_mul_self(void) {
    Value *x = value_create_leaf(5.0);
    Value *z = value_mul(x, x);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("x", x, 10.0);
    value_release(z);
    value_release(x);
}

/* Backward: ReLU output is zero so no gradient flows to earlier adds/muls. */
static void scenario_backward_relu_kills_gradient(void) {
    Value *a2 = value_create_leaf(2.0);
    Value *b2 = value_create_leaf(3.0);
    Value *c = value_create_leaf(-10.0);
    Value *m = value_mul(a2, b2);
    Value *s2 = value_add(m, c);
    Value *z = value_relu(s2);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("s2", s2, 0.0);
    check_grad("m", m, 0.0);
    check_grad("a2", a2, 0.0);
    check_grad("b2", b2, 0.0);
    check_grad("c", c, 0.0);
    value_release(z);
    value_release(s2);
    value_release(m);
    value_release(a2);
    value_release(b2);
    value_release(c);
}

/* Backward: ReLU is active; gradients propagate through sum and products. */
static void scenario_backward_relu_passes_gradient(void) {
    Value *a2 = value_create_leaf(2.0);
    Value *b2 = value_create_leaf(3.0);
    Value *c = value_create_leaf(1.0);
    Value *m = value_mul(a2, b2);
    Value *s2 = value_add(m, c);
    Value *z = value_relu(s2);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("s2", s2, 1.0);
    check_grad("m", m, 1.0);
    check_grad("a2", a2, 3.0);
    check_grad("b2", b2, 2.0);
    check_grad("c", c, 1.0);
    value_release(z);
    value_release(s2);
    value_release(m);
    value_release(a2);
    value_release(b2);
    value_release(c);
}

/* Backward: z = (x + y)^2; chain rule through the power and the sum. */
static void scenario_backward_pow_of_sum(void) {
    Value *x = value_create_leaf(2.0);
    Value *y = value_create_leaf(3.0);
    Value *s = value_add(x, y);
    Value *z = value_pow(s, 2.0);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("s", s, 10.0);
    check_grad("x", x, 10.0);
    check_grad("y", y, 10.0);
    value_release(z);
    value_release(s);
    value_release(x);
    value_release(y);
}

/* Backward: diamond graph z = (x+y)*(x+y) with a shared sum node. */
static void scenario_backward_square_of_sum(void) {
    Value *x = value_create_leaf(2.0);
    Value *y = value_create_leaf(3.0);
    Value *s = value_add(x, y);
    Value *z = value_mul(s, s);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("s", s, 10.0);
    check_grad("x", x, 10.0);
    check_grad("y", y, 10.0);
    value_release(z);
    value_release(s);
    value_release(x);
    value_release(y);
}

/* Backward: x feeds two products; gradients combine on the shared leaf. */
static void scenario_backward_two_products_sum(void) {
    Value *x = value_create_leaf(2.0);
    Value *y = value_create_leaf(3.0);
    Value *w = value_create_leaf(7.0);
    Value *m1 = value_mul(x, y);
    Value *m2 = value_mul(x, w);
    Value *z = value_add(m1, m2);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("m1", m1, 1.0);
    check_grad("m2", m2, 1.0);
    check_grad("x", x, 10.0);
    check_grad("y", y, 2.0);
    check_grad("w", w, 2.0);
    value_release(z);
    value_release(m1);
    value_release(m2);
    value_release(x);
    value_release(y);
    value_release(w);
}

/* Backward: small two-term dot product plus ReLU, like one linear neuron. */
static void scenario_backward_neuron_relu(void) {
    Value *x1 = value_create_leaf(1.0);
    Value *w1 = value_create_leaf(2.0);
    Value *x2 = value_create_leaf(3.0);
    Value *w2 = value_create_leaf(4.0);
    Value *m1 = value_mul(x1, w1);
    Value *m2 = value_mul(x2, w2);
    Value *s = value_add(m1, m2);
    Value *z = value_relu(s);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("s", s, 1.0);
    check_grad("m1", m1, 1.0);
    check_grad("m2", m2, 1.0);
    check_grad("x1", x1, 2.0);
    check_grad("w1", w1, 1.0);
    check_grad("x2", x2, 4.0);
    check_grad("w2", w2, 3.0);
    value_release(z);
    value_release(s);
    value_release(m1);
    value_release(m2);
    value_release(x1);
    value_release(w1);
    value_release(x2);
    value_release(w2);
}

/* Backward: calling backward on a leaf only sets dz/dz = 1. */
static void scenario_backward_leaf_only(void) {
    Value *z = value_create_leaf(42.0);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    value_release(z);
}

/* Backward: fractional power (square root) derivative at x = 4. */
static void scenario_backward_sqrt(void) {
    Value *x = value_create_leaf(4.0);
    Value *z = value_pow(x, 0.5);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("x", x, 0.25);
    value_release(z);
    value_release(x);
}

/* Backward: negative integer power (1/x) derivative at x = 2. */
static void scenario_backward_reciprocal(void) {
    Value *x = value_create_leaf(2.0);
    Value *z = value_pow(x, -1.0);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("x", x, -0.25);
    value_release(z);
    value_release(x);
}

/* Backward: three-way sum z = (a + b) + c splits gradient evenly. */
static void scenario_backward_triple_add(void) {
    Value *a2 = value_create_leaf(1.0);
    Value *b2 = value_create_leaf(2.0);
    Value *c = value_create_leaf(3.0);
    Value *s1 = value_add(a2, b2);
    Value *z = value_add(s1, c);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("s1", s1, 1.0);
    check_grad("a2", a2, 1.0);
    check_grad("b2", b2, 1.0);
    check_grad("c", c, 1.0);
    value_release(z);
    value_release(s1);
    value_release(a2);
    value_release(b2);
    value_release(c);
}

/* Backward: three-way product z = (a*b)*c with product-rule chain. */
static void scenario_backward_triple_mul(void) {
    Value *a2 = value_create_leaf(3.0);
    Value *b2 = value_create_leaf(2.0);
    Value *c = value_create_leaf(3.0);
    Value *m1 = value_mul(a2, b2);
    Value *z = value_mul(m1, c);
    RUN_BACKWARD_OR_ABORT(z);
    check_grad("z", z, 1.0);
    check_grad("m1", m1, 3.0);
    check_grad("a2", a2, 6.0);
    check_grad("b2", b2, 9.0);
    check_grad("c", c, 6.0);
    value_release(z);
    value_release(m1);
    value_release(a2);
    value_release(b2);
    value_release(c);
}

/* Backward: squared error built from prediction x*w and target y (MSE-style). */
static void scenario_backward_squared_error(void) {
    Value *x = value_create_leaf(2.0);
    Value *w = value_create_leaf(3.0);
    Value *y = value_create_leaf(5.0);
    Value *neg1 = value_create_leaf(-1.0);
    Value *ypred = value_mul(x, w);
    Value *nypred = value_mul(ypred, neg1);
    Value *diff = value_add(y, nypred);
    Value *L = value_pow(diff, 2.0);
    RUN_BACKWARD_OR_ABORT(L);
    check_grad("L", L, 1.0);
    check_grad("diff", diff, -2.0);
    check_grad("y", y, -2.0);
    check_grad("nypred", nypred, -2.0);
    check_grad("ypred", ypred, 2.0);
    check_grad("x", x, 6.0);
    check_grad("w", w, 4.0);
    value_release(L);
    value_release(diff);
    value_release(nypred);
    value_release(ypred);
    value_release(neg1);
    value_release(y);
    value_release(x);
    value_release(w);
}

int main(void) {
    printf("\n------------------------\n");
    printf("Testing value.c\n");
    printf("------------------------\n\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 1: Creating value a = 10\n");
    scenario_value_forward_scalar_10();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 2: Creating value b = 12\n");
    scenario_value_forward_scalar_12();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 3: Addition (sum = a + b)\n");
    scenario_value_forward_add();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 4: Multiplication (prod = a * b)\n");
    scenario_value_forward_mul();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 5: Power (p = a ^ 3)\n");
    scenario_value_forward_pow();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 6: ReLU positive (relu = relu(a))\n");
    scenario_value_forward_relu();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 7: backward(add) — z = x + y\n");
    scenario_backward_add();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 8: backward(mul) — z = x * y\n");
    scenario_backward_mul();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 9: backward(pow) — z = x^3\n");
    scenario_backward_pow();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 10: backward(relu positive) — z = relu(x), x=5\n");
    scenario_backward_relu_positive();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 11: backward(relu negative) — z = relu(x), x=-3\n");
    scenario_backward_relu_negative();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 12: backward(chain) — z = (x + y) * y\n");
    scenario_backward_chain_mul_after_add();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 13: backward(fan-out) — z = x + x\n");
    scenario_backward_fan_out_add();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 14: backward(x*x) — z = x * x, x=5\n");
    scenario_backward_mul_self();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 15: backward(relu kills grad) — z = relu(a*b + c)\n");
    scenario_backward_relu_kills_gradient();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 16: backward(relu passes grad) — z = relu(a*b + c)\n");
    scenario_backward_relu_passes_gradient();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 17: backward(pow chain) — z = (x + y)^2\n");
    scenario_backward_pow_of_sum();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 18: backward(diamond) — z = (x+y) * (x+y)\n");
    scenario_backward_square_of_sum();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 19: backward(multi-path) — z = x*y + x*w\n");
    scenario_backward_two_products_sum();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 20: backward(neuron) — z = relu(x1*w1 + x2*w2)\n");
    scenario_backward_neuron_relu();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 21: backward(leaf) — z is a leaf\n");
    scenario_backward_leaf_only();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 22: backward(sqrt) — z = x^0.5, x=4\n");
    scenario_backward_sqrt();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 23: backward(inverse) — z = x^(-1), x=2\n");
    scenario_backward_reciprocal();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 24: backward(chain add) — z = a + b + c\n");
    scenario_backward_triple_add();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 25: backward(chain mul) — z = a * b * c\n");
    scenario_backward_triple_mul();
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 26: backward(MSE-like) — L = (y - x*w)^2\n");
    scenario_backward_squared_error();

    printf(">>> Tests passed: %d/%d\n", tests_passed, total_tests);
    return (tests_passed == total_tests) ? 0 : 1;
}
