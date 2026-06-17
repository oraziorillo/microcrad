#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "../../src/mlp.h"
#include "../../src/value.h"
#include "../../src/vector.h"

/*
 * Minimal end-to-end MLP training example.
 *
 * This module trains the project's ReLU-only MLP on a tiny synthetic regression
 * task with two scalar inputs and one scalar output. The target function is
 * y = max(0, x1 + x2), which keeps the output non-negative and therefore fits
 * the current network implementation where every neuron, including the output
 * layer, applies a ReLU.
 *
 * The example is intentionally self-contained:
 * - the dataset is hard-coded in small arrays;
 * - the loss is mean squared error built from the autograd Value primitives;
 * - the optimization loop is full-batch gradient descent;
 * - evaluation prints a few held-out predictions so the learning result is
 *   easy to inspect manually.
 *
 * This is the smallest example in the repository that shows the entire flow:
 * create a model, build a computation graph, backpropagate through it, update
 * parameters, and run inference with the trained model.
 */
#define N_EPOCHS 2000
#define LOG_EVERY 25
#define LEARNING_RATE 0.02

typedef struct {
    double x1;
    double x2;
    double y;
} ToySample;

/* Builds the full-batch mean squared error loss over the provided samples. */
static Value *compute_loss(MLP *model, const ToySample *samples, size_t n_samples) {
    Value *total_loss = value_create_leaf(0.0);
    if (total_loss == NULL)
        return NULL;
    for (size_t i = 0; i < n_samples; i++) {
        Value *x0 = value_create_leaf(samples[i].x1);
        Value *x1 = value_create_leaf(samples[i].x2);
        Value *inputs[] = {x0, x1};
        Value **outputs = mlp_forward(model, inputs);
        if (x0 == NULL || x1 == NULL || outputs == NULL || outputs[0] == NULL) {
            value_release(total_loss);
            value_release(x0);
            value_release(x1);
            if (outputs != NULL) {
                value_release(outputs[0]);
                free(outputs);
            }
            return NULL;
        }
        Value *neg_target = value_create_leaf(-samples[i].y);
        /* `value_add(output, -target)` expresses (prediction - target) with the
         * scalar ops currently available in the autograd engine. */
        Value *diff = value_add(outputs[0], neg_target);
        Value *sq_error = value_pow(diff, 2.0);
        if (neg_target == NULL || diff == NULL || sq_error == NULL) {
            value_release(total_loss);
            value_release(neg_target);
            value_release(diff);
            value_release(sq_error);
            value_release(outputs[0]);
            free(outputs);
            value_release(x0);
            value_release(x1);
            return NULL;
        }
        Value *tmp = total_loss;
        total_loss = value_add(total_loss, sq_error);
        if (total_loss == NULL) {
            value_release(tmp);
            value_release(sq_error);
            value_release(diff);
            value_release(neg_target);
            value_release(outputs[0]);
            free(outputs);
            value_release(x0);
            value_release(x1);
            return NULL;
        }

        value_release(tmp);
        value_release(sq_error);
        value_release(diff);
        value_release(neg_target);
        value_release(outputs[0]);
        free(outputs);
        value_release(x0);
        value_release(x1);
    }

    Value *scale = value_create_leaf(1.0 / (double)n_samples);
    Value *tmp = total_loss;
    total_loss = value_mul(total_loss, scale);
    if (scale == NULL || total_loss == NULL) {
        value_release(tmp);
        value_release(scale);
        return NULL;
    }
    value_release(tmp);
    value_release(scale);
    return total_loss;
}

/* Runs one forward pass and returns the scalar prediction as a plain double. */
static double predict(MLP *model, double x1_value, double x2_value) {
    Value *x0 = value_create_leaf(x1_value);
    Value *x1 = value_create_leaf(x2_value);
    Value *inputs[] = {x0, x1};
    Value **outputs = mlp_forward(model, inputs);
    if (x0 == NULL || x1 == NULL || outputs == NULL || outputs[0] == NULL) {
        value_release(x0);
        value_release(x1);
        if (outputs != NULL) {
            value_release(outputs[0]);
            free(outputs);
        }
        return 0.0;
    }
    double prediction = outputs[0]->data;

    value_release(outputs[0]);
    free(outputs);
    value_release(x0);
    value_release(x1);
    return prediction;
}

/* Trains the toy model and prints both the loss curve and final predictions. */
int main(void) {
    static const ToySample train_samples[] = {
        {-1.0, -1.0, 0.0}, {-1.0, 0.0, 0.0}, {-1.0, 1.0, 0.0}, {-1.0, 2.0, 1.0},
        {0.0, -1.0, 0.0},  {0.0, 0.0, 0.0},  {0.0, 1.0, 1.0},  {0.0, 2.0, 2.0},
        {1.0, -1.0, 0.0},  {1.0, 0.0, 1.0},  {1.0, 1.0, 2.0},  {1.0, 2.0, 3.0},
        {2.0, -1.0, 1.0},  {2.0, 0.0, 2.0},  {2.0, 1.0, 3.0},  {2.0, 2.0, 4.0},
    };
    static const ToySample eval_samples[] = {
        {-0.5, -0.5, 0.0},
        {-0.5, 1.5, 1.0},
        {0.5, 0.5, 1.0},
        {1.5, 0.5, 2.0},
    };
    uint32_t nouts[] = {8, 1};

    srand(42);
    MLP *model = mlp_create(2, nouts, 2);
    Vector *parameters = mlp_parameters(model);
    if (model == NULL || parameters == NULL) {
        fprintf(stderr, "Initialization failed.\n");
        vector_free(parameters);
        mlp_free(model);
        return 1;
    }
    Value *initial_loss = compute_loss(model, train_samples, sizeof(train_samples) / sizeof(train_samples[0]));
    if (initial_loss == NULL) {
        fprintf(stderr, "Initial loss computation failed.\n");
        vector_free(parameters);
        mlp_free(model);
        return 1;
    }

    printf("Training toy regression model on %zu samples\n",
           sizeof(train_samples) / sizeof(train_samples[0]));
    printf("Target: y = max(0, x1 + x2)\n");
    printf("Initial loss: %.6f\n", initial_loss->data);

    for (int epoch = 0; epoch < N_EPOCHS; epoch++) {
        Value *loss = compute_loss(model, train_samples, sizeof(train_samples) / sizeof(train_samples[0]));
        if (loss == NULL) {
            fprintf(stderr, "Loss computation failed at epoch %d.\n", epoch);
            value_release(initial_loss);
            vector_free(parameters);
            mlp_free(model);
            return 1;
        }

        for (size_t i = 0; i < parameters->size; i++) {
            Value *parameter = vector_get(parameters, i);
            parameter->grad = 0.0;
        }
        if (value_backward(loss) == -1) {
            fprintf(stderr, "Backward pass failed at epoch %d.\n", epoch);
            value_release(loss);
            value_release(initial_loss);
            vector_free(parameters);
            mlp_free(model);
            return 1;
        }
        /* The parameter vector contains every weight and bias in the network, so
         * a single pass here performs vanilla gradient descent on the whole MLP. */
        for (size_t i = 0; i < parameters->size; i++) {
            Value *parameter = vector_get(parameters, i);
            parameter->data -= LEARNING_RATE * parameter->grad;
        }

        if (epoch % LOG_EVERY == 0 || epoch == N_EPOCHS - 1)
            printf("epoch %d loss=%.6f\n", epoch, loss->data);
        value_release(loss);
    }

    Value *final_loss = compute_loss(model, train_samples, sizeof(train_samples) / sizeof(train_samples[0]));
    if (final_loss == NULL) {
        fprintf(stderr, "Final loss computation failed.\n");
        value_release(initial_loss);
        vector_free(parameters);
        mlp_free(model);
        return 1;
    }

    printf("\nFinal loss: %.6f\n", final_loss->data);
    printf("Evaluation samples:\n");
    for (size_t i = 0; i < sizeof(eval_samples) / sizeof(eval_samples[0]); i++) {
        double prediction = predict(model, eval_samples[i].x1, eval_samples[i].x2);
        printf("  x=(%.1f, %.1f) pred=%.4f target=%.4f\n",
               eval_samples[i].x1, eval_samples[i].x2, prediction, eval_samples[i].y);
    }

    value_release(final_loss);
    value_release(initial_loss);
    vector_free(parameters);
    mlp_free(model);
    return 0;
}
