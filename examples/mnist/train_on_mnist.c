#include <stdio.h>
#include <assert.h>
#include <time.h>
#include "mnist.h"
#include "../../src/mlp.h"
#include "../../src/vector.h"

/*
 * Conceptual MNIST wiring example.
 *
 * This module shows how to connect the generic autograd engine and MLP
 * implementation to a real dataset stored in IDX files. It opens the MNIST
 * images and labels, converts each image into an array of scalar `Value`
 * leaves, feeds them through a multi-layer perceptron, computes a dataset-wide
 * loss, backpropagates once per epoch, and updates all trainable parameters.
 *
 * The example is intentionally direct rather than optimized:
 * - it reads one datapoint at a time from disk;
 * - it uses a full-dataset loss instead of mini-batches;
 * - it keeps the training loop explicit so the relationship between
 *   `Value`, `mlp_forward`, `value_backward`, and the parameter update is easy
 *   to follow.
 *
 * As written, this example is illustrative only. It prioritizes readability and
 * repository integration over numerical suitability, performance, or meaningful
 * MNIST training behavior.
 */
#define N_CLASSES 10
#define N_EPOCHS 1

/* Computes the average scalar objective used by this illustrative example. */
Value *compute_loss(MLP* model, mnist_dataset_t *ds) {
	int32_t n_examples = mnist_dataset_get_size(ds);
	int32_t n_features = mnist_dataset_get_fimage_size(ds);
	Value **x = malloc(n_features*sizeof(Value *));
	Value *total_loss = value_create_leaf(0);
	for (int i = 0; i < n_examples; i++) {
	    mnist_datapoint_t *dp;
	    if (mnist_dataset_read(ds, i, 1, &dp) != 1) {
	    	fprintf(stderr, 
					"%s - Error: Coundn't read image %d from mnist dataset.\n", 
					__func__, i);
			return NULL;
		}
			for (int j = 0; j < n_features; j++) 
				x[j] = value_create_leaf(dp->fimage[j]);
			Value **scores = mlp_forward(model, x);
		    Value *loss = value_create_leaf(0);
			Value *tmp = loss;
		    for (uint8_t i = 0; i < N_CLASSES; i++) {
				/* This mask keeps only the target-class contribution inside the
				 * example's hand-built scalar objective. */
				Value *neg_label_mask = value_create_leaf(-(i==dp->label));
				Value *log_likelihood = value_log(scores[i]);
				Value *closs = value_mul(log_likelihood, neg_label_mask);
		    	/* Rebind `loss` to the next node in the graph while `tmp` keeps the
		    	 * previous accumulator alive long enough to release it safely. */
		    	loss = value_add(tmp, closs);
				value_release(neg_label_mask);
				value_release(log_likelihood);
				value_release(closs);
				value_release(tmp);
			tmp = loss;
	    }
		tmp = total_loss;
		total_loss = value_add(total_loss, loss);
		value_release(tmp);
		value_release(loss);
		mnist_datapoint_destroy(dp);
		for (int j = 0; j < n_features; j++) 
			value_release(x[j]);
		for (int j = 0; j < N_CLASSES; j++)
			value_release(scores[j]);
		free(scores);
	}
	free(x);
	Value *tmp = total_loss;
	Value *scale_factor = value_create_leaf(1.0/n_examples);
	total_loss = value_mul(total_loss, scale_factor);
	value_release(tmp);
	value_release(scale_factor);
	printf("total_loss: %f\n", total_loss->data);
	return total_loss;
}

/* Loads MNIST, trains one model, evaluates on the test split, and cleans up. */
int main() {
	unsigned int seed = time(0);	
	srand(seed);
	printf("Seed: %u\n", seed);
	printf("Warning: this MNIST program is a conceptual wiring demo only.\n");
	printf("It is scalar, slow, and not numerically suitable for meaningful MNIST training with the current ReLU-only model.\n");
	
	// Load the dataset
    mnist_dataset_t *train_ds = mnist_dataset_open(
			"data/train-images.idx3-ubyte", "data/train-labels.idx1-ubyte");
	
	// Initialize MLP
	printf("Initializing MLP...\n");
	uint32_t nin = (uint32_t)mnist_dataset_get_fimage_size(train_ds);
	uint32_t nouts[3] = {128, 64, N_CLASSES};
	MLP* model = mlp_create(nin, nouts, 3);
	Vector *paras = mlp_parameters(model);
	printf("Initializing MLP...DONE\n");
	mlp_print(model);
	double lr = 0.1;

	// Training loop
	printf("Training the model on %d examples for %d epochs...\n", 
			mnist_dataset_get_size(train_ds), N_EPOCHS);
	for (uint32_t i=0; i<N_EPOCHS; i++) {
	    // TODO: mnist_dataset_shuffle(ds);
		Value* loss = compute_loss(model, train_ds);
		if (loss == NULL) {
	    	fprintf(stderr, 
					"%s - Error: Training Failed.\n", 
					__func__);
			return 1;
			}
			// zero grad
			for (size_t i = 0; i < paras->size; i++) {
				Value *p = vector_get(paras, i);
				p->grad = 0;
			}
			if (value_backward(loss) == -1) {
	    		fprintf(stderr,
						"%s - Error: Backward pass failed at epoch %u.\n",
						__func__, i);
				value_release(loss);
				mnist_dataset_close(train_ds);
				mlp_free(model);
				vector_free(paras);
				return 1;
			}
			lr -= 0.099*i / N_EPOCHS;
			/* `paras` is a flat list of every trainable scalar in the network, so
			 * updating it here updates the entire model in-place. */
			for (size_t i = 0; i < paras->size; i++) {
				Value *p = vector_get(paras, i);
				p->data -= lr * p->grad;
			}
		printf("step %u: loss=%f, lr=%f\n", i, loss->data, lr);
		value_release(loss);
	}
	mnist_dataset_close(train_ds);

	// Test
    mnist_dataset_t *test_ds = mnist_dataset_open(
			"data/t10k-images.idx3-ubyte", "data/t10k-labels.idx1-ubyte");
	printf("\nTesting the model on %d examples...\n",
			mnist_dataset_get_size(test_ds));
	Value *loss = compute_loss(model, test_ds);
	printf("loss=%f\n", loss->data);
	mnist_dataset_close(test_ds);

	// Cleanup
	value_release(loss);
	mlp_free(model);
	vector_free(paras);
	return 0;
}
