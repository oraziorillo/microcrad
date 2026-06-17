# microcrad — build test binaries and run suites

CC := gcc
CFLAGS := -Wall -Wextra -g
LDFLAGS := -lm
SANITIZER_FLAGS := -fsanitize=address,undefined -fno-omit-frame-pointer
STRICT_CFLAGS := -std=c11 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Wstrict-prototypes -Wmissing-prototypes -g

SRC_DIR := src
TEST_DIR := test
BUILD_DIR := build

MAKEFLAGS += --no-builtin-rules
.SUFFIXES:

.PHONY: all test clean test_set test_value test_vector test_neuron test_layer test_mlp \
	header_check strict sanitize ci example_toy_regression mnist_download example_mnist

BUILD_FLAGS_FILE := $(BUILD_DIR)/.build-flags

all: test

# ---------------------------------------------------------------------------
# Object files
# ---------------------------------------------------------------------------

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_FLAGS_FILE): FORCE | $(BUILD_DIR)
	@printf '%s\n' 'CC=$(CC)' 'CFLAGS=$(CFLAGS)' 'LDFLAGS=$(LDFLAGS)' > $@.tmp
	@if ! cmp -s $@.tmp $@ 2>/dev/null; then \
		rm -f $(BUILD_DIR)/*.o $(BUILD_DIR)/test_* $(BUILD_DIR)/example_* $(BUILD_DIR)/header_smoke.o; \
		mv $@.tmp $@; \
	else \
		rm -f $@.tmp; \
	fi

.PHONY: FORCE
FORCE:

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c $(BUILD_FLAGS_FILE) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/test_%.o: $(TEST_DIR)/test_%.c $(BUILD_FLAGS_FILE) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/header_smoke.o: $(TEST_DIR)/header_smoke.c $(BUILD_FLAGS_FILE) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

# ---------------------------------------------------------------------------
# Test binaries (link only required objects per suite)
# ---------------------------------------------------------------------------

BASE_LIB_OBJS := $(BUILD_DIR)/simpleset.o $(BUILD_DIR)/value.o $(BUILD_DIR)/vector.o

$(BUILD_DIR)/test_set: $(BUILD_FLAGS_FILE) $(BUILD_DIR)/simpleset.o $(BUILD_DIR)/test_set.o
	$(CC) -o $@ $(filter-out $(BUILD_FLAGS_FILE),$^) $(LDFLAGS)

$(BUILD_DIR)/test_value: $(BUILD_FLAGS_FILE) $(BASE_LIB_OBJS) $(BUILD_DIR)/test_value.o
	$(CC) -o $@ $(filter-out $(BUILD_FLAGS_FILE),$^) $(LDFLAGS)

$(BUILD_DIR)/test_vector: $(BUILD_FLAGS_FILE) $(BASE_LIB_OBJS) $(BUILD_DIR)/test_vector.o
	$(CC) -o $@ $(filter-out $(BUILD_FLAGS_FILE),$^) $(LDFLAGS)

$(BUILD_DIR)/test_neuron: $(BUILD_FLAGS_FILE) $(BASE_LIB_OBJS) $(BUILD_DIR)/neuron.o $(BUILD_DIR)/test_neuron.o
	$(CC) -o $@ $(filter-out $(BUILD_FLAGS_FILE),$^) $(LDFLAGS)

$(BUILD_DIR)/test_layer: $(BUILD_FLAGS_FILE) $(BASE_LIB_OBJS) $(BUILD_DIR)/neuron.o $(BUILD_DIR)/layer.o $(BUILD_DIR)/test_layer.o
	$(CC) -o $@ $(filter-out $(BUILD_FLAGS_FILE),$^) $(LDFLAGS)

$(BUILD_DIR)/test_mlp: $(BUILD_FLAGS_FILE) $(BASE_LIB_OBJS) $(BUILD_DIR)/neuron.o $(BUILD_DIR)/layer.o $(BUILD_DIR)/mlp.o $(BUILD_DIR)/test_mlp.o
	$(CC) -o $@ $(filter-out $(BUILD_FLAGS_FILE),$^) $(LDFLAGS)

# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------

TEST_BINS := $(BUILD_DIR)/test_set $(BUILD_DIR)/test_value $(BUILD_DIR)/test_vector \
	$(BUILD_DIR)/test_neuron $(BUILD_DIR)/test_layer $(BUILD_DIR)/test_mlp

test: $(TEST_BINS)
	$(BUILD_DIR)/test_set && \
	$(BUILD_DIR)/test_value && \
	$(BUILD_DIR)/test_vector && \
	$(BUILD_DIR)/test_neuron && \
	$(BUILD_DIR)/test_layer && \
	$(BUILD_DIR)/test_mlp

test_set: $(BUILD_DIR)/test_set
	$(BUILD_DIR)/test_set

test_value: $(BUILD_DIR)/test_value
	$(BUILD_DIR)/test_value

test_vector: $(BUILD_DIR)/test_vector
	$(BUILD_DIR)/test_vector

test_neuron: $(BUILD_DIR)/test_neuron
	$(BUILD_DIR)/test_neuron

test_layer: $(BUILD_DIR)/test_layer
	$(BUILD_DIR)/test_layer

test_mlp: $(BUILD_DIR)/test_mlp
	$(BUILD_DIR)/test_mlp

header_check: $(BUILD_DIR)/header_smoke.o

strict:
	$(MAKE) clean
	$(MAKE) CFLAGS='$(STRICT_CFLAGS)' header_check
	$(MAKE) CFLAGS='$(STRICT_CFLAGS)' test

sanitize:
	$(MAKE) clean
	$(MAKE) CFLAGS='$(CFLAGS) $(SANITIZER_FLAGS)' LDFLAGS='$(LDFLAGS) $(SANITIZER_FLAGS)' \
		header_check test

ci: header_check test strict sanitize

example_toy_regression: $(BUILD_FLAGS_FILE) $(BASE_LIB_OBJS) $(BUILD_DIR)/neuron.o $(BUILD_DIR)/layer.o $(BUILD_DIR)/mlp.o examples/toy_regression/train_on_toy_regression.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $(BUILD_DIR)/example_toy_regression $(filter-out $(BUILD_FLAGS_FILE),$^) $(LDFLAGS)
	$(BUILD_DIR)/example_toy_regression

mnist_download:
	sh examples/mnist/download_data.sh

example_mnist: mnist_download $(BUILD_FLAGS_FILE) $(BASE_LIB_OBJS) $(BUILD_DIR)/neuron.o $(BUILD_DIR)/layer.o $(BUILD_DIR)/mlp.o examples/mnist/train_on_mnist.c examples/mnist/mnist.c examples/mnist/idx.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $(BUILD_DIR)/example_mnist $(filter-out $(BUILD_FLAGS_FILE),$^) $(LDFLAGS)
	cd examples/mnist && ../../build/example_mnist

clean:
	rm -rf $(BUILD_DIR) *.o test_set test_value test_vector test_neuron test_layer test_mlp \
		example_toy_regression example_mnist
