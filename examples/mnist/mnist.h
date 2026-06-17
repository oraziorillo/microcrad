#include "idx.h"

struct mnist_dataset {
	idx_file_t *images_idx_file;
	idx_file_t *labels_idx_file;
};

struct mnist_datapoint {
    uint8_t *fimage;
    uint8_t label;
};

typedef struct mnist_dataset mnist_dataset_t;
typedef struct mnist_datapoint mnist_datapoint_t;

mnist_dataset_t *mnist_dataset_open(const char *images_path, const char *labels_path);
int32_t mnist_dataset_get_size(mnist_dataset_t *ds);
int32_t mnist_dataset_get_fimage_size(mnist_dataset_t *ds);
int mnist_dataset_read(mnist_dataset_t *ds, int idx, int n, mnist_datapoint_t **dps);
void mnist_dataset_close(mnist_dataset_t *ds);

void mnist_datapoint_print_fimage(mnist_datapoint_t *dp);
void mnist_datapoint_destroy(mnist_datapoint_t *dp);
