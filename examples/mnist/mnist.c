/*
 * MNIST dataset helpers built on top of IDX readers, covering dataset
 * opening, batched sample reads, and simple image rendering utilities.
 */
#include "mnist.h"

#define IMG_XSIZE 28
#define IMG_YSIZE 28

/* Opens the image and label IDX files that together make up one MNIST split. */
mnist_dataset_t *mnist_dataset_open(const char *images_path, const char *labels_path) {
	mnist_dataset_t *ds = (mnist_dataset_t *)malloc(sizeof(*ds));
	if (ds == NULL)
		goto mnist_dataset_open_fail_1;
	if ((ds->images_idx_file = idx_file_open(images_path)) == NULL) {
		fprintf(stderr, "%s - ERROR: Couldn't open IDX file at %s.\n", 
				__func__, images_path);
		goto mnist_dataset_open_fail_2;
	}
	if ((ds->labels_idx_file = idx_file_open(labels_path)) == NULL) {
		fprintf(stderr, "%s - ERROR: Couldn't open IDX file at %s.\n", 
				__func__, labels_path);
		goto mnist_dataset_open_fail_3;
	}
	return ds;

mnist_dataset_open_fail_3:
	idx_file_close(ds->images_idx_file);

mnist_dataset_open_fail_2:
	free(ds);

	mnist_dataset_open_fail_1:
		return NULL;
}

/* Returns the number of examples stored in the dataset split. */
int32_t mnist_dataset_get_size(mnist_dataset_t *ds) {
	return ds->images_idx_file->n_records;
}

/* Returns the flattened image size, 28 * 28 for standard MNIST. */
int32_t mnist_dataset_get_fimage_size(mnist_dataset_t *ds) {
	return ds->images_idx_file->elem_count;
}

/* Reads `n` datapoints starting at `idx` and pairs image buffers with labels. */
int mnist_dataset_read(mnist_dataset_t *ds, int idx, int n, mnist_datapoint_t **dps) {
	if (n < 1) return 0;
	void *fimages = NULL, *flabels = NULL;
	int images_read = idx_file_read(ds->images_idx_file, idx, n, &fimages);
	    int labels_read = idx_file_read(ds->labels_idx_file, idx, n, &flabels);
    if(images_read != labels_read) {
		fprintf(stderr, "%s - ERROR: mismatch between the number of images and labels read.", __func__);
		return 0;
	}
	*dps = malloc(n*sizeof(mnist_datapoint_t));
	if (*dps == NULL) {
		fprintf(stderr,
				"%s - ERROR: Coundn't allocate memory for datapoints to read.\n",
				__func__);
		return 0;
		}
		int32_t fimage_size = mnist_dataset_get_fimage_size(ds);
		for (int i = 0; i < n; i++) {
			/* Each datapoint points into the shared image buffer returned by
			 * `idx_file_read`, so destroying one datapoint frees that entire block. */
			(*dps)[i].fimage = &(((uint8_t *)fimages)[i*fimage_size]);
			(*dps)[i].label = ((uint8_t *)flabels)[i];
		}
		return images_read;
}

/* Releases both IDX handles and the dataset wrapper itself. */
void mnist_dataset_close(mnist_dataset_t *ds) {
    if (!ds) return;
    if (ds->images_idx_file) idx_file_close(ds->images_idx_file);
	if (ds->labels_idx_file) idx_file_close(ds->labels_idx_file);
	free(ds);
}

/* Renders one MNIST image as ASCII art for terminal inspection. */
void mnist_datapoint_print_fimage(mnist_datapoint_t *dp) {
    static const char shades[] = " .:-=+*#%@";
    for (uint32_t y = 0; y < IMG_YSIZE; y++) {
        for (uint32_t x = 0; x < IMG_XSIZE; x++) {
            int p = dp->fimage[y * IMG_XSIZE + x];
            int i = p * 9 / 255;
            putchar(shades[i]);
        }
        putchar('\n');
    }
}

/* Destroys a datapoint and the backing image buffer returned by idx_file_read. */
void mnist_datapoint_destroy(mnist_datapoint_t *dp) {
	if (dp->fimage) free(dp->fimage);
	free(dp);
}
