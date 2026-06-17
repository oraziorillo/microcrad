#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

struct idx_file {
    FILE* fp;
    int32_t *dims;
    int32_t n_records;
    int32_t elem_count;
    uint8_t n_dims;
    uint8_t elem_size;
};

typedef struct idx_file idx_file_t;

idx_file_t *idx_file_open(const char *path);
int idx_file_read(idx_file_t *ifp, int offset, int n, void **data);
void idx_file_close(idx_file_t *ifp);


