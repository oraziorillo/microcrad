/*
 * IDX utilities for validating headers, opening IDX files, and reading
 * record-oriented tensor data.
 */
#include "idx.h"

/* Checks whether the dtype arg is a valid one according to
 * the IDX format */
int idx_is_dtype_valid(uint8_t dtype) {
    switch (dtype) {
        case 8: // unsigned byte
        case 9: // signed byte
        case 11: // short
        case 12: // int
        case 13: // float
        case 14: // double
			return 1;
        default:
            return 0;
    }
}

/* Maps each dtype in IDX format to its size (in bytes) */
uint8_t idx_get_dtype_size(uint8_t dtype) {
    switch (dtype) {
        case 8: // unsigned byte
        case 9: // signed byte
            return 1;
        case 11: // short
           return 2;
        case 12: // int
        case 13: // float
            return 4;
        case 14: // double
            return 8;
        default:
            return -1;
    }
}

/* Opens an IDX file and parses its header into an `idx_file_t` descriptor. */
idx_file_t *idx_file_open(const char* path) {
	idx_file_t *ifp = malloc(sizeof(*ifp));
	if (ifp == NULL) {
		fprintf(
			stderr, 
			"%s - ERROR: Coundn't allocate memory for idx_file_t", 
			__func__
		);
		goto idx_file_open_fail_1;
	}
	ifp->fp = fopen(path, "rb");
	if (ifp->fp == NULL) {
        fprintf(stderr, "%s - ERROR: Unable to open file %s\n", __func__, path);
		goto idx_file_open_fail_2;
	}

    // The first line of an IDX file contains a 4-bytes magic number.
    uint8_t buf[4];
    if (fread(buf, 1, 4, ifp->fp) != 4) {
        fprintf(stderr, "%s - ERROR: Invalid magic number\n", __func__);
        goto idx_file_open_fail_3;
    }

    // The first 2 bytes are always 0.
    
	// The third byte codes the type of the data.
    if (!idx_is_dtype_valid(buf[2])) {
        fprintf(stderr, "%s - ERROR: Invalid dtype: %02X\n", __func__, buf[2]);
        goto idx_file_open_fail_3;
    }
	ifp->elem_size = idx_get_dtype_size(buf[2]);
	
    // The fourth byte codes the number of dimensions of the vector/matrix.
    if (buf[3] < 1) {
        fprintf(stderr, "%s - ERROR: Invalid n_dims: %u\n", __func__, buf[3]);
        goto idx_file_open_fail_3;
    }
	ifp->n_dims = buf[3];

    // The following n_dims lines contain one int per dimension,
    // i.e. the size in each dimension
	ifp->elem_count = 1;
	ifp->dims = malloc(sizeof(int32_t) * (size_t)ifp->n_dims);
	if (ifp->dims == NULL) {
        fprintf(stderr, 
				"%s - ERROR: Couldn't allocate memory for dims array\n", __func__);
		goto idx_file_open_fail_3;
	}

    for (uint8_t i=0; i<ifp->n_dims; i++) {
        if (fread(buf, sizeof(uint32_t), 1, ifp->fp) != 1) {
			fprintf(stderr, "%s - ERROR: Coundn't read size of dim %u\n", __func__, i);
			goto idx_file_open_fail_4;
		}
        // IDX is big endian
		ifp->dims[i] = ((uint32_t)buf[0] << 24) | ((uint32_t)buf[1] << 16)
                       | ((uint32_t)buf[2] << 8) | (uint32_t)buf[3];
		// the first dimension represents the number of examples 
		if (i==0) ifp->n_records = ifp->dims[i];
		// the other ones represent the size of each other dimension
		else ifp->elem_count *= ifp->dims[i];
    }
	return ifp;

idx_file_open_fail_4:
    free(ifp->dims);

idx_file_open_fail_3:
    fclose(ifp->fp);

idx_file_open_fail_2:
    free(ifp);

	idx_file_open_fail_1:
		return NULL;
}

/* Reads n records from ifp skipping the first skip records in buf data.
 * Returns the number of records read. */
int idx_file_read(idx_file_t *ifp, int skip, int n, void **data) {

	// The header is composed by the magic number (4 bytes)
	// and the shape metadata, i.e. one int32_t number for each dimension
	int header_bsize = 4 + (int)sizeof(int32_t)*(int)ifp->n_dims; 
	int record_bsize = (int)ifp->elem_count*(int)ifp->elem_size;
	
	// Move the fp at the beginning of the file, 
	// offset it by the header size and `skip` records
	fseek(ifp->fp, header_bsize+skip*record_bsize, SEEK_SET);

	*data = malloc(n*record_bsize);
	if (*data == NULL) {
        fprintf(stderr, 
	           	"%s - ERROR: Unable to allocate memory for data.\n", 
				__func__);
		return 0;
	}

	// Read n records of size record_bsize
    if (fread(*data, record_bsize, n, ifp->fp) != (size_t)n) {
        fprintf(stderr, 
				"%s - ERROR: Unable to read %d records of size %d.\n",
				__func__, n, record_bsize);
        return 0;
	}

	uint8_t *p = (uint8_t *)(*data);
	// For each record, convert all its elements to the host's byte order
	for (int i = 0; i < n; i++) {
        // IDX stores multi-byte values big-endian. Assemble each element from its
        // raw bytes (in place) so the result is correct on any host byte order.
        // Single-byte types need no work.
        for (int32_t j = 0; j < ifp->elem_count; j++) {
			if (ifp->elem_size == 2) {
				uint16_t *d = (uint16_t *)(*data);
				d[i*ifp->elem_count+j] = 
					((uint16_t)p[i*ifp->elem_count+j*2] << 8)
					| (uint16_t)p[i*ifp->elem_count+j*2+1];
			} else if (ifp->elem_size == 4) {
                uint32_t *d = (uint32_t *)(*data);
				d[i*ifp->elem_count+j] = 
					((uint32_t)p[i*ifp->elem_count+j*4] << 24)
					| ((uint32_t)p[i*ifp->elem_count+j*4+1] << 16)
					| ((uint32_t)p[i*ifp->elem_count+j*4+2] << 8) 
					| (uint32_t)p[i*ifp->elem_count+j*4+3];
            } else if (ifp->elem_size == 8) {
                uint64_t *d = (uint64_t *)(*data);
                d[i*ifp->elem_count+j] =
					((uint64_t)p[i*ifp->elem_count+j*8] << 56)
					| ((uint64_t)p[i*ifp->elem_count+j*8+1] << 48)
                    | ((uint64_t)p[i*ifp->elem_count+j*8+2] << 40)
					| ((uint64_t)p[i*ifp->elem_count+j*8+3] << 32)
                    | ((uint64_t)p[i*ifp->elem_count+j*8+4] << 24)
					| ((uint64_t)p[i*ifp->elem_count+j*8+5] << 16)
                    | ((uint64_t)p[i*ifp->elem_count+j*8+6] << 8)
					| (uint64_t)p[i*ifp->elem_count+j*8+7];
            }
	    }
	}
	    return n;
}

/* Closes an IDX descriptor and frees the parsed metadata. */
void idx_file_close(idx_file_t* ifp) {
	if (!ifp) return;
    if (ifp->fp) fclose(ifp->fp);
    free(ifp->dims);
    free(ifp);
}
