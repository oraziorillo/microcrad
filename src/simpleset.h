/* A simple implementation of a `set` data structure for dynamically
 * allocated objects. The pointer value (memory address) is used as
 * the hash key, so elements are compared by pointer identity.
 * Only insertion and membership testing are supported.
 */

#ifndef SIMPLESET_H
#define SIMPLESET_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct _SimpleSetNode {
    struct _SimpleSetNode **next;
    char value;
} _SimpleSetNode;

typedef struct {
    _SimpleSetNode **first;
} SimpleSet;

SimpleSet *set_create(void);
int set_contains(SimpleSet *s, void *el);
int set_add(SimpleSet *s, void *el);
void set_free(SimpleSet *s);

#endif // SIMPLESET_H
