/* A simple implementation of a `set` data structure for dynamically
 * allocated objects. The pointer value (memory address) is used as
 * the hash key, so elements are compared by pointer identity.
 * Only insertion and membership testing are supported.
 */

#include "simpleset.h"
#include "error.h"
#include <inttypes.h>
#include <stdint.h>

/* 16 hex digits (0-9, A-F) + 1 slot for the '\0' sentinel */
# define MAX_N_NEXT 17

SimpleSet *set_create(void) {
	SimpleSet *s = (SimpleSet *)malloc(sizeof(SimpleSet));
	if (s == NULL) {
		MC_LOG_ERR("Memory allocation failed");
		return NULL;
	}
	s->first = (_SimpleSetNode **)malloc(MAX_N_NEXT * sizeof(_SimpleSetNode *));
	if (s->first == NULL) {
		MC_LOG_ERR("Memory allocation failed");
		free(s);
		return NULL;
	}
	for (int i = 0; i < MAX_N_NEXT; i++)
		s->first[i] = NULL;
	return s;
}

static _SimpleSetNode *_node_create(char value) {
	_SimpleSetNode *n = (_SimpleSetNode *)malloc(sizeof(_SimpleSetNode));
	if (n == NULL) {
		MC_LOG_ERR("Memory allocation failed");
		return NULL;
	}
	n->value = value;
	n->next = (_SimpleSetNode **)malloc(MAX_N_NEXT * sizeof(_SimpleSetNode *));
	if (n->next == NULL) {
		MC_LOG_ERR("Memory allocation failed");
		free(n);
		return NULL;
	}
	for (int i = 0; i < MAX_N_NEXT; i++)
		n->next[i] = NULL;
	return n;
}

/* Converts a pointer to its uppercase hex string representation,
 * which is then used as the trie key for insertion and lookup. */
static char *_pointer_to_string(void *ptr) {
	uintptr_t value = (uintptr_t)ptr;
	size_t bufsize = sizeof(uintptr_t) * 2 + 1;
	char *pv = (char *)malloc(bufsize);
	if (pv == NULL) {
		MC_LOG_ERR("Memory allocation failed");
		return NULL;
	}
	snprintf(pv, bufsize, "%0*" PRIXPTR, (int)(sizeof(uintptr_t) * 2), value);
	return pv;
}

/* Maps a hex character to a child index in the trie node.
 * '\0' maps to index 16, acting as the end-of-key sentinel. */
static int _hex_digit_to_index(char hex_digit) {
	if (hex_digit == '\0') return 16;
	if (hex_digit >= '0' && hex_digit <= '9') return hex_digit - '0';
	if (hex_digit >= 'A' && hex_digit <= 'F') return hex_digit - 'A' + 10;
	MC_LOG_ERR_FMT("Invalid hex digit '%c'", hex_digit);
	return -1;
}

 /* Auxiliary recursive function for set_contains */
static int _set_contains_rec(_SimpleSetNode *n, char *pv) {
	if (n == NULL) return 0;
	int idx = _hex_digit_to_index(pv[0]);
	if (idx == -1) {
		MC_LOG_ERR("Call to _hex_digit_to_index failed");
		return 0;
	}
	if (n->next[idx] == NULL)
		return 0;
	if (pv[0] == '\0')
		return 1;
	return _set_contains_rec(n->next[idx], &pv[1]);
}

/* Walks the trie one hex digit at a time.
 * A path exists iff a non-NULL node is found at the '\0' sentinel index. */
int set_contains(SimpleSet *s, void *el) {
	if (s == NULL) {
		MC_LOG_ERR("Argument `s` is NULL");
		return -1;
	}
	char *pv = _pointer_to_string(el);
	if (pv == NULL) {
		MC_LOG_ERR("Call to _pointer_to_string failed");
		return -1;
	}
	int idx = _hex_digit_to_index(pv[0]);
	if (idx == -1) {
		MC_LOG_ERR("Call to _hex_digit_to_index failed");
		free(pv);
		return -1;
	}
	int contains = _set_contains_rec(s->first[idx], &pv[1]);
	free(pv);
	return contains;
}

/* Frees a subtree rooted at `n`. */
static void _set_free_rec(_SimpleSetNode *n) {
	if (n == NULL) return;
	for (int i = 0; i < MAX_N_NEXT; i++) {
		if (n->next[i] == NULL) continue;
		_set_free_rec(n->next[i]);
	}
	free(n->next);
	free(n);
}

/* Builds a detached suffix chain for `pv`.
 * The returned subtree is not linked into the trie until the whole suffix exists. */
static _SimpleSetNode *_build_suffix_chain(char *pv) {
	_SimpleSetNode *n = _node_create(pv[0]);
	if (n == NULL) {
		MC_LOG_ERR_FMT("Call to _node_create failed for element '%c'", pv[0]);
		return NULL;
	}
	if (pv[0] == '\0') return n;
	int idx = _hex_digit_to_index(pv[1]);
	if (idx == -1) {
		MC_LOG_ERR_FMT("Call to _hex_digit_to_index failed for element '%c'", pv[1]);
		_set_free_rec(n);
		return NULL;
	}
	n->next[idx] = _build_suffix_chain(&pv[1]);
	if (n->next[idx] == NULL) {
		_set_free_rec(n);
		return NULL;
	}
	return n;
}

/* Inserts a path into the trie, creating intermediate nodes as needed.
 * Stops once the '\0' sentinel node has been created.
 * Returns 0 on success, -1 on failure. */
int set_add(SimpleSet *s, void *el) {
	if (s == NULL) {
		MC_LOG_ERR("Argument `s` is NULL");
		return -1;
	}
	char *pv = _pointer_to_string(el);
	if (pv == NULL) {
		MC_LOG_ERR("Call to _pointer_to_string failed");
		return -1;
	}
	int idx = _hex_digit_to_index(pv[0]);
	if (idx == -1) {
		MC_LOG_ERR_FMT("Call to _hex_digit_to_index failed for element '%c'", pv[0]);
		free(pv);
		return -1;
	}
	if (s->first[idx] == NULL) {
		/* Nothing exists for this first digit yet, so build the full missing path
		 * off-trie and only publish it once construction succeeds. */
		s->first[idx] = _build_suffix_chain(pv);
		free(pv);
		return s->first[idx] == NULL ? -1 : 0;
	}
	_SimpleSetNode *cursor = s->first[idx];
	char *suffix = &pv[1];
	while (1) {
		int child_idx = _hex_digit_to_index(suffix[0]);
		if (child_idx == -1) {
			MC_LOG_ERR_FMT("Call to _hex_digit_to_index failed for element '%c'", suffix[0]);
			free(pv);
			return -1;
		}
		if (cursor->next[child_idx] == NULL) {
			/* We found the first missing edge in an existing path. Build the entire
			 * remaining suffix before linking it here so allocation failure cannot
			 * leave behind a partially inserted branch. */
			cursor->next[child_idx] = _build_suffix_chain(suffix);
			free(pv);
			return cursor->next[child_idx] == NULL ? -1 : 0;
		}
		if (suffix[0] == '\0') {
			free(pv);
			return 0;
		}
		cursor = cursor->next[child_idx];
		suffix = &suffix[1];
	}
}

/* Post-order traversal to free every node in the subtree. */
void set_free(SimpleSet *s) {
	if (s == NULL) return;
	for (int i = 0; i < MAX_N_NEXT; i++) {
		_set_free_rec(s->first[i]);
	}
	free(s->first);
	free(s);
}
