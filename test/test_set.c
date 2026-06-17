#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../src/simpleset.h"
#include "utils.h"

/*
    Tests for SimpleSet module functionality:
    1. Set creation and initial state
    2. Add/contains operations with various inputs
    3. Membership semantics (present vs absent elements)
    4. NULL set and NULL element handling
    5. Duplicate insertion idempotency
    6. Trie structure stress tests (many root children, shared prefixes)
    7. set_free correctness for various states
*/

static int tests_passed = 0;

/* Run fn in a forked child; parent succeeds only if the child exits with status 0. */
static int exits_zero(void (*fn)(void)) {
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        fn();
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

/* Same as exits_zero but compare the child's exit code to expected_code. */
static int exits_code(void (*fn)(void), int expected_code) {
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        fn();
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == expected_code;
}

/* Child: first insert into a newly allocated set (must not crash). */
static void scenario_set_add_on_fresh_set(void) {
    SimpleSet *s = set_create();
    set_add(s, (void *)(uintptr_t)0x1111);
}

/* Child: membership query on an empty set (must not crash). */
static void scenario_set_contains_on_empty_set(void) {
    SimpleSet *s = set_create();
    (void)set_contains(s, (void *)(uintptr_t)0x1111);
}

/* Child: contains with a NULL set pointer should return an error code. */
static void scenario_set_contains_on_null_set(void) {
    int rc = set_contains(NULL, (void *)(uintptr_t)0x1111);
    if (rc != -1)
        _exit(2);
}

/* Child: add with NULL set should return an error code. */
static void scenario_set_add_on_null_set(void) {
    int rc = set_add(NULL, NULL);
    if (rc != -1)
        _exit(2);
}

/* Child: two different small integer "pointers" inserted back-to-back. */
static void scenario_set_add_two_distinct_elements(void) {
    SimpleSet *s = set_create();
    set_add(s, (void *)(uintptr_t)0x1111);
    set_add(s, (void *)(uintptr_t)0x2222);
}

/* Child: after one insert, present key is found and absent key is not (uses _exit codes). */
static void scenario_membership_semantics(void) {
    SimpleSet *s = set_create();
    set_add(s, (void *)(uintptr_t)0xAA);
    if (set_contains(s, (void *)(uintptr_t)0xAA) != 1) _exit(2);
    if (set_contains(s, (void *)(uintptr_t)0xBB) != 0) _exit(3);
    if (set_contains(s, (void *)(uintptr_t)0xAA) != 1) _exit(4);
    _exit(0);
}

/* Child: freeing a NULL set handle should be a no-op. */
static void scenario_set_free_null(void) {
    set_free(NULL);
}

/* Child: free a set that has no elements inserted. */
static void scenario_set_free_empty(void) {
    SimpleSet *s = set_create();
    set_free(s);
}

/* Child: one heap pointer inserted and looked up (real address, not a constant). */
static void scenario_single_malloc_add_contains(void) {
    SimpleSet *s = set_create();
    void *p = malloc(1);
    if (p == NULL)
        _exit(10);
    set_add(s, p);
    if (set_contains(s, p) != 1)
        _exit(11);
    free(p);
    set_free(s);
    _exit(0);
}

/* Child: insert A; a different malloc'd B must not test as a member. */
static void scenario_non_member_after_insert(void) {
    SimpleSet *s = set_create();
    void *a = malloc(1);
    void *b = malloc(1);
    if (a == NULL || b == NULL) {
        free(a);
        free(b);
        _exit(20);
    }
    set_add(s, a);
    if (set_contains(s, b) != 0)
        _exit(21);
    free(a);
    free(b);
    set_free(s);
    _exit(0);
}

/* Child: five distinct allocations all inserted and all retrievable. */
static void scenario_five_distinct_all_found(void) {
    SimpleSet *s = set_create();
    void *p[5];
    for (int i = 0; i < 5; i++) {
        p[i] = malloc(1);
        if (p[i] == NULL) {
            for (int j = 0; j < i; j++)
                free(p[j]);
            set_free(s);
            _exit(30);
        }
        set_add(s, p[i]);
    }
    for (int i = 0; i < 5; i++) {
        if (set_contains(s, p[i]) != 1)
            _exit(31 + i);
    }
    for (int i = 0; i < 5; i++)
        free(p[i]);
    set_free(s);
    _exit(0);
}

/* Child: after five inserts, a sixth malloc'd pointer that was never added is absent. */
static void scenario_non_member_after_many_inserts(void) {
    SimpleSet *s = set_create();
    void *p[5];
    for (int i = 0; i < 5; i++) {
        p[i] = malloc(1);
        if (p[i] == NULL) {
            for (int j = 0; j < i; j++)
                free(p[j]);
            set_free(s);
            _exit(40);
        }
        set_add(s, p[i]);
    }
    void *other = malloc(1);
    if (other == NULL) {
        for (int i = 0; i < 5; i++)
            free(p[i]);
        set_free(s);
        _exit(41);
    }
    if (set_contains(s, other) != 0)
        _exit(42);
    free(other);
    for (int i = 0; i < 5; i++)
        free(p[i]);
    set_free(s);
    _exit(0);
}

/* Child: two fake addresses whose string forms start with different hex digits (trie split). */
static void scenario_two_different_first_hex_digit_both_found(void) {
    SimpleSet *s = set_create();
    void *p1 = (void *)(uintptr_t)0x1111111111111111ULL;
    void *p2 = (void *)(uintptr_t)0x2222222222222222ULL;
    set_add(s, p1);
    set_add(s, p2);
    if (set_contains(s, p1) != 1)
        _exit(50);
    if (set_contains(s, p2) != 1)
        _exit(51);
    set_free(s);
    _exit(0);
}

/* Child: inserting the same heap pointer twice still reports membership once. */
static void scenario_duplicate_insert_idempotent(void) {
    SimpleSet *s = set_create();
    void *p = malloc(16);
    if (p == NULL)
        _exit(60);
    set_add(s, p);
    set_add(s, p);
    if (set_contains(s, p) != 1)
        _exit(61);
    free(p);
    set_free(s);
    _exit(0);
}

/* Child: stress the root bucket with many distinct first hex digits (0..9, A, B). */
static void scenario_many_root_level_children(void) {
    SimpleSet *s = set_create();
    void *ptrs[12];
    for (int i = 0; i <= 9; i++)
        ptrs[i] = (void *)(uintptr_t)i;
    ptrs[10] = (void *)(uintptr_t)0xA;
    ptrs[11] = (void *)(uintptr_t)0xB;
    for (int i = 0; i < 12; i++)
        set_add(s, ptrs[i]);
    for (int i = 0; i < 12; i++) {
        if (set_contains(s, ptrs[i]) != 1)
            _exit(70 + i);
    }
    set_free(s);
    _exit(0);
}

/* Child: NULL is stored as a legitimate element and can be queried. */
static void scenario_null_pointer_element(void) {
    SimpleSet *s = set_create();
    set_add(s, NULL);
    if (set_contains(s, NULL) != 1)
        _exit(80);
    set_free(s);
    _exit(0);
}

/* Child: two pointers that share a long hex prefix but differ later (deep trie branch). */
static void scenario_common_hex_prefix(void) {
    SimpleSet *s = set_create();
    void *p1 = (void *)(uintptr_t)0xABCD1000ULL;
    void *p2 = (void *)(uintptr_t)0xABCD2000ULL;
    set_add(s, p1);
    set_add(s, p2);
    if (set_contains(s, p1) != 1)
        _exit(90);
    if (set_contains(s, p2) != 1)
        _exit(91);
    set_free(s);
    _exit(0);
}

/* Child: free after several constant "pointer" inserts (no heap allocs in set). */
static void scenario_set_free_populated(void) {
    SimpleSet *s = set_create();
    set_add(s, (void *)(uintptr_t)0x1000);
    set_add(s, (void *)(uintptr_t)0x2000);
    set_add(s, (void *)(uintptr_t)0x3000);
    set_free(s);
}

/* Child: free after duplicate insert of one malloc'd block (set must not double-free). */
static void scenario_set_free_after_duplicate_insert(void) {
    SimpleSet *s = set_create();
    void *p = malloc(4);
    if (p == NULL)
        _exit(100);
    set_add(s, p);
    set_add(s, p);
    set_free(s);
    free(p);
}

/* Child: add NULL then destroy the set (smoke test for NULL-as-key handling). */
static void scenario_set_add_null_element(void) {
    SimpleSet *s = set_create();
    set_add(s, NULL);
    set_free(s);
}

/* Child: contains(NULL) on a non-empty set must not crash. */
static void scenario_set_contains_null_element(void) {
    SimpleSet *s = set_create();
    (void)set_contains(s, NULL);
    set_free(s);
}

int main(void) {
    printf("\n------------------------\n");
    printf("Testing simpleset.c\n");
    printf("------------------------\n\n");

    int total_tests = 23;

    /* ------------------------------------------------------------------ */
    printf("> Test 1: Creating set\n");
    SimpleSet *s = set_create();
    if (s != NULL) {
        pass_inline();
        tests_passed++;
    } else {
        fail("set_create returned NULL");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 2: New set first array is allocated\n");
    if (s != NULL && s->first != NULL) {
        pass_inline();
        tests_passed++;
    } else {
        fail("new set first array is NULL");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 3: set_add on fresh set should not crash\n");
    if (exits_zero(scenario_set_add_on_fresh_set)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("set_add crashed on fresh set");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 4: set_add with NULL set should return -1\n");
    if (exits_zero(scenario_set_add_on_null_set)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("set_add with NULL set did not return -1");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 5: set_contains membership semantics after insertion\n");
    if (exits_code(scenario_membership_semantics, 0)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("inserted/non-inserted lookup semantics failed");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 6: set_contains on empty set should not crash\n");
    if (exits_zero(scenario_set_contains_on_empty_set)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("set_contains crashed on empty set");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 7: set_contains with NULL set should return -1\n");
    if (exits_zero(scenario_set_contains_on_null_set)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("set_contains with NULL set did not return -1");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 8: set_add supports multiple distinct elements\n");
    if (exits_zero(scenario_set_add_two_distinct_elements)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("set_add failed with two distinct elements");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 9: set_free handles NULL set\n");
    if (exits_zero(scenario_set_free_null)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("set_free(NULL) crashed");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 10: set_free handles empty set\n");
    if (exits_zero(scenario_set_free_empty)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("set_free(empty_set) crashed");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 11: single malloc'd pointer — add then contains\n");
    if (exits_code(scenario_single_malloc_add_contains, 0)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("malloc pointer not found after set_add");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 12: distinct heap pointer B not member after inserting A\n");
    if (exits_code(scenario_non_member_after_insert, 0)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("non-inserted pointer incorrectly reported as member");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 13: five distinct malloc'd pointers — all found\n");
    if (exits_code(scenario_five_distinct_all_found, 0)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("not all five inserted pointers found");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 14: non-member after multiple inserts\n");
    if (exits_code(scenario_non_member_after_many_inserts, 0)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("extra pointer incorrectly reported as member");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 15: two pointers with different leading hex digit — both found\n");
    if (exits_code(scenario_two_different_first_hex_digit_both_found, 0)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("first pointer lost or second not found (trie child count bug)");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 16: duplicate insert — still contains\n");
    if (exits_code(scenario_duplicate_insert_idempotent, 0)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("duplicate insert broke membership");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 17: twelve distinct first hex digits — all found (array cap stress)\n");
    if (exits_code(scenario_many_root_level_children, 0)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("overflow or lookup failed after 12 root children");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 18: NULL pointer as element — add and contains\n");
    if (exits_code(scenario_null_pointer_element, 0)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("NULL element not handled correctly");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 19: shared hex prefix — both pointers found\n");
    if (exits_code(scenario_common_hex_prefix, 0)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("common-prefix siblings not both found");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 20: set_free on populated set should not crash\n");
    if (exits_zero(scenario_set_free_populated)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("set_free(populated) crashed");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 21: set_free after duplicate insert should not crash\n");
    if (exits_zero(scenario_set_free_after_duplicate_insert)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("set_free after duplicate insert crashed");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 22: set_add with NULL element should not crash\n");
    if (exits_zero(scenario_set_add_null_element)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("set_add(NULL element) crashed");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    printf("> Test 23: set_contains with NULL element should not crash\n");
    if (exits_zero(scenario_set_contains_null_element)) {
        pass_inline();
        tests_passed++;
    } else {
        fail("set_contains(NULL element) crashed");
    }
    printf("\n");

    /* ------------------------------------------------------------------ */
    /* Cleanup */
    set_free(s);

    printf(">>> Tests passed: %d/%d\n", tests_passed, total_tests);
    return (tests_passed == total_tests) ? 0 : 1;
}
