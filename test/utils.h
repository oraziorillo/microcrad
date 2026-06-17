#ifndef UTILS_H
#define UTILS_H

#include <stdio.h>

#define fail_inline() printf("\033[31mFAIL\033[0m\n")
#define pass_inline() printf("\033[32mPASS\033[0m\n")
#define fail(msg) printf("\033[31mFAIL\033[0m: %s\n", msg)
#define pass(msg) printf("\033[32mPASS\033[0m: %s\n", msg)

#endif
