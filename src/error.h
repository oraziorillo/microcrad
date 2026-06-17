#ifndef ERROR_H
#define ERROR_H

#include <stdio.h>

#define MC_LOG_ERR(msg) \
    fprintf(stderr, \
            "%s:%d:%s -- ERROR: " msg "\n", \
            __FILE__, __LINE__, __func__)

#define MC_LOG_ERR_FMT(fmt, ...) \
    fprintf(stderr, \
            "%s:%d:%s -- ERROR: " fmt "\n", \
            __FILE__, __LINE__, __func__, __VA_ARGS__)

/* Guard: if condition is true, log and jump to cleanup label */
#define MC_GUARD(cond, label, msg) \
    do { \
        if (cond) { \
            MC_LOG_ERR(msg); \
            goto label; \
        } \
    } while (0)

#define MC_GUARD_FMT(cond, label, fmt, ...) \
    do { \
        if (cond) { \
            MC_LOG_ERR_FMT(fmt, __VA_ARGS__); \
            goto label; \
        } \
    } while (0)

#endif
