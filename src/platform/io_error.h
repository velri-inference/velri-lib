#ifndef VELRI_IO_ERROR_H
#define VELRI_IO_ERROR_H

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>

/* Write a formatted error message into `err_msg` only if it is non-null, non-empty capacity,
 * and does not already hold an earlier error (first-error-wins semantics). */
static inline void velri_io_errf(char *err_msg, size_t err_cap, const char *fmt, ...) {
    if (!err_msg || err_cap == 0U || err_msg[0] != '\0') {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_msg, err_cap, fmt, ap);
    va_end(ap);
    err_msg[err_cap - 1U] = '\0';
}

#endif /* VELRI_IO_ERROR_H */
