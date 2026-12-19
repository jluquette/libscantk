/* libscantk: printing, errors and R's NA. */
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sk_internal.h"

static void print_stdout(const char *msg)
{
    fputs(msg, stdout);
}

static sk_print_fn printer = print_stdout;

void sk_set_print(sk_print_fn fn)
{
    printer = fn != NULL ? fn : print_stdout;
}

void sk_printf(const char *fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    printer(buf);
}

int sk_fail(sk_err *err, int code, const char *fmt, ...)
{
    if (err != NULL) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err->msg, sizeof err->msg, fmt, ap);
        va_end(ap);
        err->code = code;
    }
    return code;
}

/* R's NA_real_: the NaN whose low word is 1954 (R's arithmetic.c, R_ValueOfNA). */
double sk_na_real(void)
{
    const uint64_t bits = ((uint64_t) 0x7FF00000u << 32) | 1954u;
    double x;
    memcpy(&x, &bits, sizeof x);
    return x;
}
