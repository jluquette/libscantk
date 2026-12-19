# libscantk

The numerical core shared by [scantk](https://github.com/jluquette/scantk) and
the r-scan2 R package: the allele balance (AB) model (Kalman and tiled
likelihoods, gradient fitting, Laplace approximations, AB at candidate sites),
SCAN2's mutation models, and excess CIGAR scores.

Plain C99 with pthreads; no R, no htslib. BLAS and LAPACK are called through
their Fortran interfaces (`dpotrf_` and so on), so the program that links the
library chooses them: inside R they are R's own, and results match R bit for bit.

## Building

    make                    # libscantk.a
    cc -Iinclude prog.c libscantk.a -lblas -llapack -pthread    # Linux
    cc -Iinclude prog.c libscantk.a -framework Accelerate -pthread  # macOS

A project that embeds the library as a git submodule builds it with its own
compiler and flags:

    make -C libscantk libscantk.a CC=... CPPFLAGS=... CFLAGS=... AR=... RANLIB=...

r-scan2's `src/Makevars` does this with R's compiler and flags.

## API

`include/scantk/scantk.h`. Every function returns 0 or an error code, with the
message in an `sk_err`. Outputs go to buffers the caller allocates. Matrices
are column-major. Functions that take `nthreads` give the same results for any
number of threads.

## Origin

Moved from r-scan2's `src/` (December 2026). The arithmetic is unchanged; the
R glue (SEXP conversion, `R_alloc`, `Rf_error`) stayed in r-scan2's
`src/scantk_r.c`. R's `dbinom()` is GPL, so the mutation models take a
binomial density from the caller (r-scan2 passes R's).
