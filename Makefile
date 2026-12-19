# libscantk: builds libscantk.a. A package that embeds the library (r-scan2,
# scantk) runs `make -C libscantk libscantk.a CC=... CFLAGS=... AR=... RANLIB=...`
# with its own compiler and flags (R passes R's, so the code is compiled
# exactly as R compiles package code); BLAS and LAPACK are linked by the
# program that uses the library.
CC      ?= cc
CFLAGS  ?= -O2 -fPIC
AR      ?= ar
RANLIB  ?= ranlib
CPPFLAGS ?=
CPPFLAGS_SK = -Iinclude -Isrc

SRC  = src/sk_util.c src/ab_fit.c src/abmodel_fit.c src/laplace.c src/infer_gp.c \
       src/mut_models.c src/cigar_scores.c
OBJ  = $(SRC:.c=.o)
HDR  = include/scantk/scantk.h src/sk_internal.h src/abkernel.h src/ab_kalman_pass.h src/laplace.h

all: libscantk.a

libscantk.a: $(OBJ)
	rm -f $@
	$(AR) rcs $@ $(OBJ)
	$(RANLIB) $@

src/%.o: src/%.c $(HDR)
	$(CC) $(CPPFLAGS_SK) $(CPPFLAGS) $(CFLAGS) -pthread -c $< -o $@

clean:
	rm -f $(OBJ) libscantk.a

.PHONY: all clean
