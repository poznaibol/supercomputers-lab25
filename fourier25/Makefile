CC = gcc
MPICC = mpicc
CFLAGS = -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wpedantic
.PHONY: all test clean
all: bin/pthreads bin/openmp bin/mpi

bin:
	mkdir -p $@

bin/pthreads: src/pthreads.c src/threads.c src/dft.h | bin
	$(CC) $(CFLAGS) -DIMPL='"pthreads"' -pthread $(filter %.c,$^) -lm -o $@

bin/openmp: src/openmp.c src/threads.c src/dft.h | bin
	$(CC) $(CFLAGS) -DIMPL='"openmp"' -fopenmp $(filter %.c,$^) -lm -o $@

bin/mpi: src/mpi.c src/dft.h | bin
	$(MPICC) $(CFLAGS) $< -lm -o $@

test: all
	python3 tests/check.py

clean:
	rm -f bin/pthreads bin/openmp bin/mpi
