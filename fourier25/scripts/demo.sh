#!/bin/bash
set -e
echo "Slurm job $SLURM_JOB_ID  partition=$SLURM_JOB_PARTITION  node=$(hostname)"
make -B
python3 scripts/signal_demo.py
bin/pthreads 4 signal.txt pth.txt
mpirun -np 4 bin/mpi signal.txt mpi.txt
mpirun -np 4 python3 src/mpi.py signal.txt py.txt
bin/openmp 4 signal.txt omp.txt
python3 scripts/signal_demo.py pth.txt mpi.txt py.txt omp.txt
python3 scripts/bench_demo.py
