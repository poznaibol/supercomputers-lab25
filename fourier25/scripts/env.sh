if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
module load python/3.10_conda compiler/gcc/11 mpi/openmpi/4.1.6/gcc/11 || return 1
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
# Для openib на узлах не хватает libosmcomp.so.3.
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp
export MPIEXEC="mpirun --bind-to core --map-by slot --rank-by slot"
