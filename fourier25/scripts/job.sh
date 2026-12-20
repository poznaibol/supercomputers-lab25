#!/bin/bash
#SBATCH --partition=cascade
#SBATCH --time=00:20:00
#SBATCH --output=results/%x-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
set -u
out="results/$SLURM_JOB_ID"
mkdir -p "$out"
echo "Slurm $SLURM_JOB_ID / $SLURM_JOB_PARTITION / $SLURM_JOB_NODELIST"
date -Is
taskset -cp $$
lscpu | grep -Ei "model name|^CPU\(s\)|socket|thread|core"
gcc --version | head -1
mpirun --version | head -1
python3 -c 'import sys,numpy,mpi4py; print(sys.version.split()[0],numpy.__version__,mpi4py.__version__)'
case "$1" in
    test)
        python3 tests/check.py | tee "$out/tests.txt"
        ;;
    demo)
        python3 scripts/record.py "$out/demo.cast"
        cp signal.txt pth.txt omp.txt mpi.txt py.txt "$out/"
        ;;
    threads|mpi_c|mpi_py)
        python3 scripts/input.py "$out" "${N:-20000}"
        (cd "$out" && sha256sum input.txt ref.txt > inputs.sha256)
        args=(--bench "$out/input.txt" "$out/ref.txt")
        if [[ "$1" == threads ]]; then
            export OMP_PLACES=cores OMP_PROC_BIND=close
            # Берём по одному логическому CPU на физическое ядро.
            mapfile -t cpus < <(lscpu -p=CPU,CORE,SOCKET | awk -F, '!/^#/ && !used[$3,$2]++ {print $1}')
            [[ ${#cpus[@]} -ge 48 ]] || exit 1
            for impl in pthreads openmp; do
                for ((p=1;p<=48;p++)); do
                    mask=$(IFS=,; echo "${cpus[*]:0:p}")
                    echo "$impl $p $mask" >> "$out/cores.log"
                    taskset -c "$mask" bin/"$impl" "$p" "${args[@]}" >> "$out/data.csv" 2>> "$out/check.log"
                done
            done
        else
            if [[ "$1" == mpi_c ]]; then cmd=(bin/mpi); else cmd=(python3 src/mpi.py); fi
            for ((p=1;p<=112;p++)); do
                $MPIEXEC -np "$p" "${cmd[@]}" "${args[@]}" >> "$out/data.csv" 2>> "$out/check.log"
            done
        fi
        wc -l "$out/data.csv"
        ;;
    *) echo "Unknown mode" >&2; exit 2 ;;
esac
date -Is
echo "PASS $1"
