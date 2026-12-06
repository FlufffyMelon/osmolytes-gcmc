#!/bin/bash
#SBATCH --job-name=muvt_prod
#SBATCH --partition=AMD7V12-V100-CCP
#SBATCH --nodelist=node211-27
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=120G
#SBATCH --gres=gpu:v100:1
#SBATCH --time=14:00:00
#SBATCH --output=muvt_prod/logs/%x_%j.out
#SBATCH --error=muvt_prod/logs/%x_%j.out
#
# muVT production, one process per line of a run list, all sharing one V100:
#
#   sbatch muvt_prod/run_prod.sh muvt_prod/runs_a.tsv
#
# Run list columns: kind (slit|bulk), sweep tag, pz, H, sigma, Cz, total steps.
# The same command starts a run or continues it to its total (resume=auto finds
# <results>/<name>_*), so a run cut by the time limit is extended by resubmitting.
# C = 0.01 M throughout; mu_ex of the reservoir from muvt_prod/theory.py, the
# same for a slit and its bulk, so Pi = P_zz(slit) - P(bulk) at equal mu.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/osmolytes-gcmc}" || exit 1
LIST=${1:?run list}
PY=$PWD/.venv/bin/python
JOB=${SLURM_JOB_ID:-local}
C=0.01
RES=${RES:-results_muvt}
L=muvt_prod/logs
export CUDA_HOME=/opt/modules/nvidia/cuda/12.9
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$HOME/bin/gcc-13.2.0/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p $L
echo "host $(hostname) gpus ${CUDA_VISIBLE_DEVICES:-none} list $LIST start $(date -Is)"

pids=(); names=()
while read -r kind tag pz H sg cz target; do
    [[ -z "$kind" || "$kind" == \#* ]] && continue
    read ms mz < <(cd muvt_prod && $PY -c "from theory import Theory; print(*Theory($pz).mu_ex($C, $cz))" 2>/dev/null)
    if [ "$kind" = slit ]; then
        name=slit_${tag}_pz_${pz/./p}_H_${H}_sigma_${sg}_Cz_${cz}
        dir=$RES/pz_${pz/./p}
        args="configs_prod/slit_muvt.yaml H=$H sigma=$sg"
    else
        name=bulk_pz_${pz/./p}_C_${C}_Cz_${cz}
        dir=$RES/bulk
        args="configs_prod/bulk_muvt.yaml"
    fi
    mkdir -p $dir
    if compgen -G "$dir/${name}_*" > /dev/null; then resume=auto; else resume=null; fi
    $PY mc_main.py $args pz=$pz C=$C Cz=$cz mu_ex_salt=$ms mu_ex_Z=$mz \
        sampler.max_displacement=0.5 logger.log_interval=500 logger.xyz_interval=20000 \
        simulation.target_steps=$target experiment.name=$name experiment.results_dir=$dir \
        experiment.resume=$resume > $L/${JOB}_$name.log 2>&1 &
    pids+=($!); names+=("$name")
    echo "launched  $name to $target steps (resume=$resume, mu_ex salt $ms Z $mz)"
done < "$LIST"

rc=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then echo "done      ${names[$i]}"
    else echo "FAILED    ${names[$i]}" >&2; rc=1; fi
done
echo "finished $(date -Is) exit=$rc"
exit $rc
