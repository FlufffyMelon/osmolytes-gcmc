#!/bin/bash
#SBATCH --job-name=muvt_dq
#SBATCH --partition=AMD7V12-V100-CCP
#SBATCH --nodelist=node211-27
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=120G
#SBATCH --gres=gpu:v100:1
#SBATCH --time=24:00:00
#SBATCH --output=muvt_prod/logs/%x_%j.out
#SBATCH --error=muvt_prod/logs/%x_%j.out
#
# muVT runs of a zwitterion with its diameter and pole charge set apart
# (configs_prod/*_muvt_dq.yaml), one process per line, all sharing one V100:
#
#   sbatch muvt_prod/run_dq.sh muvt_prod/runs_dq_hs.tsv
#
# Run list columns: kind (slit|bulk), sweep tag, d_z (nm), q_z (e), H, sigma,
# Cz, total steps. Otherwise as run_prod.sh: resume=auto, C = 0.01 M, mu_ex of
# the reservoir from Theory(d=d_z, q=q_z), the same for a slit and its bulk.
# Results go to $RES (default results_muvt_dq/), never to results_muvt/.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/osmolytes-gcmc}" || exit 1
LIST=${1:?run list}
PY=$PWD/.venv/bin/python
JOB=${SLURM_JOB_ID:-local}
C=0.01
RES=${RES:-results_muvt_dq}
L=muvt_prod/logs
export CUDA_HOME=/opt/modules/nvidia/cuda/12.9
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$HOME/bin/gcc-13.2.0/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p $L
echo "host $(hostname) gpus ${CUDA_VISIBLE_DEVICES:-none} list $LIST res $RES start $(date -Is)"

pids=(); names=()
while read -r kind tag d q H sg cz target; do
    [[ -z "$kind" || "$kind" == \#* ]] && continue
    read ms mz < <(cd muvt_prod && $PY -c "from theory import Theory; print(*Theory(d=$d, q=$q).mu_ex($C, $cz))" 2>/dev/null)
    if [ -z "$mz" ]; then echo "FAILED    mu_ex for d $d q $q Cz $cz" >&2; continue; fi
    # d_0p354_q_0: d to 3 decimals, q as %g, '.' -> 'p'
    dq=$(printf 'd_%.3f_q_%g' "$d" "$q"); dq=${dq//./p}
    if [ "$kind" = slit ]; then
        name=slit_${tag}_${dq}_H_${H}_sigma_${sg}_Cz_${cz}
        dir=$RES/$dq
        args="configs_prod/slit_muvt_dq.yaml H=$H sigma=$sg"
    else
        name=bulk_${dq}_C_${C}_Cz_${cz}
        dir=$RES/bulk
        args="configs_prod/bulk_muvt_dq.yaml"
    fi
    mkdir -p $dir
    if compgen -G "$dir/${name}_*" > /dev/null; then resume=auto; else resume=null; fi
    $PY mc_main.py $args d_z=$d q_z=$q C=$C Cz=$cz mu_ex_salt=$ms mu_ex_Z=$mz \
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
