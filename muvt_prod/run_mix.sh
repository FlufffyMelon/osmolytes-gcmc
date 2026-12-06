#!/bin/bash
#SBATCH --job-name=muvt_mix
#SBATCH --partition=AMD7V12-V100-CCP
#SBATCH --nodelist=node211-27
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=26
#SBATCH --mem=160G
#SBATCH --gres=gpu:v100:1
#SBATCH --time=48:00:00
#SBATCH --output=muvt_prod/logs/%x_%j.out
#SBATCH --error=muvt_prod/logs/%x_%j.out
#
# A run_prod.sh list and a run_dq.sh list side by side on one V100:
#
#   sbatch muvt_prod/run_mix.sh muvt_prod/runs_e1.tsv muvt_prod/runs_dq_H1.tsv
#
# Each script keeps its own results directory (RES_PROD, default results_muvt;
# RES_DQ, default results_muvt_dq) and resume=auto, so resubmitting the same
# command continues every run to its total.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/osmolytes-gcmc}" || exit 1
RES=${RES_PROD:-results_muvt} bash muvt_prod/run_prod.sh "${1:?run_prod list}" & p1=$!
RES=${RES_DQ:-results_muvt_dq} bash muvt_prod/run_dq.sh "${2:?run_dq list}" & p2=$!
wait $p1; r1=$?
wait $p2; r2=$?
exit $((r1 | r2))
