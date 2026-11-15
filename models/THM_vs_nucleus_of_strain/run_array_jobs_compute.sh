#!/bin/bash
#SBATCH --partition=compute-p2
#SBATCH --job-name=thme
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --time=1:30:00
#SBATCH --mem-per-cpu=3G
#SBATCH --account=research-ceg-gse
#SBATCH --output=out/array_%A_%a.out
#SBATCH --error=err/array_%A_%a.err

set -euo pipefail

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

/home/ychen62/miniforge/envs/darts_mech/bin/python /scratch/ychen62/Repository/open-darts/models/THM_vs_nucleus_of_strain/main.py \
    --samples /scratch/ychen62/Repository/open-darts/models/THM_vs_nucleus_of_strain/lhs_samples/lhs_parameter_samples_repaired.csv \
    --simulation-id "$SLURM_ARRAY_TASK_ID"