#!/bin/bash
#SBATCH --job-name=asymmetric_noise_experiments
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=5-00:00:00
#SBATCH --array=0-10
#SBATCH --output logs/%x_%A_%a.txt # STDOUT

module load scicomp-python-env
srun $WRKDIR/activeclustering/bin/python3 experiments.py -t asymmetric -d $SLURM_ARRAY_TASK_ID -o results_asymmetric