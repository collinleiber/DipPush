#!/bin/bash
#SBATCH --job-name=test_experiments
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=5-00:00:00
#SBATCH --output logs/%x_%A_%a.txt # STDOUT

module load scicomp-python-env
srun $WRKDIR/activeclustering/bin/python3 experiments.py -t asymmetric -d 0 -o results_test