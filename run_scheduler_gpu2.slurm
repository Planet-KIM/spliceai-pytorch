#!/bin/bash
#SBATCH --job-name=spliceai_torch_gpu_job         # Job name
#SBATCH --output=./logs/output_re2.log        # Output log file
#SBATCH --error=./logs/error_re2.log          # Error log file
#SBATCH --partition=jklab-gpu            # Partition (queue) name
#SBATCH --nodelist=jklab-gpu2      # Specify the node to use
#SBATCH --cpus-per-task=4          # Number of CPU cores per task
#SBATCH --export=ALL

# Load necessary modules (optional, depends on your environment)

# Activate Conda environment

source /home/dwkim/anaconda3/etc/profile.d/conda.sh
/home/dwkim/anaconda3/bin/conda activate project

# Run the Python script
python /home/dwkim/projects/splice_torch/spliceai-pytorch/spliceai_pytorch/train.py --model re2 --epochs 15 --train-h5 ../GTEx/dataset_train_all.h5 --test-h5 ../GTEx/dataset_test_0.h5 --output ./torch_gtex_15_drop15_re2.h5
