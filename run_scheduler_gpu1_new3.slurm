#!/bin/bash
#SBATCH --job-name=spliceai_torch_new1_job         # Job name
#SBATCH --output=./logs3/output_gpu3.log        # Output log file
#SBATCH --error=./logs3/error_gpu3.log          # Error log file
#SBATCH --partition=jklab-gpu-A6000         # Partition (queue) name
#SBATCH --nodelist=jklab-gpu1      # Specify the node to use
#SBATCH --cpus-per-task=4          # Number of CPU cores per task
#SBATCH --export=ALL

# Load necessary modules (optional, depends on your environment)

# Activate Conda environment
source /home/dwkim/anaconda3/etc/profile.d/conda.sh
/home/dwkim/anaconda3/bin/conda activate project

# Run the Python script
python /home/dwkim/projects/splice_torch/debug/spliceai-pytorch/spliceai_pytorch/train.py  --model 10k_drop --epochs 100 --train-h5 ./../../GTEx/dataset_train_all.h5  --test-h5 ./../../GTEx/dataset_test_0.h5 --output ./logs3/10k_3_drop_retry.pth
