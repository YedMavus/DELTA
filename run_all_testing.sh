#!/bin/bash

# Create outputs directory if it doesn't exist
mkdir -p /mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/DeFake/DeFake/outputs

# Generate log file with current date and time
LOG_FILE="/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/DeFake/DeFake/outputs/evaluation_$(date '+%Y%m%d_%H%M%S').txt"

# Create log file and add header
echo "FatFormer Evaluation Results - $(date)" > "$LOG_FILE"
echo "=================================================" >> "$LOG_FILE"
echo "" >> "$LOG_FILE"

# Function to log and run evaluation
run_evaluation() {
    local dataset_name="$1"
    local real_path="$2"
    local fake_path="$3"
    
    echo "Running evaluation on: $dataset_name"
    echo "Dataset: $dataset_name" >> "$LOG_FILE"
    echo "Real Path: $real_path" >> "$LOG_FILE"
    echo "Fake Path: $fake_path" >> "$LOG_FILE"
    echo "Started at: $(date)" >> "$LOG_FILE"
    echo "----------------------------------------" >> "$LOG_FILE"
    
    # Run the evaluation and capture output
    python main.py \
        --real_path "$real_path" \
        --fake_path "$fake_path" \
        --eval \
        --batchsize 32 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
    
    echo "" >> "$LOG_FILE"
    echo "Completed at: $(date)" >> "$LOG_FILE"
    echo "=========================================" >> "$LOG_FILE"
    echo "" >> "$LOG_FILE"
}

# Dataset configurations - modify these paths as needed
# Format: run_evaluation "Dataset Name" "real_path" "fake_path"

# 1. CASIA
run_evaluation "CASIA" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/CASIA1/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/CASIA1/1_fake"

# 2. Columbia
run_evaluation "Columbia" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/Columbia/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/Columbia/1_fake"

# 3. Coverage
run_evaluation "Coverage" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/Coverage/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/Coverage/1_fake"

# 4. NIST16
run_evaluation "NIST16" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/NIST16/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/NIST16/1_fake"

# 5. DSO-1 Dataset
run_evaluation "DSO" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/DSO-1/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/DSO-1/1_fake"

# 6. CocoGlide
run_evaluation "CocoGlide" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/CocoGlide/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/CocoGlide/1_fake"

# 7. Magic_Brush
run_evaluation "Magic_Brush" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/Magic_Brush/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/Magic_Brush/1_fake"

# 8. Progan
run_evaluation "Progan" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/progan_merged/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/progan_merged/1_fake"

# 9. BigGAN
run_evaluation "biggan" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/biggan/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/biggan/1_fake"

# 10. gaugan
run_evaluation "gaugan" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/gaugan/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/gaugan/1_fake"

# 11. stargan
run_evaluation "stargan" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/stargan/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/stargan/1_fake"

# 12. deepfake
run_evaluation "deepfake" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/deepfake/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/deepfake/1_fake"

# 13. dalle
run_evaluation "dalle" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/diffusion_datasets/laion/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/diffusion_datasets/dalle/1_fake"

# 14. guided
run_evaluation "guided" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/diffusion_datasets/laion/0_real" \
    "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/diffusion_datasets/guided/1_fake"


# Final summary
echo "All evaluations completed!" | tee -a "$LOG_FILE"
echo "Results saved to: $LOG_FILE" | tee -a "$LOG_FILE"
echo "Total time: Started at script start, completed at $(date)" >> "$LOG_FILE"