#!/usr/bin/env bash
set -euo pipefail

MODELS=("patchtst" "timesnet" "xlstm_mixer" "itransformer" "nbeats")
LOSSES=("tildeq_loss" "mse")
SETTINGS=("multivariate")
TRAINING=("normal")
HORIZONS=("7" "15" "30" "60" "120")

DATA_DIR="data/pchip_better_impute"
OUT_DIR="results/sweep_pchip"

declare -A CONFIG_PATHS

CONFIG_PATHS["patchtst_normal"]="configs/patchtst_config.yaml"
CONFIG_PATHS["itransformer_normal"]="configs/itransformer_config.yaml"
CONFIG_PATHS["nbeats_normal"]="configs/nbeats_config.yaml"
CONFIG_PATHS["timesnet_normal"]="configs/timesnet_config.yaml"
CONFIG_PATHS["xlstm_mixer_normal"]="configs/xlstm_mixer_config.yaml"
CONFIG_PATHS["dlinear_normal"]="configs/dlinear_config.yaml"
CONFIG_PATHS["lstm_normal"]="configs/lstm_config.yaml"
CONFIG_PATHS["sliding_h7"]="configs/config_best_h7_flat.yaml"
CONFIG_PATHS["sliding_h15"]="configs/config_best_h15_flat.yaml"
CONFIG_PATHS["sliding_h30"]="configs/config_best_h30_flat.yaml"
CONFIG_PATHS["sliding_h60"]="configs/config_best_h60_flat.yaml"
CONFIG_PATHS["sliding_h120"]="configs/config_best_h120_flat.yaml"

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --models) IFS=',' read -r -a MODELS <<< "$2"; shift 2 ;;
    --losses) IFS=',' read -r -a LOSSES <<< "$2"; shift 2 ;;
    --settings) IFS=',' read -r -a SETTINGS <<< "$2"; shift 2 ;;
    --training) IFS=',' read -r -a TRAINING <<< "$2"; shift 2 ;;
    --horizons) IFS=',' read -r -a HORIZONS <<< "$2"; shift 2 ;;
    --*-config) 
      # e.g., --patchtst-config path/to/patchtst.yaml
      model_name=$(echo "$1" | sed 's/^--//' | sed 's/-config$//')
      CONFIG_PATHS["$model_name"]="$2"
      shift 2
      ;;
    --*-config-sliding) 
      model_name=$(echo "$1" | sed 's/^--//' | sed 's/-config-sliding$//')
      CONFIG_PATHS["${model_name}_sliding"]="$2"
      shift 2
      ;;
    --*-config-normal) 
      model_name=$(echo "$1" | sed 's/^--//' | sed 's/-config-normal$//')
      CONFIG_PATHS["${model_name}_normal"]="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

mkdir -p "$OUT_DIR"
> tasks.txt

# Find all CSVs, crop folder by crop folder (skip cached processed/ subdirs)
mapfile -t CSV_FILES < <(find "$DATA_DIR" -type f -name "*.csv" -not -path "*/processed/*" | sort)
echo "Found ${#CSV_FILES[@]} CSV files under $DATA_DIR"
for DATA_PATH in "${CSV_FILES[@]}"; do
    # Extract the crop name (parent folder) and the dataset filename
    crop_dir=$(basename $(dirname "$DATA_PATH"))
    filename=$(basename "$DATA_PATH" .csv)
    
    # one processed dir per file so cached tensors never collide
    PROCESSED_DIR="data/processed/${crop_dir}/${filename}"
    mkdir -p "$PROCESSED_DIR"
    
    echo "====================================================="
    echo "Starting sweep for crop: $crop_dir, dataset: $filename"
    echo "====================================================="

    for setting in "${SETTINGS[@]}"; do
        for model in "${MODELS[@]}"; do
            for loss in "${LOSSES[@]}"; do
                for training in "${TRAINING[@]}"; do
                    for horizon in "${HORIZONS[@]}"; do
                    
                        # Determine config path for this model and training mode
                        CURRENT_CONFIG=""
                        
                        if [[ "$training" == "sliding" ]]; then
                            if [[ -v CONFIG_PATHS["sliding_h${horizon}"] ]]; then
                                CURRENT_CONFIG="${CONFIG_PATHS["sliding_h${horizon}"]}"
                            elif [[ -v CONFIG_PATHS["patchtst_sliding"] ]]; then
                                CURRENT_CONFIG="${CONFIG_PATHS["patchtst_sliding"]}"
                            fi
                        else
                            if [[ -v CONFIG_PATHS["${model}_normal"] ]]; then
                                CURRENT_CONFIG="${CONFIG_PATHS["${model}_normal"]}"
                            elif [[ -v CONFIG_PATHS["$model"] ]]; then
                                CURRENT_CONFIG="${CONFIG_PATHS[$model]}"
                            fi
                        fi
                        
                        
                        run_dir="$OUT_DIR/${crop_dir}/${filename}_original/${model}/${training}/h${horizon}/${setting}_${loss}"
                        
                        # Skip if this specific run is already completed
                        if [ -f "$run_dir/results.csv" ]; then
                            echo "Skipping $crop_dir/$filename - $model - $training - h$horizon (already done)"
                            continue
                        fi
                        
                        mkdir -p "$run_dir"

                        cmd=(python3 run.py \
                            --data_path "$DATA_PATH" \
                            --processed_dir "$PROCESSED_DIR/$training" \
                            --output_dir "$run_dir" \
                            --setting "$setting" \
                            --model "$model" \
                            --loss "$loss" \
                            --training_method "$training" \
                            --pred_len "$horizon") \

                        if [ -n "$CURRENT_CONFIG" ]; then
                            cmd+=(--config "$CURRENT_CONFIG")
                        fi
                        
                        printf '%q ' "${cmd[@]}" >> tasks.txt
                        echo >> tasks.txt
                        
                    done
                done
            done
        done
    done
done

echo "Done building tasks.txt! Launching parallel runner..."
python3 scripts/parallel_runner.py tasks.txt

echo "Generating Sweep Summary..."
python3 scripts/summarize_results.py "$OUT_DIR"
