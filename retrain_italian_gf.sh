#!/bin/bash

# Script to retrain the Italian Gluten-Free Persona

# Set environment variables
export BASE_MODEL="meta-llama/Llama-3.2-3B-Instruct"
export ADAPTER_PATH="models/llama3b_lambda_lora"
export DATA_DIR="data/dpo_training_data"
export OUTPUT_DIR="models/dpo_personas"
export PERSONA="persona_c_italian_gf"

# Check for API Key (Only needed if NOT using feedback file)
if [ -z "$FEEDBACK_FILE" ] && [ -z "$GROQ_API_KEY" ]; then
    echo "Error: GROQ_API_KEY is not set (Required for synthetic generation)."
    echo "Please export it: export GROQ_API_KEY='your_key'"
    exit 1
fi

# Check for SFT Model
if [ ! -d "$ADAPTER_PATH" ]; then
    echo "Error: SFT model not found at $ADAPTER_PATH"
    echo "Please download it and extract it to models/llama3b_lambda_lora"
    exit 1
fi

echo "=========================================="
echo "Retraining Persona: $PERSONA"
echo "=========================================="

if [ "$1" == "--dry-run" ]; then
    echo "🚧 DRY RUN MODE: Skipping actual execution 🚧"
    DRY_RUN=true
fi

# 1. Generate Variants
if [ -n "$FEEDBACK_FILE" ]; then
    echo "Step 1: Using Feedback Data from $FEEDBACK_FILE..."
    
    # Define output path for DPO pairs
    DPO_PAIRS_FILE="${DATA_DIR}/${PERSONA}_dpo_train.jsonl"
    mkdir -p $DATA_DIR
    
    echo "Generating 'Rejected' variants using current model..."
    if [ "$DRY_RUN" = true ]; then
        echo "[DRY RUN] Would run: python generate_rejected.py --input_file $FEEDBACK_FILE --output_file $DPO_PAIRS_FILE --adapter ../../$ADAPTER_PATH"
        # Create dummy file for dry run flow
        touch $DPO_PAIRS_FILE
    else
        cd data_pipeline/05_dpo_training
        python generate_rejected.py \
            --input_file $FEEDBACK_FILE \
            --output_file ../../$DPO_PAIRS_FILE \
            --adapter ../../$ADAPTER_PATH
            
        if [ $? -ne 0 ]; then echo "Failed to generate rejected variants"; exit 1; fi
        
        # Skip steps 2 (Groq) and 3 (Format) as generate_rejected.py produces ready-to-train format
        echo "✅ Data prepared. Skipping Groq evaluation (No-Judge Mode)."
        
        # Go directly to training
        echo "Step 4: Training DPO Model..."
        python train_dpo.py \
            --persona $PERSONA \
            --base_model $BASE_MODEL \
            --adapter ../../$ADAPTER_PATH \
            --data_dir ../../$DATA_DIR \
            --output_dir ../../$OUTPUT_DIR

        if [ $? -eq 0 ]; then
            echo "✅ Retraining Complete! Model saved to $OUTPUT_DIR/${PERSONA}_v1.0"
            exit 0
        else
            echo "❌ Training Failed"
            exit 1
        fi
    fi
else
    echo "Step 1: Generating Synthetic Variants..."
    if [ "$DRY_RUN" = true ]; then
        echo "[DRY RUN] Would run: python generate_variants.py --count 500 --persona $PERSONA --adapter ../../$ADAPTER_PATH"
    else
        cd data_pipeline/05_dpo_training
        python generate_variants.py --count 500 --persona $PERSONA --adapter ../../$ADAPTER_PATH
    fi
fi
if [ "$DRY_RUN" != true ] && [ $? -ne 0 ]; then echo "Failed to generate variants"; exit 1; fi

# 2. Choose Preferences
echo "Step 2: Choosing Preferences with Groq..."
if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] Would run: python groq_choose_preference.py --persona $PERSONA"
else
    python groq_choose_preference.py --persona $PERSONA
    if [ $? -ne 0 ]; then echo "Failed to choose preferences"; exit 1; fi
fi

# 3. Format Data
echo "Step 3: Formatting Data..."
if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] Would run: python format_for_dpo_chatml.py"
else
    python format_for_dpo_chatml.py
    if [ $? -ne 0 ]; then echo "Failed to format data"; exit 1; fi
fi

# 4. Train Model
echo "Step 4: Training DPO Model..."
if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] Would run: python train_dpo.py --persona $PERSONA ..."
else
    python train_dpo.py \
        --persona $PERSONA \
        --base_model $BASE_MODEL \
        --adapter ../../$ADAPTER_PATH \
        --data_dir ../../$DATA_DIR \
        --output_dir ../../$OUTPUT_DIR

    if [ $? -eq 0 ]; then
        echo "✅ Retraining Complete! Model saved to $OUTPUT_DIR/${PERSONA}_v1.0"
    else
        echo "❌ Training Failed"
        exit 1
    fi
fi
