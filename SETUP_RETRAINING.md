# Setup Guide for Retraining Italian Gluten-Free Model

To retrain the `persona_c_italian_gf` model (which currently has a low win rate), follow these steps.

## 1. Prerequisites

### Download SFT Model
The training script requires the base SFT model.
1.  Download `llama3b_lambda_lora.zip` from the [Google Drive link](https://drive.google.com/file/d/1gPWh_ap_OLzseJui477wcmtwjNVOa0XA/view?usp=drive_link) (from README).
2.  Extract it to `models/llama3b_lambda_lora`.
    ```bash
    mkdir -p models
    unzip llama3b_lambda_lora.zip -d models/
    ```

### Get Groq API Key
You need a Groq API key for the preference selection step.
1.  Get a free key at [console.groq.com](https://console.groq.com/keys).
2.  Export it:
    ```bash
    export GROQ_API_KEY="your_key_here"
    ```

## 2. Retraining Process

I have created a script `retrain_italian_gf.sh` that automates the process.

### Steps performed by the script:
1.  **Generate Variants**: Generates 500 recipe pairs using the SFT model.
2.  **Choose Preferences**: Uses Groq (Llama 3.3 70B) to choose the better variant based on the updated persona definition.
3.  **Format Data**: Converts the chosen pairs into DPO training format.
4.  **Train Model**: Fine-tunes the model using DPO.

### Run the script:
```bash
chmod +x retrain_italian_gf.sh
./retrain_italian_gf.sh
```

## 3. Changes Made
I have updated `data_pipeline/05_dpo_training/personas.yaml` to include "gluten-free pasta" as a preferred keyword for the Italian Gluten-Free persona. This should help the model generate more relevant recipes while still avoiding wheat pasta.
