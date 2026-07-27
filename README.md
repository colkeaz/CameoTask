# Composed Image Retrieval (CIR) Pipeline

This repository contains a complete, end-to-end PyTorch pipeline for training and evaluating lightweight Vision-Language architectures for Composed Image Retrieval (CIR). It relies on a local query schema and dynamically fetches product galleries from the Hugging Face `allietran/CAMEO` dataset.

## Architectures

This project implements three model tiers built from scratch without relying on pre-trained weights from Hugging Face or torchvision.

1. **BaselineModel**: `ResNet-18` (Mini variant) + `LSTM` Text Encoder + `Cross-Attention Fusion` (uses Image as Query, Text as Key/Value).
2. **IntermediateModel**: `MobileNetV3` (Inverted Residual blocks) + `GRU` + `Multi-Head Self-Attention` (Concatenates image and text sequence).
3. **AdvancedModel**: `Vision Transformer` (Patch Embeddings) + `Transformer Encoder` (Text) + `MLP Projection Fusion`.

## Project Structure

- `train_experiments.py`: Phase 1 script. Iteratively trains all three architectures, calculates metrics (nDCG@5, nDCG@10), and logs runs and artifacts to Weights & Biases (`wandb`).
- `analysis.ipynb`: Phase 2 notebook. Uses the W&B API to pull training metrics, visualize learning curves and performance comparisons via Seaborn, benchmark QPS (Queries Per Second) speed, and download the `best_model.pth`.
- `inference.py`: Phase 3 inference script. Loads the `best_model.pth`, pre-computes the embeddings of the entire HF product gallery using efficient batch processing, scores queries via vectorized Cosine Similarity (`torch.matmul`), and extracts the Top-10 matches into a submission-ready JSON.
- `dataset`: Script to test the Hugging Face dataset download logic locally.

## Setup Instructions

1. Ensure you have Python installed. You can set up a virtual environment (e.g. `.venv`).
2. Install the required dependencies:
   ```bash
   pip install torch torchvision datasets huggingface_hub pillow wandb pandas matplotlib seaborn jupyter numpy tqdm
   ```
3. Authenticate with Weights & Biases:
   ```bash
   wandb login
   ```
   *(You can obtain your API key from https://wandb.ai/authorize)*

## How to Run

### 1. Training
To train the models on your local `final_questions_CAMEO.json` queries:
```bash
python train_experiments.py
```
This will automatically save the best checkpoints to your local folder as well as your W&B cloud storage.

### 2. Analysis and Best Model Selection
Open Jupyter Notebook:
```bash
jupyter notebook analysis.ipynb
```
Run all cells. This notebook will pull the latest data from W&B, generate performance bar charts, compute inference speeds for the three architectures, and save the winning checkpoint locally as `best_model.pth`.

### 3. Competition Inference
Once `best_model.pth` is available, run:
```bash
python inference.py
```
This script will output `Fivepoint_CIR_Run1.json` which contains the final rankings formatted specifically for the competition submission.

## Changing Models / Customization

- **Swapping Architectures in Inference**: By default, `inference.py` attempts to automatically map the keys in `best_model.pth` to the right model class. If you wish to manually override this, change the instantiation in `inference.py` within `load_best_model()` to strictly initialize your desired class (e.g. `AdvancedModel(tokenizer.vocab_size)`).
- **Tweaking Hyperparameters**: Learning rates, batch sizes, and the temperature scaling for the `InfoNCELoss` can all be tweaked at the bottom of `train_experiments.py` within the `train_model()` function.
- **Model Capacity**: To increase model capacity, increase the `embed_dim` variable (default is 512) passed to the models, or add extra layers to the Transformer inside the `AdvancedModel`.
