# SimCLR Audio Analysis & Gen AI Classification

This project implements a self-supervised learning pipeline using **SimCLR (Simple Framework for Contrastive Learning of Visual Representations)** adapted for audio. It is designed to analyze music genres, perform retrieval, and evaluate procedurally generated audio quality.

## Project Overview

The system uses a Deep Convolutional Neural Network (CNN) trained on Mel Spectrograms to learn robust audio embeddings without labels. These embeddings are then used for:
1.  **Genre Classification**: Predicting genres for new tracks.
2.  **Audio Retrieval**: Finding similar tracks in the dataset.
3.  **Gen AI Evaluation**: analyzing the "cleanliness" and genre alignment of generated audio samples.

## Key Output Files

After running the analysis pipeline, the following output files are generated in the root directory:

### 1. Analysis Results (`gen_ai_output.csv`)
Contains the analysis metrics for the Gen AI audio inputs.
- **Columns**: `file`, `clean_file`, `genre_orig` (Original Prediction), `score_orig` (Confidence), `genre_clean` (After Denoising), `freq_delta` (Frequency Shift), etc.
- **Purpose**: Use this to quickly verify how well the model perceives your generated audio compared to real music.

### 2. Reference Database (`reference_database.csv`)
Contains the metadata for the training dataset (FMA Small).
- **Columns**: `file` (Filename), `genre` (Ground Truth Genre).
- **Purpose**: Provides a complete list of valid files and their labels used for the nearest-neighbor classification.

### 3. Output Manifest (`output_manifest.csv`)
A list of functional outputs and assets used by the system.

### 4. Consolidated Outputs (`outputs.csv`)
A single file containing ALL outputs from the system (Gen AI results, reference database, and manifest).
- **Column**: `source_file` indicates the origin (e.g., `gen_ai_results`, `reference_database`).
- **Note**: Rows have empty cells for columns not relevant to their source.

## How to Run

### Jupyter Notebook
The main entry point for this project is the Jupyter Notebook:
> **`code/SimCLR_Audio_Analysis.ipynb`**

1.  Open this notebook in Jupyter-Lab or VS Code.
2.  Run all cells to execute the full pipeline:
    -   Configuration & Data Loading
    -   Model Definition & Training (Optional)
    -   Evaluation & Embeddings Generation
    -   Gen AI Analysis & Denoising
    -   CSV Export

### Scripts
You can also run individual components from the `code/` directory:
- `python code/process_gen_ai.py`: Process Gen AI inputs and generate `gen_ai_output.csv`.
- `python code/export_db.py`: Export the reference database to `reference_database.csv`.

## Directory Structure
- `code/`: Source code (`model.py`, `train_simclr.py`, `process_gen_ai.py`, etc.)
- `gen_ai_input/`: Directory for your generated `.wav` files.
- `data/`: Raw FMA dataset (MP3s).
- `checkpoints/`: Saved model weights.

---
*Based on the FMA Dataset.*
