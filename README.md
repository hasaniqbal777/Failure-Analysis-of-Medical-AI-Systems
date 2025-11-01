# CV8502 — Failure Analysis of DenseNet121 on ChestX-ray14

This repository contains a complete implementation for failure analysis of medical AI systems, specifically focused on DenseNet121 trained on the ChestX-ray14 dataset.

## Repository Structure

```
.
├── src/                      # Core implementation
│   ├── config.py            # Configuration dataclass
│   ├── data.py              # Dataset and data loading
│   ├── model.py             # Model architecture
│   ├── train.py             # Training script
│   ├── eval.py              # Evaluation utilities
│   ├── calibrate.py         # Calibration metrics (ECE, Brier, Temperature Scaling)
│   ├── uncertainty.py       # Uncertainty estimation (MC-Dropout, TTA)
│   ├── metrics.py           # Performance metrics
│   ├── plots.py             # Visualization utilities
│   ├── corruptions.py       # Image corruption functions
│   └── utils.py             # Helper functions (saliency, case selection)
├── notebooks/               # Jupyter notebooks
│   ├── train.ipynb         # Training notebook
│   └── evaluate.ipynb      # Evaluation & failure analysis notebook
├── models/                  # Saved model checkpoints
├── outputs/                 # Evaluation results and cached inference
├── data/                    # Dataset directory (not included)
└── requirements.txt         # Python dependencies
```

## What You Need

1. **ChestX-ray14 Dataset**:
   - 112,120 frontal-view chest X-ray images (PNG format)
   - Download from: https://nihcc.app.box.com/v/ChestXray-NIHCC
   - Metadata CSV: `Data_Entry_2017.csv`
   - 14 disease labels: Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Emphysema, Fibrosis, Hernia, Infiltration, Mass, Nodule, Pleural_Thickening, Pneumonia, Pneumothorax

2. **Python Environment**:
   - Python 3.13+
   - PyTorch 2.0+ with CUDA/MPS support
   - See `requirements.txt` for complete dependencies

3. **Hardware**:
   - GPU recommended (CUDA or Apple MPS)
   - Minimum 16GB RAM
   - ~50GB disk space for dataset + models

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/hasaniqbal777/Failure-Analysis-of-Medical-AI-Systems.git
cd Failure-Analysis-of-Medical-AI-Systems
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download ChestX-ray14 Dataset

```bash
# Download from NIH website and extract to data/Chest14/
# Expected structure:
# data/Chest14/
#   ├── Data_Entry_2017.csv
#   ├── images_001/images/
#   ├── images_002/images/
#   ├── ...
#   └── images_012/images/
```

## Training

### Option 1: Using Jupyter Notebook (Recommended)

```bash
jupyter notebook notebooks/train.ipynb
```

Edit the configuration cell and run all cells sequentially.

### Option 2: Using Python Script

```bash
python src/train.py
```

**Training Configuration** (from `src/train.py`):
- **Model**: DenseNet121 (pretrained on ImageNet)
- **Batch size**: 16
- **Learning rate**: 0.001
- **Optimizer**: Adam (weight_decay=1e-5)
- **Scheduler**: ReduceLROnPlateau
- **Epochs**: 20 (with early stopping, patience=5)
- **Loss**: Binary Cross-Entropy with Logits
- **Image size**: 224×224
- **Seed**: 42
- **Training time**: ~45-60 minutes per epoch on M1 Pro / RTX 3090

## Evaluation & Failure Analysis

### Using Jupyter Notebook

```bash
jupyter notebook notebooks/evaluate.ipynb
```

The evaluation notebook performs:

1. **Baseline Evaluation**
   - Clean test set metrics (AUROC, AUPRC, F1, Precision, Recall)
   - Per-class and macro-averaged metrics
   - Threshold tuning on validation set

2. **Stress Tests**
   - **Corruptions**: Gaussian noise, JPEG artifacts, brightness/contrast (3 severity levels)
   - **Domain shift**: PA vs AP view analysis
   - **Subgroup slices**: Single vs multi-pathology cases

3. **Calibration & Uncertainty**
   - Expected Calibration Error (ECE)
   - Brier score
   - Reliability diagrams (before/after temperature scaling)
   - Risk-coverage curves (selective prediction)
   - MC-Dropout uncertainty estimation

4. **Mitigations**
   - Temperature scaling for calibration
   - Threshold tuning for worst slices
   - Test-time augmentation (TTA)
   - Uncertainty-based deferral

5. **Case Studies**
   - Top false positives and false negatives
   - Saliency map visualization
   - Metadata analysis

## Configuration

Edit `src/config.py` or the notebook configuration cells:

```python
cfg = Config(
    data_dir="/path/to/data/Chest14",
    csv_path="/path/to/data/Chest14/Data_Entry_2017.csv",
    checkpoint_path="models/densenet121.pth",
    target_classes=CHEST_XRAY14_CLASSES,  # All 14 classes
    primary_label="Pneumonia",            # For detailed analysis
    img_size=224,
    batch_size=32,
    num_workers=8,
    seed=1337
)
```

## Reproducibility

### Hardware & Environment
- **Device**: Apple M1/M2 (MPS) or NVIDIA GPU (CUDA)
- **OS**: macOS or Linux
- **Python**: 3.8+
- **PyTorch**: 2.0+ with MPS/CUDA backend

### Training Details
- **Model**: DenseNet121 (ImageNet pretrained)
- **Dataset**: 112,120 ChestX-ray14 images
- **Classes**: 14 thoracic diseases
- **Image size**: 224×224 pixels
- **Normalization**: ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- **Data split**: Patient-level split (Train: 93%, Val: 5%, Test: 2%)
- **Batch size**: 16 (training), 32 (evaluation)
- **Optimizer**: Adam (lr=0.001, weight_decay=1e-5)
- **Epochs**: 20 with early stopping

### Evaluation Configuration
- **Calibration bins**: 15
- **Risk-coverage points**: 21
- **MC-Dropout passes**: 10
- **TTA passes**: 8

### Random Seeds
All experiments use fixed seeds for reproducibility:
- **Global seed**: 1337 (evaluation), 42 (training)
- PyTorch: `torch.manual_seed(seed)`
- NumPy: `np.random.seed(seed)`
- Python: `random.seed(seed)`
- CUDA: `torch.cuda.manual_seed_all(seed)`

### Expected Results
With the provided configuration, you should achieve:
- **Test MACRO AUROC**: ~0.819
- **Pneumonia AUROC**: ~0.768
- **ECE (before temperature scaling)**: ~0.03-0.05
- **ECE (after temperature scaling)**: <0.02

*Note: Minor variations (±0.01) may occur due to hardware differences and non-deterministic PyTorch operations.*

## Key Dependencies

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
tqdm>=4.65.0
Pillow>=10.0.0
jupyter>=1.0.0
```

See `requirements.txt` for the complete list.

## Bonus: CLI Runner

For quick baseline evaluation without opening Jupyter notebooks, use the command-line interface:

```bash
python -m src.cli_runner \
  --data-dir data/Chest14/images_001/images \
  --csv data/Chest14/Data_Entry_2017.csv \
  --checkpoint models/densenet121.pth \
  --primary Pneumonia \
  --targets Pneumonia Effusion Atelectasis Cardiomegaly \
  --out outputs/cli_report.json
```

**CLI Arguments**:
- `--data-dir`: Path to ChestX-ray14 images directory
- `--csv`: Path to `Data_Entry_2017.csv` metadata file
- `--checkpoint`: Path to trained model weights (`.pth` or `.pt`)
- `--primary`: Primary disease label for focused analysis (default: `Pneumonia`)
- `--targets`: Space-separated list of target classes to evaluate
- `--out`: Output JSON file path for results

**Output**: The CLI generates a JSON report with clean test set metrics (AUROC, AUPRC, F1, Precision, Recall) for all specified target classes. This is useful for quick validation without running the full failure analysis pipeline.

## Outputs

All evaluation results are saved to `outputs/`:
- `logits_val.npy`, `labels_val.npy`: Cached validation set predictions
- `logits_test.npy`, `labels_test.npy`: Cached test set predictions
- `corruptions_summary.csv`: Performance under corruptions
- `domain_shift_view.csv`: PA vs AP view comparison
- `cli_report.json`: CLI runner output (if used)
- Reliability diagrams and risk-coverage plots (displayed in notebook)

## Citation

If you use this code, please cite:

```bibtex
@misc{chestxray14-failure-analysis,
  author = {Hasan Iqbal},
  title = {Failure Analysis of Medical AI Systems: DenseNet121 on ChestX-ray14},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/hasaniqbal777/Failure-Analysis-of-Medical-AI-Systems}
}
```

Original ChestX-ray14 dataset:
```bibtex
@inproceedings{wang2017chestx,
  title={Chestx-ray8: Hospital-scale chest x-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases},
  author={Wang, Xiaosong and Peng, Yifan and Lu, Le and Lu, Zhiyong and Bagheri, Mohammadhadi and Summers, Ronald M},
  booktitle={Proceedings of the IEEE conference on computer vision and pattern recognition},
  pages={2097--2106},
  year={2017}
}
```

## License

MIT License - see LICENSE file for details.

## Contact

For questions or issues, please open an issue on GitHub or contact: hasaniqbal777@gmail.com
