# CV8502 — Failure Analysis of DenseNet121 on ChestX-ray14

This package contains a complete Jupyter Notebook and supporting code to run the failure analysis assignment.

## What you need
1. ChestX-ray14 dataset folder (`images/` with 112,120 PNG/JPG files).
2. The metadata CSV: `Data_Entry_2017.csv` (standard NIH release).
   - Optional: `train_val_list.txt` and `test_list.txt` for the official split.
3. A pretrained DenseNet121 checkpoint (`.pth` or `.pt`) trained on your chosen label subset.

## How to use
1. Create a Python environment and install requirements:

```bash
pip install -r requirements.txt
```

2. Open the notebook:

```bash
jupyter notebook CV8502_FA_DenseNet121_CXR14.ipynb
```

3. In the "Configuration" cell, set:
   - `DATA_DIR` (path to your ChestX-ray14 image folder)
   - `CSV_PATH` (path to Data_Entry_2017.csv)
   - `TRAIN_VAL_LIST` and `TEST_LIST` (optional, if present)
   - `CHECKPOINT_PATH` (path to your trained model weights)

4. Run cells in order. The notebook will:
   - Load your model
   - Run clean baseline evaluation
   - Run stress tests (corruptions, domain shift by view, subgroup slices)
   - Compute calibration & uncertainty (ECE, Brier, reliability diagram, MC-Dropout, risk–coverage)
   - Apply mitigations (temperature scaling, threshold tuning, selective referral, optional TTA)
   - Generate case studies (false positive & false negative) with saliency visualization
   - Save figures and tables under `outputs/`

## Bonus CLI
You can also run a quick failure sweep via the CLI:

```bash
python -m src.cli_runner --data-dir /path/to/images   --csv /path/to/Data_Entry_2017.csv   --checkpoint /path/to/model.pth   --primary Pneumonia   --targets Pneumonia Effusion Atelectasis Cardiomegaly   --out /tmp/cxr14_report.json
```

This will compute baseline metrics and a corruption sweep for your primary label, and save a JSON report.

## Reproducibility
- Seeds are fixed (but exact determinism may vary by GPU/CuDNN).
- All versions are logged in the notebook.
