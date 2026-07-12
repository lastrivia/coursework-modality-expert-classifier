## Reproduction

This folder contains a self-contained reproduction pipeline. Run commands from this directory.

### Files

- `llm/`: prompt, label semantics, saved LLM scores, and a small evaluator.
- `data/`: raw data copy, dataset builder, and processed parquet files.
- `vae/`: cross-modal VAE reconstruction code.
- `classifier.py`: final multimodal classifier.
- `fold_train.py`, `fold_align.py`: single-fold train and align stages.
- `train.py`: 5-fold reproduction entry point.
- `results/`: reproduced outputs.

### Setup

Install Python dependencies:

```powershell
pip install -r requirements.txt
```

The original reproduction used Python 3.13.1 and PyTorch 2.8.0 with CUDA 12.9.

### LLM Scores

LLM API call pipeline is not performed in reproduction since they have external cost. The reproduction uses the saved outputs in `llm/results/`.

The prompt and AI-generated label definitions (from sample raw texts) are:

```powershell
llm/prompt.md
llm/semantics/label_*.yaml
```

To evaluate saved LLM scores on labeled splits:

```powershell
python .\llm\eval.py --model deepseek-v4-pro --set train
python .\llm\eval.py --model mimo-v2.5 --set val
```

### Dataset

Build the base 5-fold dataset without VAE reconstruction:

```powershell
python .\data\build.py
```

Train VAE reconstructions:

```powershell
python .\vae\train.py
```

Rebuild the final dataset with VAE features:

```powershell
python .\data\build.py --vae-dir .\vae\results
```

You can also build an ablation dataset by zeroing selected modalities to reproduce the ablation experiment results:

```powershell
python .\data\build.py --vae-dir .\vae\results --ablation image+llm
```

This writes parquet files to `data/processed/`.

### Classifier

Run the full 5-fold train + align pipeline:

```powershell
python .\train.py
```

Use more workers if VRAM allows:

```powershell
python .\train.py --workers 5
```

Outputs are written to `results/`:

- `0/` ... `4/`: fold training outputs.
- `0-align/` ... `4-align/`: aligned fold outputs.
- `summary.csv`: train-stage validation summary.
- `align_summary.csv`: align-stage validation summary.
- `ensemble/submission.csv`: 5-fold ensemble submission.
- `ensemble-auto/submission.csv`: 5-fold ensemble with validation-tuned thresholds.

### Expected Check

The reproduced `ensemble-auto/submission.csv` should match the final submitted result.

### Cleanup

Remove generated outputs and caches:

```powershell
python .\clear.py
```
