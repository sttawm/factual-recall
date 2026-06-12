# Factual Recall: Embedding-Aware Loss on LAMA T-REx

Fine-tunes BERT-base on LAMA T-REx cloze tasks with an auxiliary embedding-similarity loss.

## Data

```bash
bash setup_data.sh   # downloads T-REx JSONL files into data/
```

Or manually: grab `TREx/` from [facebookresearch/LAMA](https://github.com/facebookresearch/LAMA) and place it at `data/`.

Only single-token answers (by WordPiece) are used. The dataset is split 80/10/10 (train/val/test) per seed.

## Environment

```bash
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.4, `transformers==4.44.2`. Runs on CUDA or MPS.

## Training

**CE + Embedding loss (cosine) sweep:**
```bash
python lama_cosine_multi_seed.py   # λ ∈ {0, 0.1, 0.5, 1.0, 2.0, 4.0}, seeds 42–21000
```

**Embedding + Uniformity only (no CE):**
```bash
python lama_ceeu.py --seeds 42 123 456 --lambda-emb 1.0 --gamma-unif 8.0
```

**Kronecker delta ablation:**
```bash
python lama_kronecker.py --seeds 42 123 456 789 1011 2024
```

Results are written to CSV incrementally; re-running resumes from where it left off.

## Plots

```bash
python plot_test_comparison.py   # bar chart: zero-shot / CE / CE+Emb / Emb-only / δ-ablation
python plot_training_curves.py   # val accuracy curves during training
python plot_fact_split_bar.py    # accuracy by fact overlap in train/test split
python plot_fact_examples.py     # example sentences for the same fact
```
