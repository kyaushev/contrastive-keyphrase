# Keyphrase Pipeline: Contrastive Generation and Ranking

A unified framework for **present keyphrase extraction** and **absent keyphrase generation** using contrastive learning. Combines sequence-to-sequence generation with embedding-based extraction and ranking for keyphrase prediction.


<div align="center">

<img src="assets/architecture.jpg" alt="Keyphrase Pipeline Architecture" width="250"/>

*Two-stage pipeline: (1) Generator extracts present phrases and generates absent candidates; (2) Ranker scores and selects optimal absent phrases*

</div>

---

## ✨ Key Features

- **Dual-head Generator**: Single model performs both extraction (via contrastive scoring) and generation (via seq2seq decoding)
- **Contrastive Ranking**: Embedding-based scoring eliminates reliance on lexical overlap for absent phrases
- **Efficient Caching**: Parallel preprocessing with on-disk Parquet caching (`data/cache/`)
- **Flexible Architecture**: Supports T5/BART/MBART generators and BERT/E5 rankers

---

## 🧠 Architecture

### GeneratorModel (`src/modelling.py`)
Encoder-decoder architecture (T5/BART) with two heads:

| Head | Function | Loss |
|------|----------|------|
| **Generation** | Absent keyphrase generation via decoder | Standard seq2seq cross-entropy |
| **Extraction** | Present keyphrase scoring via contrastive embeddings | NT-Xent on document-candidate similarities |

### RankerModel (`src/modelling.py`)
Encoder-only architecture (BERT/E5) for candidate ranking:
- Projects document and candidate embeddings into shared space
- Computes contrastive scores for ranking absent keyphrase candidates
- Trained with NT-Xent loss against gold absent phrases

### Loss Formulation

#### Generator Total Loss
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{gen}} + \gamma \cdot \mathcal{L}_{\text{ext}}$$

Where:
- $\mathcal{L}_{\text{gen}}$: Standard sequence-to-sequence cross-entropy loss from base model
- $\mathcal{L}_{\text{ext}}$: NT-Xent contrastive loss for extraction head
- $\gamma$: Weight balancing generation and extraction objectives (`--gamma`)

#### NT-Xent Loss (per anchor)
$$\mathcal{L}_i = -\log \frac{\exp(s_{i,0} / \tau)}{\sum_{j=0}^{M-1} \exp(s_{i,j} / \tau)}$$

Where:
- $s_{i,0}$: Cosine similarity between document embedding and **positive** candidate
- $s_{i,j}$ ($j>0$): Similarities with **negative** candidates
- $\tau$: Temperature parameter (`--nt_xent_temperature`, default=0.1)
- $M$: Total candidates per document (1 positive + $M-1$ negatives)

---

## ⚙️ Installation

```bash
# Create environment (Python 3.13 required)
uv venv -p 3.13
source .venv/bin/activate  # Linux/MacOS
# .\.venv\Scripts\activate  # Windows

# Install dependencies with CUDA 12.6 support
uv pip install -r requirements.txt \
  --index-url https://download.pytorch.org/whl/cu126 \
  --extra-index-url https://pypi.org/simple
```

> **Note**: CPU-only setup: replace CUDA index URL with `https://download.pytorch.org/whl/cpu`

---

## 📂 Data Requirements

Organize datasets under `data/<dataset_name>/` with following structure:

```
data/
└── mlsa/                          # Example dataset
    ├── train_raw_data.parquet
    ├── valid_raw_data.parquet
    ├── test_raw_data.parquet
    └── predictions/               # Auto-generated during inference
```

Each Parquet file must contain:
- `abstract`: Source document text
- `present`: Gold present keyphrases (comma-separated)
- `absent`: Gold absent keyphrases (comma-separated)
- `present_cands` *(optional)*: Pre-extracted candidate phrases

> 💡 **Tip**: Use `scripts/cache_dataset.py` to pre-process and cache datasets before training

---

## 🚀 Usage Examples

### 1. Train Generator Model
```bash
PYTHONPATH=. python scripts/train.py \
  --stage generation \
  --model_name_or_path t5-small \
  --dataset_name mlsa \
  --data_dir data \
  --loader_cache_dir data/cache \
  --epochs 10 \
  --train_batch_size 16 \
  --valid_batch_size 32 \
  --lr 3e-4 \
  --gamma 0.8 \
  --nt_xent_temperature 0.07 \
  --run_validation
```

### 2. Extract Present Keyphrases (Inference)
```bash
PYTHONPATH=. python scripts/generate.py \
  --stage generation \
  --model_name_or_path checkpoints/generator_mlsa \
  --dataset_name mlsa \
  --data_dir data \
  --loader_cache_dir data/cache \
  --split test \
  --do_extract \
  --theta 0.45
```

### 3. Generate Absent Candidates
```bash
PYTHONPATH=. python scripts/generate.py \
  --stage generation \
  --model_name_or_path checkpoints/generator_mlsa \
  --dataset_name mlsa \
  --data_dir data \
  --loader_cache_dir data/cache \
  --split test \
  --do_generate_abs_candidates \
  --num_return_sequences 20
```

### 4. Train Ranker Model
```bash
PYTHONPATH=. python scripts/train.py \
  --stage ranking \
  --model_name_or_path bert-base-uncased \
  --prev_model checkpoints/generator_mlsa \  # Generator that produced candidates
  --dataset_name mlsa \
  --data_dir data \
  --loader_cache_dir data/cache \
  --epochs 5 \
  --train_batch_size 24 \
  --nt_xent_temperature 0.05
```

### 5. Rank Absent Candidates
```bash
PYTHONPATH=. python scripts/generate.py \
  --stage ranking \
  --model_name_or_path checkpoints/ranker_mlsa \
  --prev_model checkpoints/generator_mlsa \
  --dataset_name mlsa \
  --data_dir data \
  --loader_cache_dir data/cache \
  --split test \
  --do_rank \
  --theta 0.6
```

### 6. Evaluate Results
```bash
PYTHONPATH=. python scripts/evaluate.py \
  --src_filepath data/mlsa/test_raw_data.parquet \
  --pred_present_path data/mlsa/predictions/generator_mlsa/test_extracted_present_kps.parquet \
  --pred_absent_path data/mlsa/predictions/ranker_mlsa/from_generator_generator_mlsa/test_ranked_absent_kps.parquet \
  --test_output_dir outputs/eval_mlsa
```

---

## 📊 Evaluation Metrics

Custom trainer computes comprehensive metrics during validation:

| Metric | Description |
|--------|-------------|
| **F1@k** | F1-score on top-k predicted phrases (k=5 by default) |
| **Precision@k / Recall@k** | Precision and recall at fixed k |
| **F1@M** | Best achievable F1-score across all score thresholds |
| **θ (theta)** | Optimal threshold for F1@M (automatically updated in model config) |

> During training, `theta` is optimized on validation set and persisted in model config for inference

---

## 🗂️ Project Structure

```
contrast-keyphrases/
├── src/
│   ├── datasets.py      # GeneratorDataset, RankerDataset with caching
│   ├── losses.py        # NTXentLoss implementation
│   ├── modelling.py     # GeneratorModel, RankerModel, TokenizerLoader
│   ├── training.py      # CustomTrainer with metric computation
│   ├── inference.py     # GeneratorInference, RankerInference
│   ├── utils.py         # Memory management, tensor ops, candidate selection
│   └── logger.py        # Centralized logging system
├── scripts/
│   ├── train.py         # Training entrypoint
│   ├── generate.py      # Unified inference script (extraction/generation/ranking)
│   ├── evaluate.py      # Evaluation against gold standards
│   └── cache_dataset.py # Preprocess datasets without training
├── requirements.txt     # Dependencies with CUDA constraints
└── README.md
```

---

## 🔬 Technical Highlights

- **Word-aware Token Alignment**: Precise mapping between words and subword tokens for accurate candidate masking
- **Dynamic Thresholding**: `theta` optimization during validation eliminates manual tuning
- **Memory Efficiency**: Automatic CUDA cache clearing and tensor cleanup during inference loops
- **Robust Caching**: Hash-based cache validation with automatic reprocessing on config changes
- **Safe Tokenization**: Handles edge cases (empty texts, malformed candidates) without crashing training

---

## 📚 References

- Chen, T., et al. (2020). [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709). *ICML 2020*.
- Choi, M., et al. (2023). [SimCKP: Simple Contrastive Learning of Keyphrase Representations](https://doi.org/10.18653/v1/2023.findings-emnlp.199). *EMNLP 2023*.

---

> **Note**: This implementation extends NT-Xent to asymmetric text pairs (document vs. keyphrase) with adaptive candidate selection. Temperature scaling (`τ`) and loss weighting (`γ`) are critical hyperparameters for balancing generation quality and extraction precision.