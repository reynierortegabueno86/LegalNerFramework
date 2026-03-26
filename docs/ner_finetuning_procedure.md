# NER Fine-Tuning Procedure — Legal NER Research Framework

## Overview

This document describes the complete procedure for training a Named Entity Recognition (NER) model on EU legal documents, as implemented in the Legal NER Research Framework. The system supports both Spanish and English documents.

The model is a pre-trained transformer fine-tuned for token classification using a silver-labeled dataset built via weak supervision.

---

## 1. Data Preparation — Silver Dataset Construction

The training data is **not human-annotated**. It is a **silver dataset** built automatically via weak supervision (Module 5).

### 1.1 Input Format

Each training sample (`MuestraDataset`) contains:

| Field | Type | Description |
|---|---|---|
| `text` | `str` | A sentence from a legal document |
| `entities` | `list[dict]` | Character-level span annotations: `{"start", "end", "label"}` |
| `doc_id` | `str` | Source document identifier |

### 1.2 Three Annotation Sources

Three independent sources vote on each candidate entity:

| Source | Config Weight | Method |
|---|---|---|
| **Rules** (regex) | 0.9 | Pattern matching with per-pattern confidence scores (0.80–0.95) |
| **LLM** | 0.8 | GPT/Claude classifies each entity with surrounding sentence context |
| **Embeddings** | 0.6 | HDBSCAN clustering on multilingual embeddings + heuristic label suggestion |

### 1.3 Vote Aggregation

The default strategy is **weighted confidence**:

$$\text{score}(\text{label}) = \sum_{\text{source}} \text{confidence}_{\text{source}} \times \text{weight}_{\text{source}}$$

The score is normalized across all candidate labels. Only entities with aggregated confidence ≥ **0.6** (`umbral_acuerdo`) become silver labels.

Annotations are then **grouped by sentence** to form training samples.

---

## 2. Label Encoding — BIO Tagging Scheme

The framework uses the **BIO (Beginning-Inside-Outside)** tagging scheme:

| Tag | Meaning |
|---|---|
| `O` | Token is not part of any entity |
| `B-{TYPE}` | First token of an entity of type `{TYPE}` |
| `I-{TYPE}` | Continuation token of an entity of type `{TYPE}` |

For **N** unique entity types, there are **2N + 1** labels total. With the 26 entity types in the ontology, that means up to **53 BIO labels**.

### Example

```
Tokens:    Regulation  (EU)  2016/679  establishes  rules  ...
BIO tags:  B-LAW_EU_SECONDARY  I-LAW_EU_SECONDARY  I-LAW_EU_SECONDARY  O  O  ...
```

The mappings `label2id` and `id2label` are built **dynamically** from whatever entity types appear in the silver dataset.

---

## 3. Pre-Tokenization and Span-to-Token Alignment

### 3.1 Word-Level Split

The sentence is split by whitespace into word tokens. Character offsets are computed for each word by scanning the original text.

### 3.2 BIO Tag Assignment

For each entity span `(start, end, label)`:

1. Find all word tokens whose character range overlaps the entity span
2. The **first** overlapping token receives `B-{label}`
3. **Subsequent** overlapping tokens receive `I-{label}`
4. **Partial overlaps** are included (conservative approach)

### 3.3 Output

Each sentence becomes:

```json
{
  "tokens": ["Article", "5", "of", "Regulation", "(EU)", "2016/679"],
  "ner_tags": [6, 7, 0, 2, 3, 3]
}
```

Where the integers are label IDs from the `label2id` mapping.

---

## 4. Data Splitting

The silver dataset is split deterministically (`seed=42`):

| Split | Proportion | Purpose |
|---|---|---|
| **Train** | 80% | Model weight updates |
| **Validation** | 10% | Evaluated every epoch; drives early stopping and best model selection |
| **Test** | 10% | Evaluated once after training for final performance reporting |

---

## 5. Tokenizer — Sub-word Tokenization

### 5.1 Model-Specific Tokenizers

| Language | Model | Tokenizer | Vocabulary |
|---|---|---|---|
| Spanish | BETO (`dccuchile/bert-base-spanish-wwm-cased`) | WordPiece, cased | 31,002 tokens |
| English | DistilBERT (`distilbert-base-cased`) | WordPiece, cased | 28,996 tokens |

### 5.2 The Sub-word Alignment Problem

WordPiece splits words into sub-tokens:

```
"Reglamento" → ["Reg", "##lamento"]
"establishing" → ["establishing"]  (or ["establish", "##ing"])
```

Labels must be **realigned** to sub-tokens:

| Sub-token type | Label assignment |
|---|---|
| Special tokens (`[CLS]`, `[SEP]`, `[PAD]`) | `-100` (ignored by loss) |
| First sub-token of a word | Inherits the word's label |
| Continuation sub-token | If original was `B-X` → assigned `I-X`; otherwise keeps original |

The value **`-100`** is PyTorch's convention for `ignore_index` in `CrossEntropyLoss` — these positions contribute **zero** to the loss and gradients.

### 5.3 Tokenization Parameters

| Parameter | Value | Effect |
|---|---|---|
| `truncation` | `True` | Sequences exceeding `max_length` are truncated |
| `max_length` | 256 | Maximum sub-token sequence length |
| `is_split_into_words` | `True` | Input is already word-tokenized |
| `padding` | `False` | Handled dynamically at batch time by the data collator |

---

## 6. Base Model Architecture

### 6.1 Architecture Diagram

```
┌─────────────────────────────────────────────────┐
│            Pre-trained Transformer               │
│                                                 │
│  Input IDs → Embedding Layer (token + position) │
│           → N Transformer Encoder Layers        │
│           → Hidden states H                     │
│             shape: [batch, seq_len, hidden_dim]  │
└────────────────────┬────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────┐
│        Token Classification Head                 │
│                                                 │
│  Dropout(p=0.1)                                 │
│  Linear(hidden_dim → num_labels)                │
│                                                 │
│  Output: [batch, seq_len, num_labels]            │
└─────────────────────────────────────────────────┘
```

### 6.2 Model Specifications

| Property | BETO (Spanish) | DistilBERT (English) |
|---|---|---|
| Transformer layers | 12 | 6 |
| Hidden dimension | 768 | 768 |
| Attention heads | 12 | 12 |
| Total parameters | ~110M | ~65M |
| Pre-training | Whole-Word Masking on Spanish corpora | Knowledge distillation from BERT-base |
| Classification head | `Linear(768, num_labels)` | `Linear(768, num_labels)` |

### 6.3 What Is Fine-Tuned

- The **classification head** (`Linear` + `Dropout`) is initialized **from scratch** (random weights)
- The **transformer body** is loaded with pre-trained weights
- **All parameters** are trainable — the entire model is fine-tuned end-to-end

> There is **no CRF layer** on top. The model makes independent classification decisions per token. Entity coherence (e.g., `I-X` must follow `B-X`) is not structurally enforced — it is learned from data.

---

## 7. Loss Function — Cross-Entropy

The model uses **`CrossEntropyLoss`** with `ignore_index=-100`, applied at every token position independently:

$$\mathcal{L} = -\frac{1}{T_{\text{valid}}} \sum_{t=1}^{T} \mathbb{1}[y_t \neq -100] \cdot \log \frac{e^{z_{t,y_t}}}{\sum_{c=1}^{C} e^{z_{t,c}}}$$

Where:

| Symbol | Meaning |
|---|---|
| $T$ | Sequence length |
| $T_{\text{valid}}$ | Number of non-ignored positions |
| $z_{t,c}$ | Logit for token $t$, class $c$ |
| $y_t$ | Gold label for token $t$ |
| $C$ | Number of BIO classes (2N+1) |

Positions with `y_t = -100` (special tokens, padding, continuation sub-tokens) are **excluded** from the loss.

---

## 8. Optimizer — AdamW

The HuggingFace `Trainer` uses **AdamW** (Adam with decoupled weight decay):

| Parameter | Value | Description |
|---|---|---|
| Learning rate | `5e-5` | Peak learning rate |
| β₁ | `0.9` | First moment exponential decay |
| β₂ | `0.999` | Second moment exponential decay |
| ε | `1e-8` | Numerical stability |
| Weight decay | `0.01` | Decoupled L2 regularization |

### Why AdamW (not Adam)?

Standard Adam applies weight decay through the gradient (equivalent to L2 regularization), which interacts poorly with adaptive learning rates. **AdamW decouples** weight decay — it's applied directly to the weights after the Adam step:

$$\theta_{t+1} = \theta_t - \eta \cdot \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon) - \eta \cdot \lambda \cdot \theta_t$$

Where $\lambda = 0.01$ is the weight decay factor. This is the standard for transformer fine-tuning.

---

## 9. Learning Rate Schedule — Linear Warmup + Linear Decay

```
warmup_steps = int(warmup_ratio × epochs × 10) = int(0.1 × 15 × 10) = 15 steps
```

```
LR
5e-5 │          ╱─────────────────╲
     │        ╱                     ╲
     │      ╱     linear decay        ╲
     │    ╱                             ╲
0    │──╱                                 ╲──
     └──┬──┬──────────────────────────┬────
        0  15                    total_steps
        warmup        training
```

| Phase | Steps | Behavior |
|---|---|---|
| **Warmup** | 0 → 15 | LR linearly increases from 0 to 5e-5 |
| **Decay** | 15 → end | LR linearly decreases from 5e-5 to 0 |

### Why warmup?

Pre-trained transformer weights are well-calibrated. A sudden large learning rate can destabilize them. Warmup allows the optimizer's adaptive statistics (momentum, variance estimates) to stabilize before applying the full learning rate.

---

## 10. Batching and Data Collation

| Parameter | Value |
|---|---|
| Train batch size | 16 sentences per device |
| Eval batch size | 32 sentences per device |
| Collator | `DataCollatorForTokenClassification` |

### What the Data Collator Does

1. **Dynamic padding**: pads all sequences in a batch to the length of the **longest sequence** in that batch (not to `max_length`). This saves computation compared to fixed-length padding.
2. **Label padding**: fills label arrays with `-100` for padded positions, so they are ignored by the loss.
3. **Returns tensors**: `input_ids`, `attention_mask`, `labels` — ready for the model's `forward()` method.

---

## 11. Overfitting Prevention — Four Mechanisms

### 11.1 Early Stopping

```
metric_for_best_model = "f1"
early_stopping_patience = 3
load_best_model_at_end = True
```

- Validation F1 is computed at the **end of every epoch**
- If F1 does **not improve** for 3 consecutive epochs → training stops
- The checkpoint with the **highest validation F1** is automatically loaded at the end

### 11.2 Weight Decay (L2 Regularization)

```
weight_decay = 0.01
```

Applied via AdamW to all parameters (except biases and LayerNorm weights, by HuggingFace convention). Penalizes large weights, encouraging smaller parameter magnitudes.

### 11.3 Dropout

| Location | Rate |
|---|---|
| Classification head | 0.1 |
| Attention weights (within transformer) | 0.1 |
| Feed-forward layers (within transformer) | 0.1 |

Dropout is active during training and disabled during evaluation. It randomly zeros neuron activations, preventing co-adaptation.

### 11.4 Checkpoint Pruning

```
save_total_limit = 2
```

Only the 2 most recent checkpoints are kept on disk. Combined with `load_best_model_at_end`, the best model is always preserved.

---

## 12. Evaluation Metrics — Entity-Level with seqeval

Evaluation is performed at the **entity level**, not the token level, using the `seqeval` library.

### 12.1 From Logits to Predictions

```python
predictions = np.argmax(predictions, axis=2)  # [batch, seq_len, num_labels] → [batch, seq_len]
```

For each token, the class with the highest logit is selected. Positions with label `-100` are filtered out. The resulting BIO tag sequence is passed to `seqeval`.

### 12.2 Metrics

| Metric | Definition |
|---|---|
| **Precision** | Of all entities the model predicted, what fraction are correct |
| **Recall** | Of all gold entities in the data, what fraction did the model find |
| **F1** | Harmonic mean of precision and recall |

### 12.3 Matching Criteria

An entity is counted as **correct** only if **both conditions** hold:

1. The **span boundaries** (start and end token) match exactly
2. The **entity type label** matches exactly

This is **strict evaluation** — partial matches count as errors.

### 12.4 Averaging

Metrics are **micro-averaged** across all entity types: all true positives, false positives, and false negatives are pooled globally before computing P/R/F1.

---

## 13. Mixed Precision Training

```python
fp16 = torch.cuda.is_available() and not torch.backends.mps.is_available()
```

| Hardware | Precision | Effect |
|---|---|---|
| NVIDIA GPU (CUDA) | FP16 | ~2x speedup, ~50% memory reduction |
| Apple Silicon (MPS) | FP32 | MPS has limited FP16 support; disabled for stability |
| CPU | FP32 | Default |

FP16 training keeps a master copy of weights in FP32 and performs forward/backward passes in FP16. The HuggingFace `Trainer` handles the scaling automatically.

---

## 14. Full Training Loop — Step by Step

```
For each epoch (up to 15):
│
├── For each batch of 16 sentences:
│     1. Data collator: pad + create tensors
│     2. Forward pass: transformer → classification head
│     3. CrossEntropyLoss (ignore_index=-100)
│     4. Backward pass: compute gradients
│     5. AdamW step: update weights + apply weight decay
│     6. Update learning rate (linear schedule)
│     7. Log train loss (every 50 steps)
│
├── End-of-epoch evaluation on validation set:
│     → Decode predictions to BIO tags
│     → seqeval: entity-level P / R / F1
│     → If F1 improved → save checkpoint
│     → If no improvement for 3 epochs → STOP
│
└── (repeat)

After training:
  1. Load best checkpoint (highest val F1)
  2. Evaluate on held-out test set
  3. Save: model weights, tokenizer, label_map.json
  4. Save: training_metrics.json
  5. Generate: timestamped training_dashboard.html
```

---

## 15. Post-Training — Bootstrapping and Active Learning

After the initial fine-tuning, two additional loops can further improve the model:

### 15.1 Bootstrapping (Module 7)

| Parameter | Value |
|---|---|
| Max iterations | 5 |
| Confidence threshold | 0.9 |
| Min new entities per iteration | 10 |

1. The trained model predicts on **unlabeled sentences**
2. Predictions with confidence ≥ 0.9 are added to the silver dataset
3. The model is **retrained** on the expanded dataset
4. Repeat until convergence (< 10 new entities) or max iterations

### 15.2 Active Learning (Module 8)

| Parameter | Value |
|---|---|
| Uncertainty zone | confidence 0.4 – 0.6 |
| Max samples | 100 |

Identifies predictions where the model is **most uncertain** (near the decision boundary) and surfaces them for human annotation.

---

## 16. Complete Hyperparameter Reference

| Parameter | Value | Section |
|---|---|---|
| `modelo_base` (ES) | `dccuchile/bert-base-spanish-wwm-cased` | Model |
| `modelo_base` (EN) | `distilbert-base-cased` | Model |
| `epochs` | 15 | Training |
| `batch_size` | 16 | Batching |
| `learning_rate` | 5e-5 | Optimizer |
| `warmup_ratio` | 0.1 | LR Schedule |
| `weight_decay` | 0.01 | Regularization |
| `max_length` | 256 | Tokenization |
| `train_split` | 0.8 | Data |
| `val_split` | 0.1 | Data |
| `test_split` | 0.1 | Data |
| `early_stopping_patience` | 3 | Regularization |
| `save_total_limit` | 2 | Checkpointing |
| `logging_steps` | 50 | Monitoring |
| `eval_strategy` | `"epoch"` | Evaluation |
| `fp16` | auto (CUDA only) | Precision |
| `metric_for_best_model` | `"f1"` | Model selection |
