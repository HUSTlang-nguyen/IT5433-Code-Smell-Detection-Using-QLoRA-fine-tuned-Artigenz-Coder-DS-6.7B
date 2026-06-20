# Code Smell Detection using LLM

**IT5433 — LLM for Software Development**

Kaggle-first implementation of LLM-based Java code smell detection using the DeepLearningSmells dataset.

## Overview

This project detects 4 types of Java code smells using two approaches:

| Model | Type | Description |
|-------|------|-------------|
| **XGBoost + TF-IDF** | Baseline | Word n-gram (1,2) features + gradient boosting classifier |
| **Artigenz-Coder-DS-6.7B + QLoRA** | LLM | 4-bit quantized fine-tuning for binary YES/NO classification |

### Code Smells Detected

| Smell | Description |
|-------|-------------|
| ComplexMethod | Method too long or with too many responsibilities |
| ComplexConditional | Deeply nested or hard-to-read conditional logic |
| FeatureEnvy | Class/method uses another class's data more than its own |
| MultifacetedAbstraction | Class mixes multiple unrelated responsibilities |

## Project Structure

```
CodeSmell/
├── README.md                          # This file
├── code_smell_detection.ipynb         # Main notebook (Kaggle)
├── dataset_java/                      # Raw dataset (split archives)
│   ├── ComplexConditional_1
│   ├── ComplexConditional_2
│   ├── ComplexMethod_1
│   ├── ComplexMethod_2
│   ├── FeatureEnvy_1
│   ├── FeatureEnvy_2
│   ├── MultifacetedAbstraction_1
│   ├── MultifacetedAbstraction_2
│   └── readme.txt
└── dataset_info/                      # Dataset documentation & plots
    ├── dataset_overview.md
    ├── generate_plots.py
    └── plots/
```

## Dataset

**Source**: [DeepLearningSmells](https://github.com/tushartushar/DeepLearningSmells) (Tushar Sharma et al.)

- **Language**: Java
- **Smells**: 4 types (binary classification per smell)
- **Format**: Split `.7z` archives containing Positive/Negative Java source files
- **Sampling**: 1,500 per class per smell (full run) → ~12,000 total
- **Split**: 70% train / 15% validation / 15% test (stratified)

See [`dataset_info/dataset_overview.md`](dataset_info/dataset_overview.md) for detailed dataset documentation.

## Kaggle Setup

1. Upload `code_smell_detection.ipynb` to Kaggle
2. Attach a Kaggle Dataset containing the `dataset_java/` directory
3. Select GPU: **T4 x2**
4. Run smoke test first with `FAST_RUN = True`

### Checkpoint Management

Checkpoints are backed up to Kaggle Dataset: `ngocchau666/checkpoint`

For full training:
```python
FAST_RUN = False
cfg = Config(
    fast_run=False,
    save_steps=200,
    checkpoint_backup_enabled=True,
)
```

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Accuracy | Overall correctness |
| Precision | True positives / predicted positives |
| Recall | True positives / actual positives |
| **F1** | Harmonic mean of precision and recall |
| **MCC** | Matthews Correlation Coefficient (primary metric) |
| ROC-AUC | Area under ROC curve |

MCC and F1 are the primary metrics because code smell labels can be imbalanced.

## Outputs

```
/kaggle/working/code_smell/outputs/
├── dataset_index.csv              # Full dataset with splits
├── metrics.csv                    # All evaluation metrics
├── predictions.csv                # Model predictions
├── training_log.csv               # Training loss history
├── model_comparison.png           # Side-by-side comparison chart
├── eda/                           # Exploratory data analysis plots
├── confusion_matrices/            # Confusion matrix per model
├── report_tables/                 # LaTeX tables for report
└── training_curves/               # Loss curves
```

## OOM Fallback

If CUDA OOM occurs, reduce:
```python
cfg = Config(
    max_seq_length=1024,
    code_char_limit=6000,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
)
```

## References

- Sharma, T., et al. "Code smell detection by deep direct-learning and transfer-learning." *Journal of Systems and Software*, 2021.
- [Artigenz-Coder-DS-6.7B](https://huggingface.co/Artigenz/Artigenz-Coder-DS-6.7B) — Fine-tuned DeepSeek-Coder for code generation
- [EvalPlus Leaderboard](https://evalplus.github.io/leaderboard.html) — Model benchmark scores
