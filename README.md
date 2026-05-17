# Part 1 – Customer Churn Neural Network Analysis

## Overview
This project builds and evaluates a feed-forward neural network to predict customer churn using the `customer_churn_nn.csv` dataset.

- **Problem type:** Binary Classification  
- **Target variable:** `churn` (1 = churned, 0 = retained)  
- **Dataset size:** 2000 rows × 17 columns  

## Repository Structure

```
part-1-neural-network-analysis/
├── README.md
├── notebook.ipynb          ← Main analysis notebook (all 6 tasks)
├── requirements.txt        ← Python dependencies
└── results/
    ├── evaluation_outputs.png      ← Target variable distribution (Task 1)
    ├── training_curves.png         ← Accuracy & loss curves (Task 4)
    ├── model_comparison_table.csv  ← Hyperparameter results table (Task 5)
    └── model_comparison_table.png  ← Hyperparameter comparison charts (Task 5)
```

## Setup & Run

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Place `customer_churn_nn.csv` in the same directory as the notebook before running.

## Tasks Completed

| Task | Description |
|------|-------------|
| 1 | Dataset exploration: shape, dtypes, missing values, statistics, target distribution |
| 2 | Preprocessing: drop ID, label-encode categoricals, StandardScaler, train/test split, SMOTE |
| 3 | Feed-forward neural network: Input → Dense(ReLU) → Dropout → Output(Sigmoid) |
| 4 | Training with EarlyStopping, evaluation via Accuracy, F1, ROC-AUC, Confusion Matrix |
| 5 | 7 hyperparameter experiments comparing neurons, depth, LR, batch size, activation |
| 6 | Written reflection on weights/biases, activation functions, learning rate, and overfitting |

## Key Results (Baseline Model)

| Metric | Value |
|--------|-------|
| Test Accuracy | 95.75% |
| ROC-AUC | 0.868 |
| Best Experiment | More Neurons (64) — F1: 0.2857, AUC: 0.867 |

## Design Decisions
- **SMOTE** applied to training set only, to address severe class imbalance (1.55% churn rate)
- **EarlyStopping** (patience=10) used to prevent overfitting across all experiments
- **ROC-AUC and F1** used as primary metrics (accuracy is misleading on imbalanced data)
