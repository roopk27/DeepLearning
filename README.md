<<<<<<< HEAD
# Code Detector using Deep Learning

 Follow below steps for  implementing binary classification for detecting dead or rarely-used code in  SQLite callgraph.

## Table of Contents
1. [Project Overview](#project-overview)
2. [Quick Start](#quick-start)
3. [Step-by-Step Implementation](#step-by-step-implementation)
4. [Understanding the Features](#understanding-the-features)
5. [Model Architectures](#model-architectures)
6. [Evaluation Metrics](#evaluation-metrics)
7. [Hyperparameter Tuning](#hyperparameter-tuning)
8. [Troubleshooting](#troubleshooting)
=======
# Dead Code Detector: Deep Learning for Dead Learning

A deep learning-based approach for detecting dead and rarely used code in software systems using call graph analysis.

## Overview
>>>>>>> 5465b0f (change in the implementation some models removed)

This project uses neural networks to classify functions as either **frequently used** or **dead/rarely used** based on call graph topology and function characteristics. The system is demonstrated on the SQLite database codebase.

<<<<<<< HEAD
##  Project Overview
=======
## Features
>>>>>>> 5465b0f (change in the implementation some models removed)

- **Call Graph Parsing**: Extracts function relationships from LLVM-generated call graphs
- **Multi-Modal Features**: Combines structural (graph-based) and semantic (name-based) features
- **Multiple Architectures**: Supports MLP, Transformer, and Graph Neural Network (GNN) models
- **Comprehensive Evaluation**: Includes accuracy, precision, recall, F1-score, and ROC-AUC metrics

<<<<<<< HEAD
**Dataset:** SQLite callgraph with 2,621 functions
- Distribution: 
  - ~1,648 rarely used functions (uses ≤ 2)
  - ~973 frequently used functions (uses > 2)
---



### Basic Installation set-up

```bash
# Install dependencies
pip install -r requirements.txt --break-system-packages

# Or install individually
pip install torch numpy pandas scikit-learn networkx matplotlib seaborn --break-system-packages
=======
## Project Structure

```
├── dead_code_detector.py    # Main MLP model and training pipeline
├── alternative_models.py    # Transformer and GNN architectures
├── run_for_transformer.py   # Train and evaluate Transformer model
├── run_for_gnn.py           # Train and evaluate GNN model
├── quick_start.py           # Interactive quick start script
├── callgraph.txt            # Input call graph data (required)
└── README.md
>>>>>>> 5465b0f (change in the implementation some models removed)
```

## Requirements

Install dependencies:

```bash
pip install torch numpy pandas scikit-learn networkx matplotlib seaborn
```

For GNN support (optional):

```bash
pip install torch-geometric
```

## Usage

### Quick Start

Run the interactive demo to explore the data and train a quick model:

```bash
python quick_start.py
```

### Train MLP Model (Baseline)

```bash
python dead_code_detector.py
```

### Train Transformer Model

<<<<<<< HEAD
## Step-by-Step Implementation

### Step 1: Data Parsing and Feature Extraction

The callgraph.txt format:
```
Call graph node for function: 'functionName'<<address>>  #uses=X
  CS<None> calls function 'calledFunction1'
  CS<None> calls function 'calledFunction2'
  ...
```

**Extracted Features:**

| Feature | Description | Type |
|---------|-------------|------|
| `uses` | Number of times function is called | Numeric |
| `num_calls` | Number of functions this calls | Numeric |
| `in_degree` | How many functions call this (graph) | Numeric |
| `out_degree` | How many functions this calls (graph) | Numeric |
| `pagerank` | PageRank centrality score | Numeric |
| `func_length` | Length of function name | Numeric |
| `has_number` | Contains digits (0/1) | Binary |
| `has_underscore` | Contains underscore (0/1) | Binary |
| `is_internal` | Internal function (0/1) | Binary |
| `has_sqlite_prefix` | Starts with 'sqlite3' (0/1) | Binary |

### Step 2: Label Assignment

**Threshold-based labeling:**
```python
threshold = 2  # Configurable
label = 1 if uses <= threshold else 0
```

**Justification:**
- Functions with 0-2 uses → Potentially dead/rarely used
- Functions with 3+ uses → Active/frequently used
- You can adjust the threshold based on your needs

### Step 3: Data Preprocessing

```python
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Normalize features (important for neural networks!)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split: 60% train, 20% val, 20% test
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5)
```

### Step 4: Model Architecture

**Default Model (MLP):**
```
Input (10 features)
    ↓
Linear(10 → 64) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Linear(64 → 32) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Linear(32 → 16) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Linear(16 → 2)  [Output logits]
```

**Total Parameters:** ~5,000 (lightweight!)

### Step 5: Training

**Loss Function:** CrossEntropyLoss (standard for classification)

**Optimizer:** Adam with:
- Learning rate: 0.001
- Weight decay: 1e-5 (L2 regularization)

**Learning Rate Scheduler:** ReduceLROnPlateau
- Reduces LR when validation loss plateaus
- Factor: 0.5
- Patience: 10 epochs

**Early Stopping:**
- Patience: 20 epochs
- Monitors validation accuracy
- Saves best model

### Step 6: Evaluation Metrics

**Primary Metrics:**
- **Accuracy:** Overall correctness
- **Precision:** Of predicted rarely-used, how many are correct?
- **Recall:** Of actual rarely-used, how many did we find?
- **F1-Score:** Harmonic mean of precision and recall
- **ROC-AUC:** Area under ROC curve (discrimination ability)

**Confusion Matrix:**
```
                 Predicted
                 0    1
Actual    0    [TN] [FP]
          1    [FN] [TP]
```

---

## Model Architectures

### 1. Multi-Layer Perceptron (MLP) - Default 
**Best for:** Tabular features  
**Pros:** Fast, simple, interpretable  
**Cons:** Doesn't use graph structure  

```python
from dead_code_detector import DeadCodeClassifier

model = DeadCodeClassifier(input_dim=10, hidden_dims=[64, 32, 16], dropout=0.3)
```

### 2. LSTM Classifier
**Best for:** Sequential patterns in features  
**Pros:** Can capture temporal dependencies  
**Cons:** Overkill for this problem  

```python
from alternative_models import LSTMClassifier

model = LSTMClassifier(input_dim=10, hidden_dim=64, num_layers=2)
```

### 3. Transformer
**Best for:** Complex feature interactions  
**Pros:** Self-attention mechanism  
**Cons:** More parameters, slower training  

```python
from alternative_models import TransformerClassifier

model = TransformerClassifier(input_dim=10, d_model=64, nhead=4)
```

### 4. ResNet
**Best for:** Very deep networks  
**Pros:** Residual connections prevent vanishing gradients  
**Cons:** More complex  

```python
from alternative_models import ResNetClassifier

model = ResNetClassifier(input_dim=10, hidden_dim=64, num_blocks=3)
```

### 5. Graph Neural Network (GNN)
**Best for:** Leveraging callgraph structure  
**Pros:** Uses actual graph topology  
**Cons:** Requires torch-geometric, more complex setup  

```python
from alternative_models import GNNClassifier

model = GNNClassifier(input_dim=10, hidden_dim=64, num_layers=3)
```

**Recommendation:** Start with MLP (default), then try GNN if you want to leverage graph structure.

---

## Results

### Expected Performance

**Baseline (Random Classifier):** ~50% accuracy  
**Target Performance:** 75-85% accuracy  
**Excellent Performance:** >90% accuracy  

### What Good Results Look Like

```
Classification Report:
                    precision  recall  f1-score  support
Frequently Used        0.85     0.88     0.86      195
Rarely Used            0.83     0.79     0.81      330

accuracy                                 0.84      525
macro avg              0.84     0.84     0.84      525
weighted avg           0.84     0.84     0.84      525

ROC-AUC Score: 0.91
```

### Interpreting Metrics

**High Precision for "Rarely Used":**
- When model says code is rarely used, it's usually correct
- Good for automated code cleanup

**High Recall for "Rarely Used":**
- Model finds most of the rarely-used code
- Minimizes false negatives

**High F1-Score:**
- Balanced performance
- No extreme precision-recall tradeoff

---

## Hyperparameter Tuning

### Key Hyperparameters to Tune

1. **Threshold** (most important!)
```python
# In dead_code_detector.py, line ~500
THRESHOLD = 2  # Try: 1, 2, 3, 4, 5
```

2. **Model Architecture**
```python
model = DeadCodeClassifier(
    input_dim=10,
    hidden_dims=[64, 32, 16],  # Try: [128, 64, 32], [32, 16, 8]
    dropout=0.3  # Try: 0.2, 0.3, 0.4, 0.5
)
```

3. **Training Parameters**
```python
LEARNING_RATE = 0.001  # Try: 0.0001, 0.001, 0.01
BATCH_SIZE = 32  # Try: 16, 32, 64
EPOCHS = 100
```



---

=======
```bash
python run_for_transformer.py --callgraph callgraph.txt --epochs 100
```

Options:
- `--seq_mode`: Feature sequencing mode (`tokens` or `groups`, default: `groups`)
- `--lr`: Learning rate (default: 0.001)
- `--threshold`: Usage threshold for labeling (default: 2)

### Train GNN Model

```bash
python run_for_gnn.py --callgraph callgraph.txt --epochs 100
```

Options:
- `--hidden_dim`: Hidden layer dimension (default: 64)
- `--num_layers`: Number of GCN layers (default: 3)
- `--directed`: Use directed edges (default: undirected)

## Dataset

The dataset is derived from SQLite's call graph containing **2,621 functions**:
- **Frequently used**: 973 samples (37.1%)
- **Rarely used**: 1,648 samples (62.9%)

### Features

| Feature | Type | Description |
|---------|------|-------------|
| `num_calls` | Structural | Number of functions called |
| `in_degree` | Structural | Functions that call this function |
| `out_degree` | Structural | Functions called by this function |
| `pagerank` | Structural | PageRank centrality score |
| `func_length` | Semantic | Length of function name |
| `has_number` | Semantic | Contains numeric characters |
| `has_underscore` | Semantic | Contains underscore |
| `is_internal` | Semantic | Internal function naming pattern |
| `has_sqlite_prefix` | Semantic | SQLite-specific prefix |

## Model Architectures

### MLP (Baseline)
- Fully connected layers: 64 → 32 → 16 → 2
- Batch normalization and dropout (0.3)
- ReLU activations

### Transformer
- Self-attention over feature tokens/groups
- 2 encoder layers, 4 attention heads
- Supports 2D (batch, features) or 3D (batch, seq, features) input

### GNN (Graph Convolutional Network)
- 3-layer GCN operating on the call graph
- Exploits graph structure for message passing
- Requires `torch-geometric`

## Output Files

After training, the following files are generated:

- `training_results.png` / `training_results_transformer.png` / `training_results_gnn.png`: Visualization plots
- `dead_code_detector.pth` / `transformer_dead_code_detector.pth` / `gnn_dead_code_detector.pth`: Saved model checkpoints


## References

1. Allamanis et al., "Learning to represent programs with graphs," ICLR 2018
2. Watson et al., "A systematic literature review on the use of deep learning in software engineering research," ACM TOSEM 2022
3. LeClair et al., "Improved code summarization via a graph neural network," 2020
4. Giray et al., "On the use of deep learning in software defect prediction," JSS 2023



>>>>>>> 5465b0f (change in the implementation some models removed)
