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

---

##  Project Overview

**Goal:** Binary classification to predict whether code is:
- **Label 0:** Frequently used code
- **Label 1:** Dead/Rarely-used code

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
```

### Run the Main Model

```bash
# Basic usage
python dead_code_detector.py

# The script will:
# 1. Parse your callgraph.txt
# 2. Extract features
# 3. Train a deep learning model
# 4. Evaluate performance
# 5. Save results and visualizations
```

---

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

### 1. Multi-Layer Perceptron (MLP) - Default ✅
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

Good luck with your implementation! 🚀
