# Dead Code Detection - Implementation Summary

## 🎯 Your Problem
Binary classification to predict dead/rarely-used code in SQLite callgraph:
- **Label 0**: Frequently used code (uses > 2)
- **Label 1**: Rarely/dead code (uses ≤ 2)

## 📊 Your Data
- **Total functions**: 2,621
- **Rarely used** (~1,648 functions): 63%
- **Frequently used** (~973 functions): 37%
- **Usage range**: 0 to 423 calls

## 🚀 Quick Start (3 Steps)

### Step 1: Install Dependencies
```bash
pip install torch numpy pandas scikit-learn networkx matplotlib seaborn --break-system-packages
```

### Step 2: Run Quick Start
```bash
python quick_start.py
```
This will:
- Check your setup
- Analyze your data
- Train a quick model
- Show results

### Step 3: Full Training
```bash
python dead_code_detector.py
```
This will:
- Parse your callgraph
- Extract 10 features per function
- Train a neural network
- Save model and results
- Generate visualizations

## 📁 Files Created

### Core Files
1. **dead_code_detector.py** - Main training script
   - Complete implementation with MLP model
   - Data parsing and feature extraction
   - Training with early stopping
   - Comprehensive evaluation

2. **alternative_models.py** - Advanced model architectures
   - LSTM, Transformer, ResNet, GNN, GAT
   - Use when you want to experiment

3. **inference.py** - Make predictions
   - Load trained model
   - Predict on new data
   - Generate reports

4. **visualize_data.py** - Data analysis
   - Distribution plots
   - Feature correlations
   - Graph statistics

5. **cli.py** - Unified interface
   - Easy access to all functions
   - Command-line interface

6. **quick_start.py** - Get started fast
   - Dependency checker
   - Quick analysis
   - Fast training demo

7. **requirements.txt** - Dependencies
8. **README.md** - Complete guide (13KB!)

## 🎓 Usage Examples

### Train Model
```bash
# Basic training
python dead_code_detector.py

# With custom threshold
python cli.py train --threshold 3 --epochs 50
```

### Make Predictions
```bash
# Run inference
python inference.py

# Or with CLI
python cli.py predict --model dead_code_detector.pth
```

### Visualize Data
```bash
# Analyze your callgraph
python visualize_data.py

# Or with CLI
python cli.py visualize
```

### Compare Models
```bash
# Test different architectures
python cli.py compare
```

## 🏗️ Model Architecture

**Default MLP (Recommended for Start):**
```
Input (10 features)
    ↓
Dense(64) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Dense(32) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Dense(16) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Output(2) - Binary classification
```

**Parameters**: ~5,000 (lightweight!)

## 📊 Features Extracted (10 total)

1. **uses** - Number of times function is called
2. **num_calls** - Number of functions this calls
3. **in_degree** - How many functions call this
4. **out_degree** - How many this calls (graph)
5. **pagerank** - PageRank centrality score
6. **func_length** - Length of function name
7. **has_number** - Contains digits (0/1)
8. **has_underscore** - Contains underscore (0/1)
9. **is_internal** - Internal function (0/1)
10. **has_sqlite_prefix** - Starts with 'sqlite3' (0/1)

## 🎯 Expected Results

**Target Performance:**
- Accuracy: 75-85%
- F1-Score: >0.75
- ROC-AUC: >0.80

**Why This Works:**
- Clear features (usage patterns)
- Balanced dataset
- Simple binary classification
- Graph structure available

## 🔧 Tuning Tips

### 1. Adjust Threshold
```python
THRESHOLD = 2  # Change to 1, 3, 4, or 5
```
- Lower threshold → More functions labeled as "rarely used"
- Higher threshold → Stricter definition of "frequently used"

### 2. Model Size
```python
# Larger model
hidden_dims = [128, 64, 32, 16]

# Smaller model (faster)
hidden_dims = [32, 16, 8]
```

### 3. Regularization
```python
# More dropout (reduce overfitting)
dropout = 0.5

# Less dropout (allow more complexity)
dropout = 0.2
```

### 4. Learning Rate
```python
# Slower learning (more stable)
lr = 0.0001

# Faster learning (less stable)
lr = 0.01
```

## 📈 Next Steps

1. **Run quick_start.py** - See your data
2. **Run dead_code_detector.py** - Train full model
3. **Check training_results.png** - Visualize performance
4. **Run inference.py** - Make predictions
5. **Tune hyperparameters** - Improve results
6. **Try advanced models** - GNN, Transformer, etc.
7. **Deploy** - Use in your workflow

## 🐛 Common Issues

### Low Accuracy?
- Check threshold (try 1, 2, 3, 4, 5)
- Increase model size
- Train longer (more epochs)
- Add more features

### Overfitting?
- Increase dropout (0.4-0.5)
- Add weight decay
- Reduce model size
- Use early stopping (already included)

### Slow Training?
- Reduce model size
- Increase batch size
- Use simpler model
- Enable GPU (if available)

## 💡 Pro Tips

✅ Start with default settings  
✅ Check visualizations first  
✅ Validate predictions manually  
✅ Experiment with threshold  
✅ Use cross-validation  
✅ Track experiments  
✅ Read the full README.md  

## 📚 Resources

- **Full Documentation**: README.md (13KB guide)
- **PyTorch Docs**: https://pytorch.org
- **Scikit-learn**: https://scikit-learn.org

## 🎉 You're Ready!

Everything is set up. Just run:
```bash
python quick_start.py
```

Good luck! 🚀
