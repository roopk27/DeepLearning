#!/usr/bin/env python3
"""
Quick Start Script - Get up and running in minutes!
This script will:
1. Check dependencies
2. Visualize your data
3. Train a simple model
4. Show results
"""

import sys
import subprocess


def check_dependencies():
    """Check if required packages are installed"""
    print("🔍 Checking dependencies...")
    
    required = {
        'torch': 'torch',
        'numpy': 'numpy',
        'pandas': 'pandas',
        'sklearn': 'scikit-learn',
        'networkx': 'networkx',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn'
    }
    
    missing = []
    for module, package in required.items():
        try:
            __import__(module)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} (missing)")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("\nInstall them with:")
        print(f"pip install {' '.join(missing)} --break-system-packages")
        return False
    
    print("\n✅ All dependencies installed!")
    return True


def quick_analysis():
    """Run a quick data analysis"""
    print("\n" + "="*60)
    print("📊 QUICK DATA ANALYSIS")
    print("="*60)
    
    from dead_code_detector import CallGraphParser
    
    parser = CallGraphParser('/home/roop27/dLProj/callgraph.txt')
    parser.parse()
    df = parser.extract_features(threshold=2)
    
    print(f"\n📈 Dataset Overview:")
    print(f"  Total functions: {len(df)}")
    print(f"  Rarely used (≤2 uses): {(df['label']==1).sum()} "
          f"({(df['label']==1).sum()/len(df)*100:.1f}%)")
    print(f"  Frequently used (>2 uses): {(df['label']==0).sum()} "
          f"({(df['label']==0).sum()/len(df)*100:.1f}%)")
    
    print(f"\n📊 Usage Statistics:")
    print(f"  Min uses: {df['uses'].min()}")
    print(f"  Max uses: {df['uses'].max()}")
    print(f"  Mean uses: {df['uses'].mean():.2f}")
    print(f"  Median uses: {df['uses'].median():.0f}")
    
    print(f"\n🔝 Top 5 Most Used Functions:")
    top5 = df.nlargest(5, 'uses')[['function_name', 'uses']]
    for idx, row in top5.iterrows():
        print(f"  • {row['function_name']:40s} ({row['uses']:3d} uses)")
    
    dead = df[df['uses'] == 0]
    if len(dead) > 0:
        print(f"\n💀 Dead Code (0 uses): {len(dead)} functions")
        for idx, row in dead.head().iterrows():
            print(f"  • {row['function_name']}")
    
    return df


def quick_train():
    """Train a lightweight model quickly"""
    print("\n" + "="*60)
    print("🎓 QUICK TRAINING (Fast Mode)")
    print("="*60)
    print("\nThis will train a small model for ~20 epochs")
    print("(For full training, run: python dead_code_detector.py)\n")
    
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score
    import numpy as np
    
    from dead_code_detector import CallGraphParser, DeadCodeClassifier, CodeDataset, Trainer
    
    # Parse data
    parser = CallGraphParser('/home/roop27/dLProj/callgraph.txt')
    parser.parse()
    df = parser.extract_features(threshold=2)
    
    # Prepare data
    feature_columns = ['uses', 'num_calls', 'in_degree', 'out_degree', 'pagerank',
                      'func_length', 'has_number', 'has_underscore', 'is_internal',
                      'has_sqlite_prefix']
    
    X = df[feature_columns].values
    y = df['label'].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Create small model
    train_dataset = CodeDataset(X_train, y_train)
    test_dataset = CodeDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    input_dim = X_train.shape[1]
    model = DeadCodeClassifier(input_dim=input_dim, hidden_dims=[32, 16], dropout=0.3)
    
    # Quick training
    trainer = Trainer(model)
    
    print("Training...")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(20):
        train_loss, train_acc = trainer.train_epoch(train_loader, optimizer, criterion)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/20 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
    
    # Evaluate
    print("\n📊 Evaluation:")
    y_true, y_pred, y_probs = trainer.evaluate(test_loader)
    
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  F1-Score: {f1:.4f}")
    
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n  Confusion Matrix:")
    print(f"    Predicted:  Freq  Rare")
    print(f"    Frequent:   {cm[0][0]:4d}  {cm[0][1]:4d}")
    print(f"    Rare:       {cm[1][0]:4d}  {cm[1][1]:4d}")
    
    return accuracy


def main():
    """Main quick start function"""
    print("="*60)
    print("🚀 DEAD CODE DETECTOR - QUICK START")
    print("="*60)
    print("\nThis script will get you started quickly!")
    print("For full functionality, see README.md\n")
    
    # Step 1: Check dependencies
    if not check_dependencies():
        print("\n❌ Please install missing dependencies first.")
        return
    
    # Step 2: Quick analysis
    df = quick_analysis()
    
    # Step 3: Ask if user wants to train
    print("\n" + "="*60)
    response = input("\nWould you like to train a quick model? (y/n): ").lower()
    
    if response == 'y' or response == 'yes':
        accuracy = quick_train()
        
        if accuracy > 0.75:
            print("\n🎉 Great results! Your model is performing well!")
        else:
            print("\n💡 Model trained, but accuracy could be improved.")
            print("   Try running: python dead_code_detector.py")
    
    # Final instructions
    print("\n" + "="*60)
    print("🎯 NEXT STEPS")
    print("="*60)
    print("\n1. Full training:")
    print("   python dead_code_detector.py")
    print("\n2. Visualize data:")
    print("   python visualize_data.py")
    print("\n3. Make predictions:")
    print("   python inference.py")
    print("\n4. Compare models:")
    print("   python cli.py compare")
    print("\n5. Read the guide:")
    print("   cat README.md")
    
    print("\n" + "="*60)
    print("✅ Quick start complete!")
    print("="*60)


if __name__ == "__main__":
    main()
