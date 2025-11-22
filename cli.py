#!/usr/bin/env python3
"""
Dead Code Detector - Unified Command Line Interface

This script provides easy access to all functionalities:
- Data visualization
- Model training
- Inference
- Model comparison
"""

import argparse
import sys
import os


def visualize_data(args):
    """Run data visualization"""
    print("\n🔍 Running Data Visualization...")
    from visualize_data import main as viz_main
    viz_main()


def train_model(args):
    """Train the model"""
    print("\n🎓 Training Model...")
    
    # Set parameters from args
    os.environ['THRESHOLD'] = str(args.threshold)
    os.environ['EPOCHS'] = str(args.epochs)
    os.environ['BATCH_SIZE'] = str(args.batch_size)
    os.environ['LEARNING_RATE'] = str(args.learning_rate)
    
    from dead_code_detector import main as train_main
    train_main()


def run_inference(args):
    """Run inference on callgraph"""
    print("\n🔮 Running Inference...")
    
    from inference import CodePredictor
    
    predictor = CodePredictor(args.model)
    df = predictor.analyze_callgraph(args.callgraph)
    
    # Save results
    df.to_csv(args.output, index=False)
    print(f"\n✅ Predictions saved to {args.output}")


def compare_models(args):
    """Compare different model architectures"""
    print("\n📊 Comparing Model Architectures...")
    
    from dead_code_detector import CallGraphParser, CodeDataset, Trainer
    from alternative_models import create_model
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader
    import numpy as np
    import torch
    
    # Parse data
    parser = CallGraphParser(args.callgraph)
    parser.parse()
    df = parser.extract_features(threshold=args.threshold)
    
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
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    # Create datasets
    train_dataset = CodeDataset(X_train, y_train)
    val_dataset = CodeDataset(X_val, y_val)
    test_dataset = CodeDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Models to compare
    model_configs = {
        'lstm': {'hidden_dim': 64, 'num_layers': 2},
        'transformer': {'d_model': 64, 'nhead': 4},
        'resnet': {'hidden_dim': 64, 'num_blocks': 3},
        'attention': {'hidden_dim': 64, 'num_heads': 4}
    }
    
    results = {}
    input_dim = X_train.shape[1]
    
    for model_name, config in model_configs.items():
        print(f"\n{'='*60}")
        print(f"Training {model_name.upper()} model...")
        print(f"{'='*60}")
        
        try:
            model = create_model(model_name, input_dim, **config)
            trainer = Trainer(model)
            
            # Quick training (fewer epochs for comparison)
            trainer.fit(train_loader, val_loader, epochs=30, lr=0.001)
            
            # Evaluate
            y_true, y_pred, y_probs = trainer.evaluate(test_loader)
            
            from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
            
            accuracy = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred)
            auc = roc_auc_score(y_true, y_probs)
            
            results[model_name] = {
                'accuracy': accuracy,
                'f1_score': f1,
                'roc_auc': auc
            }
            
            print(f"\n✅ {model_name.upper()} Results:")
            print(f"   Accuracy: {accuracy:.4f}")
            print(f"   F1-Score: {f1:.4f}")
            print(f"   ROC-AUC:  {auc:.4f}")
            
        except Exception as e:
            print(f"❌ Error training {model_name}: {e}")
            results[model_name] = None
    
    # Summary
    print("\n" + "="*60)
    print("MODEL COMPARISON SUMMARY")
    print("="*60)
    print(f"\n{'Model':<15} {'Accuracy':<12} {'F1-Score':<12} {'ROC-AUC':<12}")
    print("-"*60)
    
    for model_name, metrics in results.items():
        if metrics:
            print(f"{model_name:<15} {metrics['accuracy']:<12.4f} "
                  f"{metrics['f1_score']:<12.4f} {metrics['roc_auc']:<12.4f}")
        else:
            print(f"{model_name:<15} {'FAILED':<12} {'FAILED':<12} {'FAILED':<12}")
    
    print("\n" + "="*60)


def show_examples(args):
    """Show example predictions"""
    print("\n📝 Showing Example Predictions...")
    
    from inference import CodePredictor
    from dead_code_detector import CallGraphParser
    
    predictor = CodePredictor(args.model)
    
    parser = CallGraphParser(args.callgraph)
    parser.parse()
    df = parser.extract_features(threshold=2)
    
    predictions, probabilities = predictor.predict(df)
    df['predicted_label'] = predictions
    df['probability'] = probabilities
    
    print("\n" + "="*60)
    print("HIGH CONFIDENCE RARELY-USED CODE")
    print("="*60)
    
    rarely_used = df[df['probability'] > 0.9].nlargest(10, 'probability')
    for idx, row in rarely_used.iterrows():
        print(f"\n🔴 {row['function_name']}")
        print(f"   Probability: {row['probability']:.3f}")
        print(f"   Actual uses: {row['uses']}")
        print(f"   Num calls: {row['num_calls']}")
    
    print("\n" + "="*60)
    print("HIGH CONFIDENCE FREQUENTLY-USED CODE")
    print("="*60)
    
    frequently_used = df[df['probability'] < 0.1].nsmallest(10, 'probability')
    for idx, row in frequently_used.iterrows():
        print(f"\n🟢 {row['function_name']}")
        print(f"   Probability: {row['probability']:.3f}")
        print(f"   Actual uses: {row['uses']}")
        print(f"   Num calls: {row['num_calls']}")


def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(
        description='Dead Code Detector - Deep Learning for Code Analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Visualize data
  python cli.py visualize
  
  # Train model
  python cli.py train --threshold 2 --epochs 100
  
  # Run inference
  python cli.py predict --model dead_code_detector.pth
  
  # Compare models
  python cli.py compare
  
  # Show examples
  python cli.py examples
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Visualize command
    viz_parser = subparsers.add_parser('visualize', help='Visualize callgraph data')
    viz_parser.set_defaults(func=visualize_data)
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--threshold', type=int, default=2,
                             help='Usage threshold for labeling (default: 2)')
    train_parser.add_argument('--epochs', type=int, default=100,
                             help='Number of training epochs (default: 100)')
    train_parser.add_argument('--batch-size', type=int, default=32,
                             help='Batch size (default: 32)')
    train_parser.add_argument('--learning-rate', type=float, default=0.001,
                             help='Learning rate (default: 0.001)')
    train_parser.set_defaults(func=train_model)
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Run inference')
    predict_parser.add_argument('--callgraph', type=str,
                               default='callgraph.txt',
                               help='Path to callgraph file')
    predict_parser.add_argument('--model', type=str,
                               default='dead_code_detector.pth',
                               help='Path to trained model')
    predict_parser.add_argument('--output', type=str,
                               default='predictions.csv',
                               help='Output CSV file')
    predict_parser.set_defaults(func=run_inference)
    
    # Compare command
    compare_parser = subparsers.add_parser('compare', help='Compare model architectures')
    compare_parser.add_argument('--callgraph', type=str,
                               default='callgraph.txt',
                               help='Path to callgraph file')
    compare_parser.add_argument('--threshold', type=int, default=2,
                               help='Usage threshold for labeling (default: 2)')
    compare_parser.set_defaults(func=compare_models)
    
    # Examples command
    examples_parser = subparsers.add_parser('examples', help='Show example predictions')
    examples_parser.add_argument('--callgraph', type=str,
                                default='callgraph.txt',
                                help='Path to callgraph file')
    examples_parser.add_argument('--model', type=str,
                                default='dead_code_detector.pth',
                                help='Path to trained model')
    examples_parser.set_defaults(func=show_examples)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Welcome message
    print("="*60)
    print("🚀 Dead Code Detector - Deep Learning Edition")
    print("="*60)
    
    # Run the selected command
    args.func(args)
    
    print("\n" + "="*60)
    print("✅ Command completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
