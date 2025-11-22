"""
Inference Script: Use trained model to predict dead/rarely-used code
"""

import torch
import numpy as np
import pandas as pd
from dead_code_detector import CallGraphParser, DeadCodeClassifier
import argparse


class CodePredictor:
    """Make predictions on new functions"""
    
    def __init__(self, model_path='dead_code_detector.pth'):
        """Load trained model"""
        print(f"Loading model from {model_path}...")
        
        checkpoint = torch.load(model_path, map_location='cpu')
        
        self.scaler = checkpoint['scaler']
        self.feature_columns = checkpoint['feature_columns']
        self.threshold = checkpoint['threshold']
        
        # Recreate model
        input_dim = len(self.feature_columns)
        self.model = DeadCodeClassifier(input_dim=input_dim)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print("Model loaded successfully!")
    
    def predict(self, features_df):
        """
        Predict if functions are rarely used
        
        Args:
            features_df: DataFrame with features
        
        Returns:
            predictions: array of predictions (0 or 1)
            probabilities: array of probabilities for class 1
        """
        # Extract features in correct order
        X = features_df[self.feature_columns].values
        
        # Normalize
        X_scaled = self.scaler.transform(X)
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X_scaled)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            _, predictions = outputs.max(1)
        
        return predictions.numpy(), probabilities[:, 1].numpy()
    
    def analyze_callgraph(self, callgraph_path):
        """Analyze a complete callgraph"""
        print(f"\nAnalyzing callgraph: {callgraph_path}")
        
        # Parse callgraph
        parser = CallGraphParser(callgraph_path)
        parser.parse()
        df = parser.extract_features(threshold=self.threshold)
        
        # Make predictions
        predictions, probabilities = self.predict(df)
        
        # Add predictions to dataframe
        df['predicted_label'] = predictions
        df['probability_rarely_used'] = probabilities
        
        # Analyze results
        print("\n" + "="*60)
        print("PREDICTION SUMMARY")
        print("="*60)
        
        n_rarely_used = (predictions == 1).sum()
        n_frequently_used = (predictions == 0).sum()
        
        print(f"\nTotal functions: {len(df)}")
        print(f"Predicted rarely used: {n_rarely_used} ({n_rarely_used/len(df)*100:.1f}%)")
        print(f"Predicted frequently used: {n_frequently_used} ({n_frequently_used/len(df)*100:.1f}%)")
        
        # Show high confidence predictions
        print("\n" + "="*60)
        print("HIGH CONFIDENCE RARELY-USED CODE (prob > 0.90)")
        print("="*60)
        
        high_conf_rarely = df[df['probability_rarely_used'] > 0.90].sort_values(
            'probability_rarely_used', ascending=False
        ).head(20)
        
        for idx, row in high_conf_rarely.iterrows():
            print(f"\n📍 {row['function_name']}")
            print(f"   Probability: {row['probability_rarely_used']:.3f}")
            print(f"   Uses: {row['uses']}, Calls: {row['num_calls']}")
        
        # Show borderline cases
        print("\n" + "="*60)
        print("BORDERLINE CASES (prob 0.4-0.6)")
        print("="*60)
        
        borderline = df[
            (df['probability_rarely_used'] > 0.4) & 
            (df['probability_rarely_used'] < 0.6)
        ].head(10)
        
        for idx, row in borderline.iterrows():
            print(f"\n❓ {row['function_name']}")
            print(f"   Probability: {row['probability_rarely_used']:.3f}")
            print(f"   Uses: {row['uses']}, Calls: {row['num_calls']}")
        
        return df
    
    def predict_single_function(self, function_data):
        """
        Predict for a single function
        
        Args:
            function_data: dict with feature values
        """
        df = pd.DataFrame([function_data])
        predictions, probabilities = self.predict(df)
        
        return predictions[0], probabilities[0]


def main():
    parser = argparse.ArgumentParser(description='Predict dead/rarely-used code')
    parser.add_argument('--callgraph', type=str, default='callgraph.txt',
                       help='Path to callgraph file')
    parser.add_argument('--model', type=str, default='dead_code_detector.pth',
                       help='Path to trained model')
    parser.add_argument('--output', type=str, default='predictions.csv',
                       help='Output CSV file')
    parser.add_argument('--threshold', type=float, default=0.7,
                       help='Probability threshold for flagging rarely-used code')
    
    args = parser.parse_args()
    
    # Load predictor
    predictor = CodePredictor(args.model)
    
    # Analyze callgraph
    df = predictor.analyze_callgraph(args.callgraph)
    
    # Flag functions for review
    print("\n" + "="*60)
    print(f"FUNCTIONS TO REVIEW (prob > {args.threshold})")
    print("="*60)
    
    to_review = df[df['probability_rarely_used'] > args.threshold].sort_values(
        'probability_rarely_used', ascending=False
    )
    
    print(f"\nFound {len(to_review)} functions to review:")
    for idx, row in to_review.head(50).iterrows():
        status = "🔴 HIGH" if row['probability_rarely_used'] > 0.9 else "🟡 MEDIUM"
        print(f"{status} | {row['function_name']:50s} | "
              f"Prob: {row['probability_rarely_used']:.3f} | "
              f"Uses: {row['uses']:3d}")
    
    # Save results
    df.to_csv(args.output, index=False)
    print(f"\n✅ Results saved to {args.output}")
    
    # Summary statistics
    print("\n" + "="*60)
    print("STATISTICS BY ACTUAL USAGE")
    print("="*60)
    
    usage_groups = df.groupby('uses').agg({
        'probability_rarely_used': ['mean', 'std', 'count']
    }).round(3)
    
    print(usage_groups.head(20))
    
    print("\n" + "="*60)
    print("Done!")
    print("="*60)


if __name__ == "__main__":
    main()
