import argparse
import numpy as np
import torch
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve

import matplotlib.pyplot as plt

from dead_code_detector import CallGraphParser, Trainer
from alternative_models import create_model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def plot_results(history, y_true, y_pred, y_probs, save_path,
                 class_names=('Frequently Used', 'Rarely Used')):
    """plots: loss/acc curves + confusion matrix + ROC."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Accuracy
    axes[0, 1].plot(history['train_acc'], label='Train Acc')
    axes[0, 1].plot(history['val_acc'], label='Val Acc')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    im = axes[1, 0].imshow(cm, interpolation='nearest')
    axes[1, 0].set_title('Confusion Matrix')
    axes[1, 0].set_xlabel('Predicted')
    axes[1, 0].set_ylabel('Actual')
    axes[1, 0].set_xticks([0, 1])
    axes[1, 0].set_yticks([0, 1])
    axes[1, 0].set_xticklabels(class_names)
    axes[1, 0].set_yticklabels(class_names)

    for i in range(2):
        for j in range(2):
            axes[1, 0].text(j, i, str(cm[i, j]), ha='center', va='center',
                            color='white' if cm[i, j] > cm.max() / 2 else 'black')

    plt.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    auc = roc_auc_score(y_true, y_probs)
    axes[1, 1].plot(fpr, tpr, label=f'ROC (AUC = {auc:.4f})')
    axes[1, 1].plot([0, 1], [0, 1], 'k--')
    axes[1, 1].set_title('ROC Curve')
    axes[1, 1].set_xlabel('False Positive Rate')
    axes[1, 1].set_ylabel('True Positive Rate')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"\nPlots saved as '{save_path}'")


class SeqDataset(torch.utils.data.Dataset):
    def __init__(self, X_seq, y):
        self.X = torch.tensor(X_seq, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--callgraph", default="callgraph.txt")
    ap.add_argument("--threshold", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seq_mode", choices=["tokens", "groups"], default="groups",
                    help="tokens: (batch, 9, 1); groups: (batch, 3, 3)")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Step 1: Parse callgraph
    parser = CallGraphParser(args.callgraph)
    parser.parse()
    print(f"Parsed {len(parser.function_data)} functions")

    # Step 2: Extract features (prints dataset statistics + PageRank)
    df = parser.extract_features(threshold=args.threshold)

    # Step 3: Prepare data (same leakage-free columns)
    feature_columns = [
        "num_calls", "in_degree", "out_degree", "pagerank",
        "func_length", "has_number", "has_underscore", "is_internal",
        "has_sqlite_prefix"
    ]

    X = df[feature_columns].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X).astype(np.float32)

    # Identical split style
    X_temp, X_test, y_temp, y_test = train_test_split(
        Xs, y, test_size=0.2, random_state=args.seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.2, random_state=args.seed, stratify=y_temp
    )

    print("\nData split:")
    print(f"Training set: {len(y_train)} samples")
    print(f"Validation set: {len(y_val)} samples")
    print(f"Test set: {len(y_test)} samples")

    # Serialize into a real sequence
    if args.seq_mode == "tokens":
        X_train = X_train.reshape(len(X_train), 9, 1)
        X_val   = X_val.reshape(len(X_val), 9, 1)
        X_test  = X_test.reshape(len(X_test), 9, 1)
        input_dim = 1
    else:
        X_train = X_train.reshape(len(X_train), 3, 3)
        X_val   = X_val.reshape(len(X_val), 3, 3)
        X_test  = X_test.reshape(len(X_test), 3, 3)
        input_dim = 3

    train_loader = torch.utils.data.DataLoader(SeqDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader   = torch.utils.data.DataLoader(SeqDataset(X_val, y_val), batch_size=32, shuffle=False)
    test_loader  = torch.utils.data.DataLoader(SeqDataset(X_test, y_test), batch_size=32, shuffle=False)

    # Step 4: Create model (Transformer)
    model = create_model("transformer", input_dim=input_dim).to(device)

    print("\nModel architecture:")
    print(model)
    total, trainable = count_params(model)
    print(f"\nTotal parameters: {total:,}")

    # Step 5: Train (Trainer already prints baseline-style logs)
    trainer = Trainer(model, device=device)
    trainer.fit(train_loader, val_loader, epochs=args.epochs, lr=args.lr)

    # Step 6: Evaluate
    print("\n" + "="*50)
    print("FINAL EVALUATION ON TEST SET")
    print("="*50 + "\n")

    y_true, y_pred, y_probs = trainer.evaluate(test_loader)

    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=["Frequently Used", "Rarely Used"], digits=4))
    print(f"\nROC-AUC Score: {roc_auc_score(y_true, y_probs):.4f}")

    # Plots (baseline-style)
    plot_results(trainer.history, y_true, y_pred, y_probs, save_path="training_results_transformer.png")

    # Save model
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "scaler": scaler,
            "feature_columns": feature_columns,
            "threshold": args.threshold,
            "seq_mode": args.seq_mode,
            "input_dim": input_dim,
        },
        "transformer_dead_code_detector.pth",
    )
    print("\nModel saved as 'transformer_dead_code_detector.pth'")

    # Example predictions (same formatting as baseline)
    print("\n" + "="*50)
    print("EXAMPLE PREDICTIONS")
    print("="*50)

    rarely_used = df[df['label'] == 1].head(5)
    frequently_used = df[df['label'] == 0].head(5)

    for _, row in rarely_used.iterrows():
        print(f"\n✗ {row['function_name']}")
        print(f"  Uses: {row['uses']}, Calls: {row['num_calls']}, Label: Rarely Used")

    for _, row in frequently_used.iterrows():
        print(f"\n✓ {row['function_name']}")
        print(f"  Uses: {row['uses']}, Calls: {row['num_calls']}, Label: Frequently Used")

    print("\n" + "="*50)
    print("Training complete!")
    print("="*50)


if __name__ == "__main__":
    main()
