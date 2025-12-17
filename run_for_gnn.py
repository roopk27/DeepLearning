import argparse
import numpy as np
import torch
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve

import matplotlib.pyplot as plt

from dead_code_detector import CallGraphParser
from alternative_models import create_model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def plot_results(history, y_true, y_pred, y_probs, save_path,
                 class_names=('Frequently Used', 'Rarely Used')):
    """plots: loss/acc curves + confusion matrix + ROC."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(history['train_acc'], label='Train Acc')
    axes[0, 1].plot(history['val_acc'], label='Val Acc')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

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


def build_edge_index(nx_graph, name_to_idx, undirected=True):
    edges = []
    for u, v in nx_graph.edges():
        if u in name_to_idx and v in name_to_idx:
            ui, vi = name_to_idx[u], name_to_idx[v]
            edges.append((ui, vi))
            if undirected:
                edges.append((vi, ui))
    if not edges:
        edges = [(0, 0)]
    return torch.tensor(edges, dtype=torch.long).t().contiguous()  # (2, E)


def make_masks(n, y, seed=42, test_size=0.2, val_size=0.2):
    idx = np.arange(n)
    idx_temp, idx_test, y_temp, _ = train_test_split(
        idx, y, test_size=test_size, random_state=seed, stratify=y
    )
    idx_train, idx_val, _, _ = train_test_split(
        idx_temp, y_temp, test_size=val_size, random_state=seed, stratify=y_temp
    )

    train_mask = torch.zeros(n, dtype=torch.bool); train_mask[idx_train] = True
    val_mask = torch.zeros(n, dtype=torch.bool);   val_mask[idx_val] = True
    test_mask = torch.zeros(n, dtype=torch.bool);  test_mask[idx_test] = True
    return train_mask, val_mask, test_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--callgraph", default="callgraph.txt")
    ap.add_argument("--threshold", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--num_layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--directed", action="store_true", help="use directed edges (default: make undirected)")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Step 1: Parse callgraph
    parser = CallGraphParser(args.callgraph)
    parser.parse()
    print(f"Parsed {len(parser.function_data)} functions")

    # Step 2: Extract features 
    df = parser.extract_features(threshold=args.threshold)

    # Step 3: Prepare data 
    feature_columns = [
        "num_calls", "in_degree", "out_degree", "pagerank",
        "func_length", "has_number", "has_underscore", "is_internal",
        "has_sqlite_prefix"
    ]

    X = df[feature_columns].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X).astype(np.float32)

    # Step 4: Build edge_index aligned to df order
    func_names = df["function_name"].tolist()
    name_to_idx = {name: i for i, name in enumerate(func_names)}
    parser.graph.add_nodes_from(func_names)

    edge_index = build_edge_index(parser.graph, name_to_idx, undirected=not args.directed)

    # Step 5: Split (mask-based) 
    n = len(y)
    train_mask, val_mask, test_mask = make_masks(n, y, seed=args.seed)
    train_n = int(train_mask.sum().item())
    val_n = int(val_mask.sum().item())
    test_n = int(test_mask.sum().item())

    print("\nData split:")
    print(f"Training set: {train_n} samples")
    print(f"Validation set: {val_n} samples")
    print(f"Test set: {test_n} samples")

    x_all = torch.tensor(Xs, dtype=torch.float32).to(device)
    y_all = torch.tensor(y, dtype=torch.long).to(device)
    edge_index = edge_index.to(device)
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)
    test_mask = test_mask.to(device)

    # Step 6: Create model
    model = create_model(
        "gnn",
        input_dim=x_all.shape[1],
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    print("\nModel architecture:")
    print(model)
    total, _ = count_params(model)
    print(f"\nTotal parameters: {total:,}")

    # Loss weighting
    class_counts = torch.bincount(y_all[train_mask])
    weights = (1.0 / class_counts.float()).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # training history + early stopping
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None
    patience = 20
    patience_counter = 0

    print("\nStarting training...")

    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()

        logits = model(x_all, edge_index)
        train_loss = loss_fn(logits[train_mask], y_all[train_mask])
        train_loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            logits = model(x_all, edge_index)
            # losses
            val_loss = loss_fn(logits[val_mask], y_all[val_mask])

            # accuracies
            pred = logits.argmax(dim=1)
            train_acc = (pred[train_mask] == y_all[train_mask]).float().mean().item() * 100.0
            val_acc = (pred[val_mask] == y_all[val_mask]).float().mean().item() * 100.0

        history["train_loss"].append(float(train_loss.item()))
        history["val_loss"].append(float(val_loss.item()))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_acc))

        if epoch % 10 == 0:
            print(f"Epoch [{epoch}/{args.epochs}] "
                  f"Train Loss: {train_loss.item():.4f}, Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss.item():.4f}, Val Acc: {val_acc:.2f}%")

        # Early stopping on val acc 
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    print(f"\nBest validation accuracy: {best_val_acc:.2f}%")
    if best_state is not None:
        model.load_state_dict(best_state)

    # Step 7: Evaluate
    print("\n" + "="*50)
    print("FINAL EVALUATION ON TEST SET")
    print("="*50 + "\n")

    model.eval()
    with torch.no_grad():
        logits = model(x_all, edge_index)
        probs = torch.softmax(logits, dim=1)[:, 1]
        pred = logits.argmax(dim=1)

    y_true = y_all[test_mask].cpu().numpy()
    y_pred = pred[test_mask].cpu().numpy()
    y_probs = probs[test_mask].cpu().numpy()

    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=["Frequently Used", "Rarely Used"], digits=4))
    print(f"\nROC-AUC Score: {roc_auc_score(y_true, y_probs):.4f}")

    # Plots (baseline-style)
    plot_results(history, y_true, y_pred, y_probs, save_path="training_results_gnn.png")

    # Save model
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "scaler": scaler,
            "feature_columns": feature_columns,
            "threshold": args.threshold,
            "directed_edges": bool(args.directed),
        },
        "gnn_dead_code_detector.pth",
    )
    print("\nModel saved as 'gnn_dead_code_detector.pth'")

    # Example predictions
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
