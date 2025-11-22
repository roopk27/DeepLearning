"""
Alternative Deep Learning Architectures for Dead Code Detection
Includes: LSTM, GNN (Graph Neural Network), and Transformer models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from torch_geometric.data import Data, Batch


class LSTMClassifier(nn.Module):
    """
    LSTM-based classifier treating features as a sequence
    Useful if you want to model temporal dependencies in code
    """
    
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.3):
        super(LSTMClassifier, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 32)  # *2 for bidirectional
        self.fc2 = nn.Linear(32, 2)
        
    def forward(self, x):
        # Reshape: (batch, features) -> (batch, seq_len=1, features)
        x = x.unsqueeze(1)
        
        # LSTM forward
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Take the last output
        x = lstm_out[:, -1, :]
        x = self.dropout(x)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


class TransformerClassifier(nn.Module):
    """
    Transformer-based classifier with self-attention
    Good for capturing complex feature interactions
    """
    
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dropout=0.3):
        super(TransformerClassifier, self).__init__()
        
        self.input_projection = nn.Linear(input_dim, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, 32)
        self.fc2 = nn.Linear(32, 2)
        
    def forward(self, x):
        # Project input to d_model dimensions
        x = self.input_projection(x)
        
        # Add sequence dimension
        x = x.unsqueeze(1)  # (batch, 1, d_model)
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Take mean over sequence (or use CLS token approach)
        x = x.mean(dim=1)
        
        # Classification head
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


class GNNClassifier(nn.Module):
    """
    Graph Neural Network for callgraph-based classification
    Uses the actual graph structure of function calls
    
    Note: Requires torch_geometric library
    """
    
    def __init__(self, input_dim, hidden_dim=64, num_layers=3, dropout=0.3):
        super(GNNClassifier, self).__init__()
        
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.fc2 = nn.Linear(32, 2)
        
    def forward(self, x, edge_index, batch=None):
        # Project input features
        x = self.input_projection(x)
        
        # Graph convolutions
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Global pooling (if batch is provided)
        if batch is not None:
            x = global_mean_pool(x, batch)
        
        # Classification
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


class GATClassifier(nn.Module):
    """
    Graph Attention Network (GAT) for callgraph classification
    Uses attention mechanism to weigh the importance of different neighbors
    """
    
    def __init__(self, input_dim, hidden_dim=64, num_heads=4, num_layers=3, dropout=0.3):
        super(GATClassifier, self).__init__()
        
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                self.convs.append(GATConv(hidden_dim, hidden_dim, heads=num_heads, dropout=dropout))
            else:
                self.convs.append(GATConv(hidden_dim * num_heads, hidden_dim, 
                                         heads=num_heads, dropout=dropout))
        
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * num_heads, 32)
        self.fc2 = nn.Linear(32, 2)
        
    def forward(self, x, edge_index, batch=None):
        x = self.input_projection(x)
        
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.elu(x)
                x = self.dropout(x)
        
        if batch is not None:
            x = global_mean_pool(x, batch)
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


class ResidualBlock(nn.Module):
    """Residual block for deeper networks"""
    
    def __init__(self, dim, dropout=0.3):
        super(ResidualBlock, self).__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        residual = x
        
        out = self.fc1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        out = self.fc2(out)
        out = self.bn2(out)
        
        out += residual
        out = F.relu(out)
        
        return out


class ResNetClassifier(nn.Module):
    """
    ResNet-style classifier with residual connections
    Good for very deep networks
    """
    
    def __init__(self, input_dim, hidden_dim=64, num_blocks=3, dropout=0.3):
        super(ResNetClassifier, self).__init__()
        
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)
        ])
        
        self.fc = nn.Linear(hidden_dim, 2)
        
    def forward(self, x):
        x = self.input_projection(x)
        x = F.relu(x)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.fc(x)
        return x


class EnsembleClassifier(nn.Module):
    """
    Ensemble of multiple models for better predictions
    """
    
    def __init__(self, models):
        super(EnsembleClassifier, self).__init__()
        self.models = nn.ModuleList(models)
        
    def forward(self, x):
        outputs = []
        for model in self.models:
            outputs.append(model(x))
        
        # Average the predictions
        ensemble_output = torch.stack(outputs).mean(dim=0)
        return ensemble_output


class AttentionClassifier(nn.Module):
    """
    Custom attention-based classifier
    Uses self-attention over features
    """
    
    def __init__(self, input_dim, hidden_dim=64, num_heads=4, dropout=0.3):
        super(AttentionClassifier, self).__init__()
        
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.fc2 = nn.Linear(32, 2)
        
    def forward(self, x):
        # Project and add batch dimension
        x = self.input_projection(x)
        x = x.unsqueeze(1)  # (batch, 1, hidden_dim)
        
        # Self-attention
        attn_output, _ = self.attention(x, x, x)
        x = self.layer_norm(x + attn_output)
        
        # Remove sequence dimension
        x = x.squeeze(1)
        
        # Classification
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


def create_model(model_type, input_dim, **kwargs):
    """
    Factory function to create different model architectures
    
    Args:
        model_type: str, one of ['mlp', 'lstm', 'transformer', 'gnn', 'gat', 'resnet', 'attention']
        input_dim: int, number of input features
        **kwargs: additional arguments for specific models
    
    Returns:
        model: PyTorch model
    """
    
    models = {
        'lstm': LSTMClassifier,
        'transformer': TransformerClassifier,
        'gnn': GNNClassifier,
        'gat': GATClassifier,
        'resnet': ResNetClassifier,
        'attention': AttentionClassifier
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(models.keys())}")
    
    model_class = models[model_type]
    return model_class(input_dim, **kwargs)


# Example usage
if __name__ == "__main__":
    # Test different architectures
    input_dim = 10
    batch_size = 32
    
    # Create dummy input
    x = torch.randn(batch_size, input_dim)
    
    print("Testing different model architectures:\n")
    
    # Test LSTM
    model = create_model('lstm', input_dim)
    output = model(x)
    print(f"LSTM output shape: {output.shape}")
    
    # Test Transformer
    model = create_model('transformer', input_dim)
    output = model(x)
    print(f"Transformer output shape: {output.shape}")
    
    # Test ResNet
    model = create_model('resnet', input_dim)
    output = model(x)
    print(f"ResNet output shape: {output.shape}")
    
    # Test Attention
    model = create_model('attention', input_dim)
    output = model(x)
    print(f"Attention output shape: {output.shape}")
    
    print("\nAll models working correctly!")
