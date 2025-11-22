"""
Data Visualization and Exploratory Data Analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dead_code_detector import CallGraphParser
import networkx as nx


def plot_usage_distribution(df, save_path='usage_distribution.png'):
    """Plot distribution of function usage"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Usage histogram
    ax = axes[0, 0]
    ax.hist(df['uses'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Number of Uses', fontsize=12)
    ax.set_ylabel('Number of Functions', fontsize=12)
    ax.set_title('Distribution of Function Usage', fontsize=14, fontweight='bold')
    ax.axvline(2, color='red', linestyle='--', linewidth=2, label='Threshold=2')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Log scale
    ax = axes[0, 1]
    ax.hist(df['uses'], bins=50, color='coral', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Number of Uses', fontsize=12)
    ax.set_ylabel('Number of Functions (log scale)', fontsize=12)
    ax.set_title('Usage Distribution (Log Scale)', fontsize=14, fontweight='bold')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Label distribution
    ax = axes[1, 0]
    label_counts = df['label'].value_counts()
    colors = ['#2ecc71', '#e74c3c']
    wedges, texts, autotexts = ax.pie(label_counts, labels=['Frequently Used', 'Rarely Used'],
                                        autopct='%1.1f%%', colors=colors, startangle=90,
                                        textprops={'fontsize': 12})
    ax.set_title('Class Distribution', fontsize=14, fontweight='bold')
    
    # Plot 4: Cumulative distribution
    ax = axes[1, 1]
    sorted_uses = np.sort(df['uses'])
    cumulative = np.arange(1, len(sorted_uses) + 1) / len(sorted_uses) * 100
    ax.plot(sorted_uses, cumulative, linewidth=2, color='purple')
    ax.set_xlabel('Number of Uses', fontsize=12)
    ax.set_ylabel('Cumulative Percentage', fontsize=12)
    ax.set_title('Cumulative Distribution of Usage', fontsize=14, fontweight='bold')
    ax.axhline(50, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(2, color='red', linestyle='--', linewidth=2, label='Threshold=2')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Usage distribution plot saved: {save_path}")
    
    return fig


def plot_feature_correlations(df, save_path='feature_correlations.png'):
    """Plot feature correlation heatmap"""
    feature_cols = ['uses', 'num_calls', 'in_degree', 'out_degree', 'pagerank',
                    'func_length', 'has_number', 'has_underscore', 'is_internal',
                    'has_sqlite_prefix', 'label']
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    corr_matrix = df[feature_cols].corr()
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                ax=ax)
    
    ax.set_title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Correlation plot saved: {save_path}")
    
    return fig


def plot_feature_distributions(df, save_path='feature_distributions.png'):
    """Plot distributions of all features by label"""
    feature_cols = ['uses', 'num_calls', 'in_degree', 'out_degree', 'pagerank',
                    'func_length']
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 15))
    axes = axes.ravel()
    
    for idx, col in enumerate(feature_cols):
        ax = axes[idx]
        
        # Plot for each label
        df[df['label'] == 0][col].hist(bins=30, alpha=0.6, label='Frequently Used',
                                        color='green', ax=ax, density=True)
        df[df['label'] == 1][col].hist(bins=30, alpha=0.6, label='Rarely Used',
                                        color='red', ax=ax, density=True)
        
        ax.set_xlabel(col, fontsize=11)
        ax.set_ylabel('Density', fontsize=11)
        ax.set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Feature distributions plot saved: {save_path}")
    
    return fig


def plot_graph_statistics(graph, save_path='graph_statistics.png'):
    """Plot graph-level statistics"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Degree distribution
    ax = axes[0, 0]
    degrees = [d for n, d in graph.degree()]
    ax.hist(degrees, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Degree', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Node Degree Distribution', fontsize=14, fontweight='bold')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: In-degree vs Out-degree
    ax = axes[0, 1]
    in_degrees = [d for n, d in graph.in_degree()]
    out_degrees = [d for n, d in graph.out_degree()]
    ax.scatter(in_degrees, out_degrees, alpha=0.5, s=20)
    ax.set_xlabel('In-Degree', fontsize=12)
    ax.set_ylabel('Out-Degree', fontsize=12)
    ax.set_title('In-Degree vs Out-Degree', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Strongly connected components
    ax = axes[1, 0]
    try:
        sccs = list(nx.strongly_connected_components(graph))
        scc_sizes = [len(scc) for scc in sccs]
        ax.hist(scc_sizes, bins=30, color='coral', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Component Size', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Strongly Connected Components', fontsize=14, fontweight='bold')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
    except:
        ax.text(0.5, 0.5, 'SCC computation failed', ha='center', va='center')
    
    # Plot 4: PageRank distribution
    ax = axes[1, 1]
    try:
        pagerank = nx.pagerank(graph, max_iter=100)
        pr_values = list(pagerank.values())
        ax.hist(pr_values, bins=50, color='purple', alpha=0.7, edgecolor='black')
        ax.set_xlabel('PageRank', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('PageRank Distribution', fontsize=14, fontweight='bold')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
    except:
        ax.text(0.5, 0.5, 'PageRank computation failed', ha='center', va='center')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Graph statistics plot saved: {save_path}")
    
    return fig


def print_statistics(df):
    """Print comprehensive dataset statistics"""
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    
    print(f"\nTotal Functions: {len(df)}")
    print(f"Rarely Used (label=1): {(df['label']==1).sum()} ({(df['label']==1).sum()/len(df)*100:.1f}%)")
    print(f"Frequently Used (label=0): {(df['label']==0).sum()} ({(df['label']==0).sum()/len(df)*100:.1f}%)")
    
    print("\n" + "-"*60)
    print("USAGE STATISTICS")
    print("-"*60)
    print(f"Min uses: {df['uses'].min()}")
    print(f"Max uses: {df['uses'].max()}")
    print(f"Mean uses: {df['uses'].mean():.2f}")
    print(f"Median uses: {df['uses'].median():.2f}")
    print(f"Std uses: {df['uses'].std():.2f}")
    
    print("\n" + "-"*60)
    print("TOP 20 MOST USED FUNCTIONS")
    print("-"*60)
    top_used = df.nlargest(20, 'uses')[['function_name', 'uses', 'num_calls']]
    print(top_used.to_string(index=False))
    
    print("\n" + "-"*60)
    print("FUNCTIONS WITH 0 USES (DEAD CODE)")
    print("-"*60)
    dead_code = df[df['uses'] == 0][['function_name', 'num_calls']]
    if len(dead_code) > 0:
        print(dead_code.to_string(index=False))
    else:
        print("No functions with 0 uses found")
    
    print("\n" + "-"*60)
    print("FEATURE STATISTICS")
    print("-"*60)
    feature_cols = ['uses', 'num_calls', 'in_degree', 'out_degree', 'pagerank',
                    'func_length', 'has_number', 'has_underscore', 'is_internal',
                    'has_sqlite_prefix']
    print(df[feature_cols].describe().round(2))
    
    print("\n" + "-"*60)
    print("USAGE BY LABEL")
    print("-"*60)
    print(df.groupby('label')['uses'].describe().round(2))


def main():
    """Main visualization function"""
    print("Starting data visualization...")
    
    # Parse callgraph
    parser = CallGraphParser('callgraph.txt')
    parser.parse()
    df = parser.extract_features(threshold=2)
    
    # Print statistics
    print_statistics(df)
    
    # Create visualizations
    print("\n" + "="*60)
    print("CREATING VISUALIZATIONS")
    print("="*60)
    
    plot_usage_distribution(df)
    plot_feature_correlations(df)
    plot_feature_distributions(df)
    
    # Graph statistics
    if len(parser.graph.nodes()) > 0:
        plot_graph_statistics(parser.graph)
    
    print("\n" + "="*60)
    print("Visualization complete!")
    print("="*60)
    print("\nGenerated files:")
    print("  - usage_distribution.png")
    print("  - feature_correlations.png")
    print("  - feature_distributions.png")
    print("  - graph_statistics.png")


if __name__ == "__main__":
    main()
