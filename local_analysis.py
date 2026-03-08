"""
Local Analysis Script - Download and Analyze Processed GEO Data

This script downloads the processed data from Modal and performs
exploratory data analysis locally.

Usage:
    python local_analysis.py
"""

import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def download_from_modal():
    """Download processed data from Modal network filesystem"""
    print("Downloading processed data from Modal...")
    
    # Create local data directory
    Path("data").mkdir(exist_ok=True)
    
    datasets = ['GSE58795', 'GSE68689']
    
    for dataset in datasets:
        print(f"\nDownloading {dataset}...")
        dataset_dir = Path(f"data/{dataset}")
        dataset_dir.mkdir(exist_ok=True)
        
        # Download files using modal volume get
        files_to_download = [
            'features_final.csv',
            'labels_final.csv',
            'phenotype_with_labels.csv',
            'expression_preprocessed.csv'
        ]
        
        for filename in files_to_download:
            try:
                cmd = [
                    'modal', 'volume', 'get',
                    'geo-data-volume',
                    f'{dataset}/{filename}',
                    str(dataset_dir / filename)
                ]
                subprocess.run(cmd, check=True)
                print(f"  ✓ Downloaded {filename}")
            except subprocess.CalledProcessError:
                print(f"  ✗ Failed to download {filename}")
    
    print("\n✓ Download complete!")


def load_dataset(dataset_name):
    """Load a processed dataset"""
    data_dir = Path(f"data/{dataset_name}")
    
    X = pd.read_csv(data_dir / "features_final.csv", index_col=0)
    y = pd.read_csv(data_dir / "labels_final.csv", index_col=0)
    pheno = pd.read_csv(data_dir / "phenotype_with_labels.csv")
    
    return X, y, pheno


def exploratory_analysis(dataset_name):
    """Perform exploratory data analysis"""
    print(f"\n{'='*80}")
    print(f"EXPLORATORY ANALYSIS: {dataset_name}")
    print(f"{'='*80}\n")
    
    X, y, pheno = load_dataset(dataset_name)
    
    print(f"Dataset shape: {X.shape}")
    print(f"Response distribution:")
    print(y.value_counts())
    print(f"Response rate: {y.mean():.2%}")
    
    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'{dataset_name} - Exploratory Analysis', fontsize=16)
    
    # 1. Response distribution
    ax = axes[0, 0]
    y.value_counts().plot(kind='bar', ax=ax, color=['#e74c3c', '#2ecc71'])
    ax.set_title('Response Distribution')
    ax.set_xlabel('Response (0=Non-responder, 1=Responder)')
    ax.set_ylabel('Count')
    ax.set_xticklabels(['Non-responder', 'Responder'], rotation=0)
    
    # 2. Feature variance distribution
    ax = axes[0, 1]
    feature_var = X.var()
    ax.hist(feature_var, bins=50, edgecolor='black', alpha=0.7)
    ax.set_title('Feature Variance Distribution')
    ax.set_xlabel('Variance')
    ax.set_ylabel('Number of Features')
    ax.axvline(feature_var.median(), color='red', linestyle='--', 
               label=f'Median: {feature_var.median():.3f}')
    ax.legend()
    
    # 3. PCA visualization (top 2 components)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    ax = axes[1, 0]
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], 
                        c=y.values.ravel(), 
                        cmap='RdYlGn',
                        s=100, alpha=0.6, edgecolors='black')
    ax.set_title(f'PCA Visualization\nExplained Variance: {pca.explained_variance_ratio_.sum():.2%}')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    plt.colorbar(scatter, ax=ax, label='Response')
    
    # 4. Missing data heatmap (if any)
    ax = axes[1, 1]
    missing = X.isna().sum().sort_values(ascending=False).head(20)
    if missing.sum() > 0:
        missing.plot(kind='barh', ax=ax)
        ax.set_title('Top 20 Features with Missing Data')
        ax.set_xlabel('Number of Missing Values')
    else:
        ax.text(0.5, 0.5, 'No Missing Data', 
               ha='center', va='center', fontsize=14)
        ax.set_title('Missing Data Check')
        ax.axis('off')
    
    plt.tight_layout()
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    plt.savefig(output_dir / f'{dataset_name}_eda.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved EDA plot to output/{dataset_name}_eda.png")
    
    # Calculate and display top differentially expressed genes
    print("\nTop 10 Most Differentially Expressed Genes:")
    print("-" * 80)
    
    from scipy.stats import ttest_ind
    
    responders = X[y.values.ravel() == 1]
    non_responders = X[y.values.ravel() == 0]
    
    t_stats = []
    p_values = []
    fold_changes = []
    
    for gene in X.columns:
        t_stat, p_val = ttest_ind(responders[gene], non_responders[gene])
        t_stats.append(t_stat)
        p_values.append(p_val)
        
        # Calculate fold change (mean difference)
        fc = responders[gene].mean() - non_responders[gene].mean()
        fold_changes.append(fc)
    
    gene_stats = pd.DataFrame({
        'gene': X.columns,
        't_statistic': t_stats,
        'p_value': p_values,
        'fold_change': fold_changes,
        'abs_fold_change': np.abs(fold_changes)
    })
    
    # Sort by absolute fold change
    top_genes = gene_stats.nlargest(10, 'abs_fold_change')
    print(top_genes[['gene', 'fold_change', 'p_value']].to_string(index=False))
    
    # Save gene stats
    gene_stats.to_csv(output_dir / f'{dataset_name}_gene_stats.csv', index=False)
    print(f"\n✓ Saved gene statistics to output/{dataset_name}_gene_stats.csv")
    
    return X, y, pheno


def combine_datasets():
    """Combine both datasets for increased sample size"""
    print(f"\n{'='*80}")
    print("COMBINING DATASETS")
    print(f"{'='*80}\n")
    
    datasets = ['GSE58795', 'GSE68689']
    X_list = []
    y_list = []
    dataset_labels = []
    
    for dataset_name in datasets:
        try:
            X, y, _ = load_dataset(dataset_name)
            
            # Find common features (genes)
            X_list.append(X)
            y_list.append(y)
            dataset_labels.extend([dataset_name] * len(X))
            
            print(f"{dataset_name}: {X.shape[0]} samples, {X.shape[1]} features")
        except Exception as e:
            print(f"Could not load {dataset_name}: {e}")
    
    if len(X_list) < 2:
        print("Not enough datasets to combine")
        return None, None, None
    
    # Find common features
    common_features = set(X_list[0].columns)
    for X in X_list[1:]:
        common_features = common_features.intersection(set(X.columns))
    
    common_features = sorted(list(common_features))
    print(f"\nCommon features across datasets: {len(common_features)}")
    
    # Combine datasets with common features
    X_combined_list = [X[common_features] for X in X_list]
    X_combined = pd.concat(X_combined_list, axis=0, ignore_index=True)
    y_combined = pd.concat(y_list, axis=0, ignore_index=True)
    
    print(f"\nCombined dataset: {X_combined.shape[0]} samples, {X_combined.shape[1]} features")
    print(f"Response distribution:")
    print(y_combined.value_counts())
    
    # Save combined dataset
    output_dir = Path("data/combined")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    X_combined.to_csv(output_dir / "features_combined.csv")
    y_combined.to_csv(output_dir / "labels_combined.csv")
    
    # Save dataset source labels
    pd.DataFrame({'dataset': dataset_labels}).to_csv(
        output_dir / "dataset_source.csv", 
        index=False
    )
    
    print(f"\n✓ Saved combined dataset to data/combined/")
    
    return X_combined, y_combined, dataset_labels


def main():
    """Main analysis pipeline"""
    print("="*80)
    print("GEO DATASET LOCAL ANALYSIS")
    print("="*80)
    
    # Step 1: Download data from Modal (comment out if already downloaded)
    # download_from_modal()
    
    # Step 2: Analyze individual datasets
    for dataset in ['GSE58795', 'GSE68689']:
        try:
            exploratory_analysis(dataset)
        except Exception as e:
            print(f"\nError analyzing {dataset}: {e}")
            import traceback
            traceback.print_exc()
    
    # Step 3: Combine datasets
    try:
        X_combined, y_combined, sources = combine_datasets()
    except Exception as e:
        print(f"\nError combining datasets: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nNext steps:")
    print("1. Review EDA plots in output/ directory")
    print("2. Review gene statistics")
    print("3. Use combined dataset for model training")


if __name__ == "__main__":
    main()
