# modal_app/interpret.py
import modal
#####
# Fixing the config problem
# from config import app, volume, bio_image
app = modal.App("mtx-response-ra")
# Shared volume for data persistence across Modal functions
volume = modal.Volume.from_name("mtx-ra-data", create_if_missing=True)

# Base image with all bioinformatics + ML dependencies
bio_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install([
        "gcc", "g++", "libhdf5-dev", "libxml2-dev", 
        "libcurl4-openssl-dev", "wget", "git"
    ])
    .pip_install([
        # Bioinformatics
        "scanpy==1.10.0",
        "anndata==0.10.5",
        "GEOparse==2.0.4",
        "pydeseq2==0.4.8",
        "decoupler==1.6.0",
        "liana==1.2.0",
        
        # ML / DL
        "torch==2.2.0",
        "lightning==2.2.0",
        "scikit-learn==1.4.0",
        "xgboost==2.0.3",
        "optuna==3.5.0",
        "shap==0.45.0",
        
        # Multimodal
        "mofapy2==0.7.1",
        
        # Data handling
        "pandas==2.2.0",
        "numpy==1.26.4",
        "scipy==1.12.0",
        "h5py==3.10.0",
        "requests",
        "openpyxl",
        
        # Visualization
        "matplotlib==3.8.3",
        "seaborn==0.13.2",
        "plotly==5.19.0",
        
        # Pathway analysis
        "gseapy==1.1.1",

        # Misc.
        "pyarrow",
        "fastparquet",
    ])
)

ml_image = bio_image.pip_install([
    "wandb",
    "einops",
]).add_local_dir("./modal_app", remote_path="/root") 

### 
@app.function(
    image=ml_image,
    volumes={"/data": volume},
    timeout=3600,
    gpu="T4",
    memory=16384,
)
def interpret_model():
    """
    Model interpretation:
    1. SHAP values for feature importance
    2. Attention weight analysis (which modalities matter most)
    3. Latent space visualization
    4. Biological pathway enrichment of top features
    """
    import torch
    import numpy as np
    import pandas as pd
    import pickle
    import shap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    import json
    import os
    
    os.makedirs("/data/results/figures", exist_ok=True)
    
    # Load data and model
    with open("/data/processed/gse93272_features_enriched.pkl", "rb") as f:
        gse_data = pickle.load(f)
    with open("/data/results/cv_results.pkl", "rb") as f:
        cv_results = pickle.load(f)
    with open("/data/results/predictions.pkl", "rb") as f:
        predictions = pickle.load(f)
    
    # ---- 1. Cross-validation performance plots ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    model_names = list(cv_results.keys())
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
    
    for i, metric in enumerate(["auroc", "auprc", "f1"]):
        ax = axes[i]
        data = [cv_results[m][metric] for m in model_names]
        bp = ax.boxplot(data, labels=[m.replace("_", "\n") for m in model_names],
                       patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(metric.upper(), fontsize=14, fontweight='bold')
        ax.set_ylabel("Score")
        ax.grid(True, alpha=0.3)
    
    plt.suptitle("MTX Response Prediction: Model Comparison", 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig("/data/results/figures/model_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # ---- 2. ROC Curves ----
    from sklearn.metrics import roc_curve, precision_recall_curve
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Aggregate predictions across folds
    all_true = np.concatenate([p["y_true"] for p in predictions])
    all_mm_probs = np.concatenate([p["mm_probs"] for p in predictions])
    all_xgb_probs = np.concatenate([p["xgb_probs"] for p in predictions])
    
    # ROC
    fpr_mm, tpr_mm, _ = roc_curve(all_true, all_mm_probs)
    fpr_xgb, tpr_xgb, _ = roc_curve(all_true, all_xgb_probs)
    
    axes[0].plot(fpr_mm, tpr_mm, color='#2ecc71', linewidth=2, 
                label=f'Multimodal (AUROC={np.mean(cv_results["multimodal"]["auroc"]):.3f})')
    axes[0].plot(fpr_xgb, tpr_xgb, color='#e74c3c', linewidth=2,
                label=f'XGBoost (AUROC={np.mean(cv_results["xgboost_all"]["auroc"]):.3f})')
    axes[0].plot([0,1], [0,1], 'k--', alpha=0.3)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Precision-Recall
    prec_mm, rec_mm, _ = precision_recall_curve(all_true, all_mm_probs)
    prec_xgb, rec_xgb, _ = precision_recall_curve(all_true, all_xgb_probs)
    
    axes[1].plot(rec_mm, prec_mm, color='#2ecc71', linewidth=2, label='Multimodal')
    axes[1].plot(rec_xgb, prec_xgb, color='#e74c3c', linewidth=2, label='XGBoost')
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("/data/results/figures/roc_pr_curves.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # ---- 3. SHAP Analysis (using XGBoost for interpretability) ----
    print("Computing SHAP values...")
    
    from xgboost import XGBClassifier
    
    # Prepare combined feature matrix with names
    transcriptomics = gse_data["expression_selected"]
    cell_scores = gse_data.get("cell_scores", pd.DataFrame())
    cell_ratios = gse_data.get("cell_ratios", pd.DataFrame())
    pathways = gse_data.get("pathway_activities", pd.DataFrame())
    
    # Prefix feature names by modality
    trans_renamed = transcriptomics.add_prefix("GENE_")
    cell_renamed = cell_scores.add_prefix("CELL_") if len(cell_scores) > 0 else pd.DataFrame()
    ratio_renamed = cell_ratios.add_prefix("RATIO_") if len(cell_ratios) > 0 else pd.DataFrame()
    path_renamed = pathways.add_prefix("PATH_") if len(pathways) > 0 else pd.DataFrame()
    
    dfs_to_concat = [trans_renamed]
    for df in [cell_renamed, ratio_renamed, path_renamed]:
        if len(df) > 0:
            dfs_to_concat.append(df.loc[trans_renamed.index])
    
    X_combined = pd.concat(dfs_to_concat, axis=1).fillna(0)
    y_combined = gse_data["response"].loc[X_combined.index].values
    
    # Train XGBoost on full data for SHAP
    xgb_full = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        eval_metric='logloss',
    )
    xgb_full.fit(X_combined.values, y_combined)
    
    # SHAP
    explainer = shap.TreeExplainer(xgb_full)
    shap_values = explainer.shap_values(X_combined.values)
    
    # Top features
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:30]
    top_features = X_combined.columns[top_idx]
    top_shap = mean_abs_shap[top_idx]
    
    # Color by modality
    modality_colors = {
        "GENE_": "#3498db",
        "CELL_": "#2ecc71", 
        "RATIO_": "#e67e22",
        "PATH_": "#9b59b6",
    }
    
    feature_colors = []
    for f in top_features:
        color = "#95a5a6"  # default gray
        for prefix, c in modality_colors.items():
            if f.startswith(prefix):
                color = c
                break
        feature_colors.append(color)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(range(len(top_features)), top_shap[::-1], color=feature_colors[::-1])
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels([f.replace("GENE_", "").replace("CELL_", "").replace("RATIO_", "").replace("PATH_", "")
                        for f in top_features[::-1]], fontsize=9)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top 30 Features by SHAP Importance", fontsize=14, fontweight='bold')
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#3498db", label="Gene Expression"),
        Patch(facecolor="#2ecc71", label="Cell Signature"),
        Patch(facecolor="#e67e22", label="Cell Ratio"),
        Patch(facecolor="#9b59b6", label="Pathway Activity"),
    ]
    ax.legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    plt.savefig("/data/results/figures/shap_importance.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # SHAP beeswarm plot for top features
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X_combined.values,
        feature_names=X_combined.columns.tolist(),
        max_display=20,
        show=False,
    )
    plt.tight_layout()
    plt.savefig("/data/results/figures/shap_beeswarm.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # ---- 4. Cell type signature analysis ----
    if len(cell_scores) > 0:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        response = gse_data["response"]
        responders = cell_scores.loc[response[response == 1].index]
        non_responders = cell_scores.loc[response[response == 0].index]
        
        # Compute effect sizes (Cohen's d)
        from scipy.stats import mannwhitneyu
        
        effects = []
        pvals = []
        for col in cell_scores.columns:
            r_vals = responders[col].dropna()
            nr_vals = non_responders[col].dropna()
            
            # Cohen's d
            pooled_std = np.sqrt((r_vals.std()**2 + nr_vals.std()**2) / 2)
            d = (r_vals.mean() - nr_vals.mean()) / (pooled_std + 1e-8)
            effects.append(d)
            
            try:
                _, p = mannwhitneyu(r_vals, nr_vals, alternative='two-sided')
            except:
                p = 1.0
            pvals.append(p)
        
        effect_df = pd.DataFrame({
            "cell_type": cell_scores.columns,
            "cohens_d": effects,
            "pvalue": pvals,
        }).sort_values("cohens_d")
        
        colors = ['#2ecc71' if d > 0 else '#e74c3c' for d in effect_df["cohens_d"]]
        stars = ['*' if p < 0.05 else '' for p in effect_df["pvalue"]]
        
        bars = ax.barh(range(len(effect_df)), effect_df["cohens_d"], color=colors, alpha=0.7)
        ax.set_yticks(range(len(effect_df)))
        labels = [f"{ct} {s}" for ct, s in zip(effect_df["cell_type"], stars)]
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Cohen's d (Responders vs Non-Responders)")
        ax.set_title("Cell Type Signatures: Responders vs Non-Responders", 
                     fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='black', linewidth=0.5)
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig("/data/results/figures/cell_signatures_effect.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # ---- 5. Latent space visualization ----
    # Load the best model and extract latent representations
    from model import MultimodalMTXPredictor
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # We need to know the model dimensions — save this during training
    # For now, use the latent representations from predictions
    
    # Use TSNE on the combined features colored by response
    from sklearn.manifold import TSNE
    
    # Use top SHAP features for visualization
    top_50_features = X_combined.columns[np.argsort(mean_abs_shap)[::-1][:50]]
    X_top = X_combined[top_50_features].values
    
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    X_tsne = tsne.fit_transform(X_top)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        X_tsne[:, 0], X_tsne[:, 1],
        c=y_combined, cmap='RdYlGn', alpha=0.7, edgecolors='white', linewidths=0.5
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("Patient Stratification by Top Predictive Features", 
                 fontsize=14, fontweight='bold')
    cbar = plt.colorbar(scatter)
    cbar.set_label("MTX Response (0=Non-R, 1=Responder)")
    
    plt.tight_layout()
    plt.savefig("/data/results/figures/tsne_stratification.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # ---- 6. Biological interpretation of top features ----
    print("\n=== TOP PREDICTIVE FEATURES ===")
    
    # Categorize top features
    top_genes = [f.replace("GENE_", "") for f in top_features if f.startswith("GENE_")]
    top_cells = [f.replace("CELL_", "") for f in top_features if f.startswith("CELL_")]
    top_paths = [f.replace("PATH_", "") for f in top_features if f.startswith("PATH_")]
    
    print(f"\nTop predictive genes: {top_genes[:15]}")
    print(f"Top predictive cell types: {top_cells}")
    print(f"Top predictive pathways: {top_paths}")
    
    # Pathway enrichment of top genes
    try:
        import gseapy as gp
        
        if len(top_genes) >= 5:
            enr = gp.enrichr(
                gene_list=top_genes[:100],
                gene_sets=['KEGG_2021_Human', 'GO_Biological_Process_2021',
                          'Reactome_2022', 'BioPlanet_2019'],
                organism='human',
                outdir=None,
                no_plot=True,
            )
            
            if enr is not None and len(enr.results) > 0:
                enr_results = enr.results.sort_values('Adjusted P-value').head(20)
                print("\nTop enriched pathways of predictive genes:")
                for _, row in enr_results.iterrows():
                    print(f"  {row['Term']}: p={row['Adjusted P-value']:.2e}")
                
                enr_results.to_csv("/data/results/pathway_enrichment.csv")
    except Exception as e:
        print(f"Enrichment analysis error: {e}")
    
    # ---- 7. Summary figure ----
    fig = plt.figure(figsize=(20, 12))
    
    # Create a nice summary panel
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # Panel A: Architecture diagram (text)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.text(0.5, 0.9, "Multimodal Architecture", ha='center', va='top',
             fontsize=14, fontweight='bold')
    ax1.text(0.5, 0.7, "Transcriptomics → Encoder\nLipidomics → Encoder\n"
             "Cell Signatures → Encoder\nPathways → Encoder\n↓\n"
             "Cross-Modal Attention\n↓\nFused Representation\n↓\n"
             "MTX Response Prediction",
             ha='center', va='top', fontsize=10, family='monospace')
    ax1.axis('off')
    
    # Panel B: Model comparison
    ax2 = fig.add_subplot(gs[0, 1])
    model_names_short = ["MM-NN", "Trans-NN", "XGB-All", "XGB-Trans"]
    aurocs = [np.mean(cv_results[m]["auroc"]) for m in cv_results.keys()]
    auroc_stds = [np.std(cv_results[m]["auroc"]) for m in cv_results.keys()]
    bars = ax2.bar(model_names_short, aurocs, yerr=auroc_stds, 
                   color=colors[:len(model_names_short)], capsize=5, alpha=0.7)
    ax2.set_ylabel("AUROC")
    ax2.set_title("B. Model Performance", fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Panel C: t-SNE
    ax3 = fig.add_subplot(gs[0, 2])
    scatter = ax3.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_combined, 
                          cmap='RdYlGn', alpha=0.7, s=20)
    ax3.set_title("C. Patient Stratification", fontweight='bold')
    ax3.set_xlabel("t-SNE 1")
    ax3.set_ylabel("t-SNE 2")
    
    # Panel D: Top SHAP features (top 10)
    ax4 = fig.add_subplot(gs[1, 0:2])
    top10_features = top_features[:10]
    top10_shap = top_shap[:10]
    top10_colors = feature_colors[:10]
    ax4.barh(range(10), top10_shap[::-1], color=top10_colors[::-1], alpha=0.7)
    ax4.set_yticks(range(10))
    clean_names = [f.split("_", 1)[1] if "_" in f else f for f in top10_features[::-1]]
    ax4.set_yticklabels(clean_names, fontsize=9)
    ax4.set_xlabel("Mean |SHAP value|")
    ax4.set_title("D. Top Predictive Features", fontweight='bold')
    
    # Panel E: Modality contribution
    ax5 = fig.add_subplot(gs[1, 2])
    modality_importance = {
        "Genes": np.sum(mean_abs_shap[[i for i, f in enumerate(X_combined.columns) if f.startswith("GENE_")]]),
        "Cells": np.sum(mean_abs_shap[[i for i, f in enumerate(X_combined.columns) if f.startswith("CELL_")]]),
        "Ratios": np.sum(mean_abs_shap[[i for i, f in enumerate(X_combined.columns) if f.startswith("RATIO_")]]),
        "Pathways": np.sum(mean_abs_shap[[i for i, f in enumerate(X_combined.columns) if f.startswith("PATH_")]]),
    }
    mod_colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6"]
    ax5.pie(modality_importance.values(), labels=modality_importance.keys(),
            colors=mod_colors, autopct='%1.1f%%', startangle=90)
    ax5.set_title("E. Modality Contributions", fontweight='bold')
    
    plt.suptitle("Multimodal Prediction of MTX Response in Rheumatoid Arthritis",
                 fontsize=18, fontweight='bold', y=1.02)
    
    plt.savefig("/data/results/figures/summary_panel.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    volume.commit()
    
    print("\n✅ All interpretation figures saved!")
    return {"top_features": top_features.tolist()[:20]}


# ============================================================
# Master interpretation entrypoint
# ============================================================
@app.local_entrypoint()
def run_interpretation():
    result = interpret_model.remote()
    print(result)