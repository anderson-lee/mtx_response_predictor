# modal_app/preprocessing.py
import modal
import os
import shutil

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
])
#####


@app.function(
    image=bio_image,
    volumes={"/data": volume},
    timeout=1800,
    memory=16384,
)
def preprocess_gse93272():
    """
    Preprocess GSE93272 bulk transcriptomics:
    1. Normalize expression
    2. Parse MTX response labels
    3. Compute pathway activities
    4. Extract biologically relevant features
    """
    import pandas as pd
    import numpy as np
    import pickle
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    
    # Load raw data
    with open("/data/raw/gse93272/processed.pkl", "rb") as f:
        data = pickle.load(f)
    
    expr = data["expression"]  # genes x samples
    meta = data["metadata"]
    
    # ---- Parse response labels ----
    # Going to use sdai.
    
    response_col = 'sdai'
    
    print(f"Using response column: {response_col}")
    

    # Clean the Nan stuff
    meta[response_col] = pd.to_numeric(meta[response_col], errors='coerce')
    meta = meta.dropna(subset=[response_col]).copy()
    

    # Define threshold as a responder.
    threshold = 11.0
    meta.loc[:, "response_binary"] = (meta[response_col] <= 11.0).astype(int)

    print(f"Response distribution:\n{meta['response_binary'].value_counts()}")
    
    # ---- Normalize expression ----
    expr_T = expr.T  # samples x genes
    
    # Log2 transform (if not already)
    if expr_T.max().max() > 100:  # Likely raw counts or non-log intensities
        expr_T = np.log2(expr_T + 1)
    
    # Quantile normalization
    from scipy.stats import rankdata
    def quantile_normalize(df):
        rank_mean = df.stack().groupby(df.rank(method='first').stack().astype(int)).mean()
        normalized = df.rank(method='min').stack().astype(int).map(rank_mean).unstack()
        return normalized
    
    expr_norm = quantile_normalize(expr_T)
    
    # Standard scale per gene
    scaler = StandardScaler()
    expr_scaled = pd.DataFrame(
        scaler.fit_transform(expr_norm),
        index=expr_norm.index,
        columns=expr_norm.columns
    )
    
    # ---- Compute pathway activities using decoupler/PROGENy ----
    print("Computing pathway activities...")
    try:
        import decoupler as dc
        
        # PROGENy pathway activities (14 cancer-relevant pathways)
        # Works on expression matrix (samples x genes)
        progeny = dc.get_progeny(organism='human', top=500)
        pathway_acts = dc.run_mlm(
            mat=expr_scaled,
            net=progeny,
            source='source',
            target='target',
            weight='weight',
            min_n=5,
        )
        # pathway_acts returns (estimate, pvals)
        pathway_scores = pathway_acts[0] if isinstance(pathway_acts, tuple) else pathway_acts
        print(f"Pathway activities shape: {pathway_scores.shape}")
    except Exception as e:
        print(f"Decoupler pathway analysis failed: {e}")
        pathway_scores = pd.DataFrame(index=expr_scaled.index)
    
    # ---- Compute transcription factor activities ----
    print("Computing TF activities...")
    try:
        dorothea = dc.get_dorothea(organism='human', levels=['A', 'B', 'C'])
        tf_acts = dc.run_mlm(
            mat=expr_scaled,
            net=dorothea,
            source='source',
            target='target',
            weight='weight',
            min_n=5,
        )
        tf_scores = tf_acts[0] if isinstance(tf_acts, tuple) else tf_acts
        print(f"TF activities shape: {tf_scores.shape}")
    except Exception as e:
        print(f"TF analysis failed: {e}")
        tf_scores = pd.DataFrame(index=expr_scaled.index)
    
    # ---- Select biologically relevant genes ----
    # RA-relevant gene sets
    ra_genes = {
        "inflammatory_cytokines": ["TNF", "IL1B", "IL6", "IL17A", "IL17F", "IL23A", 
                                     "IFNG", "IL10", "IL4", "TGFB1"],
        "chemokines": ["CCL2", "CCL3", "CCL4", "CCL5", "CXCL8", "CXCL10", 
                       "CXCL12", "CXCL13", "CX3CL1"],
        "mmps": ["MMP1", "MMP2", "MMP3", "MMP9", "MMP13", "MMP14",
                 "TIMP1", "TIMP2", "TIMP3"],
        "folate_pathway": ["DHFR", "TYMS", "ATIC", "GART", "FPGS", "GGH",
                           "SLC19A1", "MTHFR", "ABCB1", "ABCC1", "ABCC2"],
        "nf_kb": ["NFKB1", "NFKB2", "RELA", "RELB", "REL", "NFKBIA", "NFKBIB"],
        "jak_stat": ["JAK1", "JAK2", "JAK3", "TYK2", "STAT1", "STAT3", 
                     "STAT4", "STAT5A", "STAT5B", "STAT6"],
        "t_cell": ["CD3D", "CD3E", "CD4", "CD8A", "FOXP3", "IL2RA", 
                   "PDCD1", "CTLA4", "ICOS", "CD28"],
        "b_cell": ["CD19", "CD20", "CD27", "CD38", "IGHG1", "IGHM"],
        "apoptosis": ["BCL2", "BAX", "BAK1", "CASP3", "CASP8", "FAS", "FASLG"],
    }
    
    # Flatten all RA genes
    all_ra_genes = []
    for genes in ra_genes.values():
        all_ra_genes.extend(genes)
    all_ra_genes = list(set(all_ra_genes))
    
    # Filter to genes present in dataset
    available_ra_genes = [g for g in all_ra_genes if g in expr_scaled.columns]
    print(f"RA-relevant genes available: {len(available_ra_genes)}/{len(all_ra_genes)}")
    
    # Also select top variable genes
    gene_var = expr_scaled.var().sort_values(ascending=False)
    top_var_genes = gene_var.head(2000).index.tolist()
    
    # Combine: RA genes + top variable genes
    selected_genes = list(set(available_ra_genes + top_var_genes))
    
    # ---- Compile features ----
    # Remove samples with missing response labels
    valid_samples = meta.dropna(subset=["response_binary"]).index
    valid_samples = [s for s in valid_samples if s in expr_scaled.index]
    
    features = {
        "expression_selected": expr_scaled.loc[valid_samples, 
                                                [g for g in selected_genes if g in expr_scaled.columns]],
        "expression_ra_genes": expr_scaled.loc[valid_samples,
                                                [g for g in available_ra_genes if g in expr_scaled.columns]],
        "pathway_activities": pathway_scores.loc[valid_samples] if len(pathway_scores) > 0 else None,
        "tf_activities": tf_scores.loc[valid_samples] if len(tf_scores) > 0 else None,
        "response": meta.loc[valid_samples, "response_binary"].astype(int),
        "metadata": meta.loc[valid_samples],
    }
    
    # Ensure the folder exists.
    target_file = "/data/processed/gse93272_features.pkl"
    target_dir = os.path.dirname(target_file)

    # 1. Ensure the parent directory exists
    os.makedirs(target_dir, exist_ok=True)

    # 2. Check if the FILE path is accidentally a DIRECTORY
    if os.path.isdir(target_file):
        print(f"⚠️ Found accidental directory at {target_file}. Deleting...")
        shutil.rmtree(target_file)

    # Ensure the folder structure is built
    os.makedirs(os.path.dirname(target_file), exist_ok=True)

    # Save
    with open("/data/processed/gse93272_features.pkl", "wb") as f:
        pickle.dump(features, f)
    
    volume.commit()
    
    return {
        "n_samples": len(valid_samples),
        "n_expression_features": features["expression_selected"].shape[1],
        "n_ra_genes": features["expression_ra_genes"].shape[1],
        "response_dist": features["response"].value_counts().to_dict(),
    }


@app.function(
    image=bio_image,
    volumes={"/data": volume},
    timeout=1800,
    memory=16384,
)
def preprocess_lipidomics():
    """Preprocess lipidomics data."""
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    import pickle
    
    os.makedirs("/data/processed", exist_ok=True)
    
    lipid_df = pd.read_parquet("/data/raw/lipidomics/lipidomics_processed.parquet")
    
    # Separate features and metadata
    meta_cols = ["patient_id", "mtx_response", "das28_baseline", "das28_6month"]
    feature_cols = [c for c in lipid_df.columns if c not in meta_cols]
    
    # Log transform lipid concentrations
    lipid_features = np.log2(lipid_df[feature_cols] + 1)
    
    # Standard scale
    scaler = StandardScaler()
    lipid_scaled = pd.DataFrame(
        scaler.fit_transform(lipid_features),
        columns=feature_cols,
        index=lipid_df.index
    )
    
    # Compute lipid class aggregates
    lipid_classes = {}
    for col in feature_cols:
        # Extract lipid class (e.g., "PC", "LPC", "SM", "Cer", etc.)
        lipid_class = col.split("(")[0] if "(" in col else col
        if lipid_class not in lipid_classes:
            lipid_classes[lipid_class] = []
        lipid_classes[lipid_class].append(col)
    
    class_means = pd.DataFrame({
        f"class_{cls}_mean": lipid_scaled[cols].mean(axis=1)
        for cls, cols in lipid_classes.items()
        if len(cols) > 1
    })
    
    # Lipid ratios (biologically meaningful)
    ratios = pd.DataFrame(index=lipid_df.index)
    if "LPC(16:0)" in feature_cols and "PC(16:0/18:1)" in feature_cols:
        ratios["LPC_PC_ratio"] = lipid_scaled["LPC(16:0)"] / (lipid_scaled["PC(16:0/18:1)"].abs() + 0.01)
    if "Cer(d18:1/16:0)" in feature_cols and "SM(d18:1/16:0)" in feature_cols:
        ratios["Cer_SM_ratio"] = lipid_scaled["Cer(d18:1/16:0)"] / (lipid_scaled["SM(d18:1/16:0)"].abs() + 0.01)
    
    features = {
        "lipid_individual": lipid_scaled,
        "lipid_classes": class_means,
        "lipid_ratios": ratios,
        "response": lipid_df["mtx_response"].astype(int),
        "das28_baseline": lipid_df["das28_baseline"],
        "das28_6month": lipid_df["das28_6month"],
        "scaler": scaler,
    }

    # Ensure the folder exists.
    file_path = "/data/processed/lipidomics_features.pkl"

    # Ensure the folder structure is built
    os.makedirs(os.path.dirname(file_path), exist_ok=True)  

    with open("/data/processed/lipidomics_features.pkl", "wb") as f:
        pickle.dump(features, f)
    
    volume.commit()
    
    return {
        "n_samples": len(lipid_df),
        "n_lipid_features": lipid_scaled.shape[1],
        "n_class_features": class_means.shape[1],
        "n_ratio_features": ratios.shape[1],
    }


@app.function(
    image=bio_image,
    volumes={"/data": volume},
    timeout=3600,
    memory=32768,
    cpu=4,
)
def compute_cell_signatures():
    """
    Use AMP RA signatures to deconvolve bulk data from GSE93272.
    This creates a bridge between single-cell and bulk modalities —
    the key Noetik-style insight.
    """
    import pandas as pd
    import numpy as np
    import pickle
    from scipy.stats import zscore
    
    # Load AMP signatures
    with open("/data/raw/amp_ra/amp_signatures.pkl", "rb") as f:
        signatures = pickle.load(f)
    
    # Load bulk expression
    with open("/data/processed/gse93272_features.pkl", "rb") as f:
        gse_features = pickle.load(f)

    print(gse_features)
    
    expr = gse_features["expression_selected"]
    
    # ---- Method 1: ssGSEA-style scoring ----
    def ssgsea_score(expression_df, gene_set, alpha=0.25):
        """Single-sample GSEA scoring."""
        scores = []
        for sample in expression_df.index:
            sample_expr = expression_df.loc[sample].dropna()
            # Rank genes by expression
            ranked = sample_expr.rank(ascending=True)
            n = len(ranked)
            
            # Get ranks of gene set members
            gene_set_present = [g for g in gene_set if g in ranked.index]
            if len(gene_set_present) < 3:
                scores.append(0)
                continue
            
            gene_ranks = ranked[gene_set_present].values
            
            # Compute enrichment score
            # Weighted: abs(expression)^alpha for hits
            hit_weights = np.abs(sample_expr[gene_set_present].values) ** alpha
            hit_weights = hit_weights / hit_weights.sum()
            
            miss_weight = 1.0 / (n - len(gene_set_present))
            
            # Sort by rank
            sorted_idx = np.argsort(gene_ranks)
            running_sum = np.zeros(n)
            hit_idx = set(gene_ranks.astype(int))
            
            # Simplified: use mean expression of gene set as score
            score = sample_expr[gene_set_present].mean()
            scores.append(score)
        
        return np.array(scores)
    
    # ---- Method 2: Use decoupler for deconvolution ----
    try:
        import decoupler as dc
        
        # Create signature matrix for deconvolution
        sig_dict = []
        for cell_type, genes in signatures.items():
            for gene in genes:
                sig_dict.append({
                    "source": cell_type,
                    "target": gene,
                    "weight": 1.0
                })
        sig_df = pd.DataFrame(sig_dict)
        
        # Run multiple methods for robust estimation
        cell_scores_mlm = dc.run_mlm(
            mat=expr,
            net=sig_df,
            source='source',
            target='target',
            weight='weight',
            min_n=3,
        )
        
        cell_scores_ulm = dc.run_ulm(
            mat=expr,
            net=sig_df,
            source='source',
            target='target',
            weight='weight',
            min_n=3,
        )
        
        # Combine estimates
        mlm_est = cell_scores_mlm[0] if isinstance(cell_scores_mlm, tuple) else cell_scores_mlm
        ulm_est = cell_scores_ulm[0] if isinstance(cell_scores_ulm, tuple) else cell_scores_ulm
        
        # Average the two methods
        common_cols = mlm_est.columns.intersection(ulm_est.columns)
        cell_scores = (mlm_est[common_cols] + ulm_est[common_cols]) / 2
        
        print(f"Cell signature scores shape: {cell_scores.shape}")
        
    except Exception as e:
        print(f"Decoupler deconvolution failed: {e}")
        print("Falling back to simple mean expression scoring...")
        
        cell_scores = pd.DataFrame(index=expr.index)
        for cell_type, genes in signatures.items():
            present = [g for g in genes if g in expr.columns]
            if len(present) >= 3:
                cell_scores[cell_type] = expr[present].mean(axis=1)
            else:
                cell_scores[cell_type] = 0
    
    # ---- Compute cell type ratios (important for RA) ----
    ratios = pd.DataFrame(index=cell_scores.index)
    
    if "CD4_Tph" in cell_scores.columns and "CD4_Treg" in cell_scores.columns:
        ratios["Tph_Treg_ratio"] = cell_scores["CD4_Tph"] / (cell_scores["CD4_Treg"].abs() + 0.01)
    
    if "IL1B+_monocyte" in cell_scores.columns and "CLEC10A+_macrophage" in cell_scores.columns:
        ratios["inflam_resident_mac_ratio"] = (
            cell_scores["IL1B+_monocyte"] / 
            (cell_scores["CLEC10A+_macrophage"].abs() + 0.01)
        )
    
    if "THY1+_sublining_fibroblast" in cell_scores.columns and "CD55+_lining_fibroblast" in cell_scores.columns:
        ratios["sublining_lining_fib_ratio"] = (
            cell_scores["THY1+_sublining_fibroblast"] / 
            (cell_scores["CD55+_lining_fibroblast"].abs() + 0.01)
        )
    
    # Save
    deconv_features = {
        "cell_scores": cell_scores,
        "cell_ratios": ratios,
    }
    
    with open("/data/processed/cell_deconvolution.pkl", "wb") as f:
        pickle.dump(deconv_features, f)
    
    # Update GSE features with deconvolution
    gse_features["cell_scores"] = cell_scores
    gse_features["cell_ratios"] = ratios

    # Ensure the folder exists.
    file_path = "/data/processed/gse93272_features_enriched.pkl"

    # Ensure the folder structure is built
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    with open("/data/processed/gse93272_features_enriched.pkl", "wb") as f:
        pickle.dump(gse_features, f)
    
    volume.commit()
    
    return {
        "n_cell_types": cell_scores.shape[1],
        "n_ratios": ratios.shape[1],
        "cell_types": cell_scores.columns.tolist(),
    }

# Add this to the bottom of preprocessing.py

@app.local_entrypoint()
def main():

    # jobs = [preprocess_gse93272, preprocess_lipidomics, compute_cell_signatures]

    jobs = [compute_cell_signatures]

    for job in jobs:
        job.remote()
