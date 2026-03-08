"""
Modal Pipeline for GEO Data Processing - Methotrexate Response in RA
Datasets: GSE58795 (59 patients, Infliximab) and GSE68689 (36 patients, MTX/Abatacept)

Author: Hackathon Team
Date: March 2026
"""

import modal

# Create Modal stub
stub = modal.Stub("geo-mtx-pipeline")

# Define the image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "GEOparse==2.0.4",
        "pandas==2.1.4",
        "numpy==1.26.2",
        "scikit-learn==1.4.0",
        "matplotlib==3.8.2",
        "seaborn==0.13.0",
        "requests==2.31.0",
        "scipy==1.11.4",
    )
)

# Create a network file system for persistent storage
volume = modal.NetworkFileSystem.from_name(
    "geo-data-volume", 
    create_if_missing=True
)


@stub.function(
    image=image,
    timeout=3600,  # 1 hour timeout
    network_file_systems={"/data": volume},
)
def download_geo_dataset(accession_id: str):
    """
    Download and parse GEO dataset using GEOparse
    
    Args:
        accession_id: GEO accession (e.g., 'GSE58795')
    
    Returns:
        dict: Basic dataset information
    """
    import GEOparse
    import os
    
    print(f"Downloading {accession_id}...")
    
    # Download to persistent storage
    data_dir = f"/data/{accession_id}"
    os.makedirs(data_dir, exist_ok=True)
    
    # Download the dataset
    gse = GEOparse.get_GEO(
        geo=accession_id, 
        destdir=data_dir,
        silent=False
    )
    
    print(f"Successfully downloaded {accession_id}")
    print(f"Number of samples: {len(gse.gsms)}")
    print(f"Platforms: {list(gse.gpls.keys())}")
    
    # Return basic info
    return {
        "accession": accession_id,
        "n_samples": len(gse.gsms),
        "platforms": list(gse.gpls.keys()),
        "data_dir": data_dir,
    }


@stub.function(
    image=image,
    timeout=3600,
    network_file_systems={"/data": volume},
)
def extract_expression_matrix(accession_id: str):
    """
    Extract gene expression matrix from downloaded GEO dataset
    
    Args:
        accession_id: GEO accession ID
        
    Returns:
        dict: Information about extracted data
    """
    import GEOparse
    import pandas as pd
    import numpy as np
    import os
    
    data_dir = f"/data/{accession_id}"
    
    print(f"Loading {accession_id} from {data_dir}...")
    gse = GEOparse.get_GEO(geo=accession_id, destdir=data_dir, silent=True)
    
    # Get the expression data
    # Different GEO datasets structure data differently
    
    # Try to get expression table directly
    try:
        # Method 1: From series matrix file
        expr_df = gse.pivot_samples('VALUE')
        print(f"Expression matrix shape: {expr_df.shape}")
        
    except Exception as e:
        print(f"Method 1 failed: {e}")
        # Method 2: Extract from individual samples
        print("Trying alternative extraction method...")
        
        sample_dfs = []
        for gsm_name, gsm in gse.gsms.items():
            try:
                sample_df = gsm.table[['ID_REF', 'VALUE']].copy()
                sample_df.columns = ['probe_id', gsm_name]
                sample_df = sample_df.set_index('probe_id')
                sample_dfs.append(sample_df)
            except Exception as sample_error:
                print(f"Error processing {gsm_name}: {sample_error}")
                continue
        
        if sample_dfs:
            expr_df = pd.concat(sample_dfs, axis=1)
            print(f"Expression matrix shape: {expr_df.shape}")
        else:
            raise ValueError("Could not extract expression data")
    
    # Save expression matrix
    output_path = f"{data_dir}/expression_matrix.csv"
    expr_df.to_csv(output_path)
    print(f"Saved expression matrix to {output_path}")
    
    return {
        "accession": accession_id,
        "n_genes": expr_df.shape[0],
        "n_samples": expr_df.shape[1],
        "output_path": output_path,
    }


@stub.function(
    image=image,
    timeout=3600,
    network_file_systems={"/data": volume},
)
def extract_phenotype_data(accession_id: str):
    """
    Extract clinical/phenotype data from GEO dataset
    
    Args:
        accession_id: GEO accession ID
        
    Returns:
        dict: Information about extracted phenotype data
    """
    import GEOparse
    import pandas as pd
    import re
    
    data_dir = f"/data/{accession_id}"
    
    print(f"Extracting phenotype data for {accession_id}...")
    gse = GEOparse.get_GEO(geo=accession_id, destdir=data_dir, silent=True)
    
    # Extract phenotype information from sample metadata
    phenotype_data = []
    
    for gsm_name, gsm in gse.gsms.items():
        sample_info = {
            'sample_id': gsm_name,
            'title': gsm.metadata.get('title', [''])[0],
        }
        
        # Extract characteristics
        characteristics = gsm.metadata.get('characteristics_ch1', [])
        for char in characteristics:
            if ':' in char:
                key, value = char.split(':', 1)
                sample_info[key.strip()] = value.strip()
        
        # Extract other relevant metadata
        for key in ['source_name_ch1', 'description']:
            if key in gsm.metadata:
                sample_info[key] = gsm.metadata[key][0]
        
        phenotype_data.append(sample_info)
    
    # Create DataFrame
    pheno_df = pd.DataFrame(phenotype_data)
    
    # Save phenotype data
    output_path = f"{data_dir}/phenotype_data.csv"
    pheno_df.to_csv(output_path, index=False)
    print(f"Saved phenotype data to {output_path}")
    print(f"Phenotype columns: {list(pheno_df.columns)}")
    
    # Print sample of the data
    print("\nFirst few rows:")
    print(pheno_df.head())
    
    return {
        "accession": accession_id,
        "n_samples": len(pheno_df),
        "columns": list(pheno_df.columns),
        "output_path": output_path,
    }


@stub.function(
    image=image,
    timeout=3600,
    network_file_systems={"/data": volume},
)
def preprocess_expression_data(accession_id: str):
    """
    Preprocess gene expression data:
    - Log2 transform if needed
    - Normalize
    - Filter low-variance genes
    
    Args:
        accession_id: GEO accession ID
        
    Returns:
        dict: Processing statistics
    """
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    
    data_dir = f"/data/{accession_id}"
    
    print(f"Preprocessing expression data for {accession_id}...")
    
    # Load expression matrix
    expr_df = pd.read_csv(f"{data_dir}/expression_matrix.csv", index_col=0)
    print(f"Original shape: {expr_df.shape}")
    
    # Check if data needs log transformation
    # If max value > 50, likely not log-transformed
    if expr_df.max().max() > 50:
        print("Applying log2 transformation...")
        # Add small constant to avoid log(0)
        expr_df = np.log2(expr_df + 1)
    
    # Remove genes with too many missing values
    missing_threshold = 0.2  # Remove if >20% missing
    missing_pct = expr_df.isna().mean(axis=1)
    expr_df = expr_df[missing_pct < missing_threshold]
    print(f"After removing high-missing genes: {expr_df.shape}")
    
    # Impute remaining missing values with gene mean
    expr_df = expr_df.fillna(expr_df.mean(axis=1))
    
    # Calculate variance and filter low-variance genes
    gene_var = expr_df.var(axis=1)
    # Keep top 5000 most variable genes (or all if fewer)
    n_genes_to_keep = min(5000, len(gene_var))
    top_var_genes = gene_var.nlargest(n_genes_to_keep).index
    expr_df = expr_df.loc[top_var_genes]
    print(f"After variance filtering: {expr_df.shape}")
    
    # Standardize across samples (z-score normalization)
    scaler = StandardScaler()
    expr_normalized = pd.DataFrame(
        scaler.fit_transform(expr_df.T).T,
        index=expr_df.index,
        columns=expr_df.columns
    )
    
    # Save preprocessed data
    output_path = f"{data_dir}/expression_preprocessed.csv"
    expr_normalized.to_csv(output_path)
    print(f"Saved preprocessed data to {output_path}")
    
    return {
        "accession": accession_id,
        "original_genes": expr_df.shape[0],
        "final_genes": expr_normalized.shape[0],
        "n_samples": expr_normalized.shape[1],
        "output_path": output_path,
    }


@stub.function(
    image=image,
    timeout=3600,
    network_file_systems={"/data": volume},
)
def create_response_labels(accession_id: str):
    """
    Create response labels from phenotype data
    
    Dataset-specific logic:
    - GSE58795: Infliximab response (DAS28 or MRI-based)
    - GSE68689: MTX/Abatacept response (DAS28, EULAR criteria)
    
    Args:
        accession_id: GEO accession ID
        
    Returns:
        dict: Label creation statistics
    """
    import pandas as pd
    import re
    
    data_dir = f"/data/{accession_id}"
    
    print(f"Creating response labels for {accession_id}...")
    
    # Load phenotype data
    pheno_df = pd.read_csv(f"{data_dir}/phenotype_data.csv")
    
    print("\nAvailable phenotype columns:")
    for col in pheno_df.columns:
        print(f"  - {col}")
    
    # Initialize response column
    pheno_df['response'] = None
    pheno_df['response_category'] = None
    
    # Dataset-specific parsing
    if accession_id == 'GSE68689':
        # GSE68689: MTX/Abatacept - responders vs non-responders
        # Look for "responder" or "response" in title or characteristics
        
        for idx, row in pheno_df.iterrows():
            title_lower = str(row.get('title', '')).lower()
            desc_lower = str(row.get('description', '')).lower()
            
            # Check for responder status
            if 'responder' in title_lower or 'responder' in desc_lower:
                if 'non-responder' in title_lower or 'no-responder' in desc_lower:
                    pheno_df.at[idx, 'response'] = 0
                    pheno_df.at[idx, 'response_category'] = 'non-responder'
                else:
                    pheno_df.at[idx, 'response'] = 1
                    pheno_df.at[idx, 'response_category'] = 'responder'
            
            # Alternative: check characteristics
            for col in pheno_df.columns:
                if 'response' in col.lower():
                    val = str(row[col]).lower()
                    if 'non' in val or 'no' in val:
                        pheno_df.at[idx, 'response'] = 0
                        pheno_df.at[idx, 'response_category'] = 'non-responder'
                    elif 'yes' in val or 'responder' in val:
                        pheno_df.at[idx, 'response'] = 1
                        pheno_df.at[idx, 'response_category'] = 'responder'
    
    elif accession_id == 'GSE58795':
        # GSE58795: Infliximab response
        # Similar logic but may have different labeling
        
        for idx, row in pheno_df.iterrows():
            title_lower = str(row.get('title', '')).lower()
            
            # Check for response indicators
            if 'responder' in title_lower:
                if 'non' in title_lower or 'poor' in title_lower:
                    pheno_df.at[idx, 'response'] = 0
                    pheno_df.at[idx, 'response_category'] = 'non-responder'
                elif 'good' in title_lower or title_lower.strip().endswith('responder'):
                    pheno_df.at[idx, 'response'] = 1
                    pheno_df.at[idx, 'response_category'] = 'responder'
    
    # Count responses
    response_counts = pheno_df['response_category'].value_counts()
    print("\nResponse distribution:")
    print(response_counts)
    
    # Save updated phenotype data
    output_path = f"{data_dir}/phenotype_with_labels.csv"
    pheno_df.to_csv(output_path, index=False)
    print(f"\nSaved labeled data to {output_path}")
    
    # Calculate statistics
    n_labeled = pheno_df['response'].notna().sum()
    n_responders = (pheno_df['response'] == 1).sum()
    n_nonresponders = (pheno_df['response'] == 0).sum()
    
    return {
        "accession": accession_id,
        "total_samples": len(pheno_df),
        "labeled_samples": n_labeled,
        "responders": n_responders,
        "non_responders": n_nonresponders,
        "unlabeled": len(pheno_df) - n_labeled,
        "output_path": output_path,
    }


@stub.function(
    image=image,
    timeout=3600,
    network_file_systems={"/data": volume},
)
def merge_expression_and_labels(accession_id: str):
    """
    Merge expression data with response labels to create final dataset
    
    Args:
        accession_id: GEO accession ID
        
    Returns:
        dict: Final dataset statistics
    """
    import pandas as pd
    
    data_dir = f"/data/{accession_id}"
    
    print(f"Merging expression and labels for {accession_id}...")
    
    # Load preprocessed expression data
    expr_df = pd.read_csv(f"{data_dir}/expression_preprocessed.csv", index_col=0)
    
    # Load phenotype data with labels
    pheno_df = pd.read_csv(f"{data_dir}/phenotype_with_labels.csv")
    
    # Filter to only labeled samples
    labeled_pheno = pheno_df[pheno_df['response'].notna()].copy()
    
    # Get expression data for labeled samples
    common_samples = list(set(expr_df.columns) & set(labeled_pheno['sample_id']))
    
    print(f"Common samples with labels and expression: {len(common_samples)}")
    
    # Create final feature matrix
    X = expr_df[common_samples].T  # Transpose so samples are rows
    
    # Create labels
    y = labeled_pheno.set_index('sample_id').loc[common_samples, 'response']
    
    # Save final dataset
    X.to_csv(f"{data_dir}/features_final.csv")
    y.to_csv(f"{data_dir}/labels_final.csv")
    
    print(f"Final dataset: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"Response distribution: {y.value_counts().to_dict()}")
    
    return {
        "accession": accession_id,
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "responders": int(y.sum()),
        "non_responders": int((y == 0).sum()),
        "features_path": f"{data_dir}/features_final.csv",
        "labels_path": f"{data_dir}/labels_final.csv",
    }


@stub.function(
    image=image,
    timeout=1800,
    network_file_systems={"/data": volume},
)
def generate_processing_report():
    """
    Generate a summary report of all processed datasets
    
    Returns:
        str: Report text
    """
    import pandas as pd
    import os
    
    report = []
    report.append("=" * 80)
    report.append("GEO DATASET PROCESSING REPORT")
    report.append("=" * 80)
    report.append("")
    
    datasets = ['GSE58795', 'GSE68689']
    
    for accession in datasets:
        data_dir = f"/data/{accession}"
        
        report.append(f"\n{accession}")
        report.append("-" * 80)
        
        # Check what files exist
        if os.path.exists(f"{data_dir}/features_final.csv"):
            features = pd.read_csv(f"{data_dir}/features_final.csv", index_col=0)
            labels = pd.read_csv(f"{data_dir}/labels_final.csv", index_col=0)
            
            report.append(f"✓ Successfully processed")
            report.append(f"  Samples: {features.shape[0]}")
            report.append(f"  Features: {features.shape[1]}")
            report.append(f"  Responders: {labels.sum()}")
            report.append(f"  Non-responders: {(labels == 0).sum()}")
        else:
            report.append(f"✗ Not yet processed")
    
    report_text = "\n".join(report)
    
    # Save report
    with open("/data/processing_report.txt", "w") as f:
        f.write(report_text)
    
    print(report_text)
    return report_text


@stub.local_entrypoint()
def main(
    datasets: str = "GSE58795,GSE68689",
    skip_download: bool = False,
):
    """
    Main pipeline to process GEO datasets
    
    Args:
        datasets: Comma-separated list of GEO accessions
        skip_download: Skip download if data already exists
    """
    dataset_list = [d.strip() for d in datasets.split(',')]
    
    print(f"Processing datasets: {dataset_list}")
    print("=" * 80)
    
    for accession in dataset_list:
        print(f"\n{'='*80}")
        print(f"PROCESSING {accession}")
        print(f"{'='*80}\n")
        
        # Step 1: Download
        if not skip_download:
            result = download_geo_dataset.remote(accession)
            print(f"Download result: {result}")
        
        # Step 2: Extract expression matrix
        result = extract_expression_matrix.remote(accession)
        print(f"Expression extraction: {result}")
        
        # Step 3: Extract phenotype data
        result = extract_phenotype_data.remote(accession)
        print(f"Phenotype extraction: {result}")
        
        # Step 4: Preprocess expression data
        result = preprocess_expression_data.remote(accession)
        print(f"Preprocessing: {result}")
        
        # Step 5: Create response labels
        result = create_response_labels.remote(accession)
        print(f"Label creation: {result}")
        
        # Step 6: Merge expression and labels
        result = merge_expression_and_labels.remote(accession)
        print(f"Final merge: {result}")
    
    # Generate final report
    print("\n" + "="*80)
    print("GENERATING FINAL REPORT")
    print("="*80 + "\n")
    report = generate_processing_report.remote()
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE!")
    print("="*80)
    print("\nProcessed data is stored in Modal's network file system.")
    print("Access it using: modal volume ls geo-data-volume")
