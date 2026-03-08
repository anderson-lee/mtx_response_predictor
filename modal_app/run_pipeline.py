# modal_app/run_pipeline.py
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
])

#####

@app.local_entrypoint()
def run_full_pipeline():
    """
    Execute the full pipeline end-to-end.
    Estimated Modal costs:
    - Data ingestion: ~$1-2 (CPU, 30 min)
    - Preprocessing: ~$2-3 (CPU, 30 min)
    - Training: ~$5-10 (T4 GPU, 1-2 hours)
    - Interpretation: ~$2-3 (T4 GPU, 30 min)
    Total estimated: ~$15-20 (well within $530 budget)
    """
    import time
    
    print("🚀 STARTING MTX RESPONSE PREDICTION PIPELINE")
    print("=" * 60)
    t_start = time.time()
    
    # ---- Phase 1: Data Ingestion ----
    print("\n📥 Phase 1: Data Ingestion")
    from data_ingestion import ingest_gse93272, ingest_lipidomics, ingest_amp_ra
    
    gse_handle = ingest_gse93272.spawn()
    lipid_handle = ingest_lipidomics.spawn()
    amp_handle = ingest_amp_ra.spawn()
    
    gse_result = gse_handle.get()
    lipid_result = lipid_handle.get()
    amp_result = amp_handle.get()
    
    print(f"  GSE93272: {gse_result}")
    print(f"  Lipidomics: {lipid_result}")
    print(f"  AMP RA: {amp_result}")
    
    # ---- Phase 2: Preprocessing ----
    print("\n🔧 Phase 2: Preprocessing")
    from preprocessing import preprocess_gse93272, preprocess_lipidomics, compute_cell_signatures
    
    gse_proc = preprocess_gse93272.remote()
    lipid_proc = preprocess_lipidomics.remote()
    
    print(f"  GSE93272 processed: {gse_proc}")
    print(f"  Lipidomics processed: {lipid_proc}")
    
    # Cell deconvolution (depends on both GSE + AMP)
    cell_result = compute_cell_signatures.remote()
    print(f"  Cell signatures: {cell_result}")
    
    # ---- Phase 3: Model Training ----
    print("\n🧠 Phase 3: Model Training")
    from train import train_multimodal
    
    training_result = train_multimodal.remote()
    print(f"  Training results: {training_result}")
    
    # ---- Phase 4: Interpretation ----
    print("\n🔬 Phase 4: Interpretation")
    from interpret import interpret_model
    
    interp_result = interpret_model.remote()
    print(f"  Interpretation: {interp_result}")
    
    # ---- Summary ----
    t_total = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"✅ PIPELINE COMPLETE in {t_total/60:.1f} minutes")
    print(f"{'=' * 60}")
    
    print("\nResults saved to Modal volume 'mtx-ra-data' at /data/results/")
    print("Figures at /data/results/figures/")
    print("\nKey files:")
    print("  - cv_results.pkl: Cross-validation metrics")
    print("  - best_multimodal_model.pt: Best model weights")
    print("  - summary.json: Performance summary")
    print("  - figures/summary_panel.png: Publication-quality summary")