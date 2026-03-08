# modal_app/config.py
import modal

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
    ])
)

ml_image = bio_image.pip_install([
    "wandb",
    "einops",
])