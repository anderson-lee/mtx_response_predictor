# download_results.py (run locally)
import modal
from modal_app.config import app, volume

@app.local_entrypoint()
def download():
    """Download results from Modal volume to local machine."""
    import subprocess
    import os
    
    os.makedirs("results", exist_ok=True)
    
    # Use modal volume get command
    files = [
        "results/summary.json",
        "results/cv_results.pkl",
        "results/figures/summary_panel.png",
        "results/figures/model_comparison.png",
        "results/figures/roc_pr_curves.png",
        "results/figures/shap_importance.png",
        "results/figures/shap_beeswarm.png",
        "results/figures/cell_signatures_effect.png",
        "results/figures/tsne_stratification.png",
    ]
    
    for f in files:
        src = f"/data/{f}"
        dst = f"./{f}"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print(f"Downloading {src} -> {dst}")
        # volume.read_file is the Modal API for this