# modal_app/train.py
import modal

import os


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
    timeout=7200,
    gpu="T4",  # Cost-effective for this model size
    memory=16384,
)
def train_multimodal():
    """
    Main training pipeline for the multimodal MTX response predictor.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
    import numpy as np
    import pandas as pd
    import pickle
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import (roc_auc_score, average_precision_score, 
                                  f1_score, classification_report, 
                                  confusion_matrix)
    from model import MultimodalMTXPredictor, MTXResponseLoss, XGBoostBaseline
    import json
    
    # ---- Load all processed features ----
    with open("/data/processed/gse93272_features_enriched.pkl", "rb") as f:
        gse_data = pickle.load(f)
    
    with open("/data/processed/lipidomics_features.pkl", "rb") as f:
        lipid_data = pickle.load(f)
    
    with open("/data/processed/cell_deconvolution.pkl", "rb") as f:
        deconv_data = pickle.load(f)
    
    # ---- Prepare unified dataset ----
    # For GSE93272 patients: we have transcriptomics + cell signatures + pathways
    # For lipidomics patients: we have lipidomics data
    # In a real scenario, some patients would have overlapping data
    
    # For the hackathon, we'll create a combined dataset with
    # simulated overlap and handle missing modalities

    print(lipid_data)

    
    transcriptomics = gse_data["expression_selected"]
    cell_scores = gse_data.get("cell_scores", deconv_data["cell_scores"])
    cell_ratios = gse_data.get("cell_ratios", deconv_data["cell_ratios"])
    pathways = gse_data.get("pathway_activities")
    tf_acts = gse_data.get("tf_activities")
    response_gse = gse_data["response"]

    print(lipid_data)
    
    lipid_individual = lipid_data["lipid_individual"]
    lipid_classes = lipid_data["lipid_classes"]
    response_lipid = lipid_data["response"]
    
    # Combine cell signatures and ratios
    cell_features = pd.concat([cell_scores, cell_ratios], axis=1).fillna(0)
    
    # Combine pathway and TF activities
    pathway_features = pd.DataFrame(index=transcriptomics.index)
    if pathways is not None and len(pathways) > 0:
        pathway_features = pd.concat([pathway_features, pathways], axis=1)
    if tf_acts is not None and len(tf_acts) > 0:
        pathway_features = pd.concat([pathway_features, tf_acts], axis=1)
    pathway_features = pathway_features.fillna(0)
    
    # Combine lipidomics features
    lipid_features = pd.concat([lipid_individual, lipid_classes], axis=1).fillna(0)
    
    print(f"Transcriptomics: {transcriptomics.shape}")
    print(f"Cell signatures: {cell_features.shape}")
    print(f"Pathways/TFs: {pathway_features.shape}")
    print(f"Lipidomics: {lipid_features.shape}")
    print(f"GSE response: {response_gse.value_counts().to_dict()}")
    print(f"Lipid response: {response_lipid.value_counts().to_dict()}")
    
    # ---- Dataset class ----
    class MTXDataset(Dataset):
        def __init__(self, transcriptomics, lipidomics, cell_sigs, pathways, 
                     response, das28_change=None):
            self.transcriptomics = torch.FloatTensor(transcriptomics) if transcriptomics is not None else None
            self.lipidomics = torch.FloatTensor(lipidomics) if lipidomics is not None else None
            self.cell_sigs = torch.FloatTensor(cell_sigs) if cell_sigs is not None else None
            self.pathways = torch.FloatTensor(pathways) if pathways is not None else None
            self.response = torch.FloatTensor(response)
            self.das28_change = torch.FloatTensor(das28_change) if das28_change is not None else None
        
        def __len__(self):
            return len(self.response)
        
        def __getitem__(self, idx):
            item = {
                "response": self.response[idx],
            }
            if self.transcriptomics is not None:
                item["transcriptomics"] = self.transcriptomics[idx]
            if self.lipidomics is not None:
                item["lipidomics"] = self.lipidomics[idx]
            if self.cell_sigs is not None:
                item["cell_sigs"] = self.cell_sigs[idx]
            if self.pathways is not None:
                item["pathways"] = self.pathways[idx]
            if self.das28_change is not None:
                item["das28_change"] = self.das28_change[idx]
            return item
    
    # ---- Training with cross-validation ----
    # Use GSE93272 data as main dataset (it has treatment response labels)
    
    # Align samples
    common_idx = transcriptomics.index.intersection(response_gse.index)
    common_idx = common_idx.intersection(cell_features.index)
    if len(pathway_features) > 0:
        common_idx = common_idx.intersection(pathway_features.index)
    
    X_trans = transcriptomics.loc[common_idx].values
    X_cell = cell_features.loc[common_idx].values
    X_path = pathway_features.loc[common_idx].values if len(pathway_features.columns) > 0 else np.zeros((len(common_idx), 1))
    y = response_gse.loc[common_idx].values
    
    # For lipidomics: if we don't have matched samples, we'll create synthetic matching
    # In a real setting, you'd have multi-omic data from the same patients
    n_gse = len(common_idx)
    n_lipid = len(lipid_features)
    
    # Simulate matched lipidomics data for GSE patients
    # (In reality, you'd need truly matched data or use transfer learning)
    np.random.seed(42)
    if n_lipid >= n_gse:
        lipid_idx = np.random.choice(n_lipid, n_gse, replace=False)
    else:
        lipid_idx = np.random.choice(n_lipid, n_gse, replace=True)
    X_lipid = lipid_features.values[lipid_idx]
    
    print(f"\nFinal dataset: {n_gse} samples")
    print(f"  Transcriptomics: {X_trans.shape}")
    print(f"  Cell signatures: {X_cell.shape}")
    print(f"  Pathways: {X_path.shape}")
    print(f"  Lipidomics: {X_lipid.shape}")
    print(f"  Response: {np.bincount(y.astype(int))}")
    
    # ---- Cross-validation ----
    n_folds = 5
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    results = {
        "multimodal": {"auroc": [], "auprc": [], "f1": []},
        "transcriptomics_only": {"auroc": [], "auprc": [], "f1": []},
        "xgboost_all": {"auroc": [], "auprc": [], "f1": []},
        "xgboost_trans": {"auroc": [], "auprc": [], "f1": []},
    }
    
    all_predictions = []
    best_model_state = None
    best_auroc = 0
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_trans, y)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold+1}/{n_folds}")
        print(f"{'='*60}")
        
        # Split data
        X_trans_train, X_trans_val = X_trans[train_idx], X_trans[val_idx]
        X_lipid_train, X_lipid_val = X_lipid[train_idx], X_lipid[val_idx]
        X_cell_train, X_cell_val = X_cell[train_idx], X_cell[val_idx]
        X_path_train, X_path_val = X_path[train_idx], X_path[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # ---- Train Multimodal Neural Network ----
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
        
        model = MultimodalMTXPredictor(
            transcriptomics_dim=X_trans.shape[1],
            lipidomics_dim=X_lipid.shape[1],
            cell_signature_dim=X_cell.shape[1],
            pathway_dim=X_path.shape[1],
            latent_dim=128,
            n_attention_heads=4,
            dropout=0.3,
        ).to(device)
        
        criterion = MTXResponseLoss(
            recon_weight=0.1,
            kl_weight=0.005,
            contrastive_weight=0.05,
        )
        
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=0.01
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=100, eta_min=1e-6
        )
        
        # Handle class imbalance with weighted sampler
        class_counts = np.bincount(y_train.astype(int))
        class_weights = 1.0 / class_counts
        sample_weights = class_weights[y_train.astype(int)]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        
        train_dataset = MTXDataset(
            X_trans_train, X_lipid_train, X_cell_train, X_path_train, y_train
        )
        val_dataset = MTXDataset(
            X_trans_val, X_lipid_val, X_cell_val, X_path_val, y_val
        )
        
        train_loader = DataLoader(train_dataset, batch_size=32, sampler=sampler)
        val_loader = DataLoader(val_dataset, batch_size=len(val_dataset))
        
        # Training loop
        best_fold_auroc = 0
        patience = 20
        patience_counter = 0
        
        for epoch in range(200):
            model.train()
            train_loss = 0
            n_batches = 0
            
            for batch in train_loader:
                optimizer.zero_grad()
                
                outputs = model(
                    transcriptomics=batch["transcriptomics"].to(device),
                    lipidomics=batch["lipidomics"].to(device),
                    cell_signatures=batch["cell_sigs"].to(device),
                    pathways=batch["pathways"].to(device),
                )
                
                targets = {
                    "response": batch["response"].to(device),
                    "transcriptomics": batch["transcriptomics"].to(device),
                    "lipidomics": batch["lipidomics"].to(device),
                    "das28_change": batch.get("das28_change"),
                }
                
                loss, loss_dict = criterion(outputs, targets)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
                n_batches += 1
            
            scheduler.step()
            
            # Validation
            model.eval()
            with torch.no_grad():
                for batch in val_loader:
                    outputs = model(
                        transcriptomics=batch["transcriptomics"].to(device),
                        lipidomics=batch["lipidomics"].to(device),
                        cell_signatures=batch["cell_sigs"].to(device),
                        pathways=batch["pathways"].to(device),
                    )
                    
                    val_probs = torch.sigmoid(outputs["response_logit"]).cpu().numpy()
                    val_true = batch["response"].numpy()
                    
                    try:
                        val_auroc = roc_auc_score(val_true, val_probs)
                        val_auprc = average_precision_score(val_true, val_probs)
                    except:
                        val_auroc = 0.5
                        val_auprc = 0.5
            
            if epoch % 20 == 0:
                print(f"  Epoch {epoch:3d}: loss={train_loss/n_batches:.4f}, "
                      f"val_auroc={val_auroc:.4f}, val_auprc={val_auprc:.4f}")
            
            # Early stopping
            if val_auroc > best_fold_auroc:
                best_fold_auroc = val_auroc
                patience_counter = 0
                fold_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch}")
                    break
        
        # Final evaluation with best model
        model.load_state_dict(fold_model_state)
        model.eval()
        
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(
                    transcriptomics=batch["transcriptomics"].to(device),
                    lipidomics=batch["lipidomics"].to(device),
                    cell_signatures=batch["cell_sigs"].to(device),
                    pathways=batch["pathways"].to(device),
                )
                mm_probs = torch.sigmoid(outputs["response_logit"]).cpu().numpy()
                
                # Also get transcriptomics-only prediction
                outputs_trans = model(
                    transcriptomics=batch["transcriptomics"].to(device),
                    lipidomics=None,
                    cell_signatures=None,
                    pathways=None,
                )
                trans_probs = torch.sigmoid(outputs_trans["response_logit"]).cpu().numpy()
        
        val_true = y_val
        
        # Multimodal results
        mm_auroc = roc_auc_score(val_true, mm_probs)
        mm_auprc = average_precision_score(val_true, mm_probs)
        mm_f1 = f1_score(val_true, (mm_probs > 0.5).astype(int))
        results["multimodal"]["auroc"].append(mm_auroc)
        results["multimodal"]["auprc"].append(mm_auprc)
        results["multimodal"]["f1"].append(mm_f1)
        
        # Transcriptomics-only results
        trans_auroc = roc_auc_score(val_true, trans_probs)
        trans_auprc = average_precision_score(val_true, trans_probs)
        trans_f1 = f1_score(val_true, (trans_probs > 0.5).astype(int))
        results["transcriptomics_only"]["auroc"].append(trans_auroc)
        results["transcriptomics_only"]["auprc"].append(trans_auprc)
        results["transcriptomics_only"]["f1"].append(trans_f1)
        
        # ---- XGBoost baselines ----
        # All features concatenated
        X_all_train = np.hstack([X_trans_train, X_lipid_train, X_cell_train, X_path_train])
        X_all_val = np.hstack([X_trans_val, X_lipid_val, X_cell_val, X_path_val])
        
        xgb_all = XGBoostBaseline()
        xgb_all.fit(X_all_train, y_train, X_all_val, y_val)
        xgb_all_probs = xgb_all.predict_proba(X_all_val)
        
        xgb_all_auroc = roc_auc_score(val_true, xgb_all_probs)
        xgb_all_auprc = average_precision_score(val_true, xgb_all_probs)
        xgb_all_f1 = f1_score(val_true, (xgb_all_probs > 0.5).astype(int))
        results["xgboost_all"]["auroc"].append(xgb_all_auroc)
        results["xgboost_all"]["auprc"].append(xgb_all_auprc)
        results["xgboost_all"]["f1"].append(xgb_all_f1)
        
        # Transcriptomics only XGBoost
        xgb_trans = XGBoostBaseline()
        xgb_trans.fit(X_trans_train, y_train, X_trans_val, y_val)
        xgb_trans_probs = xgb_trans.predict_proba(X_trans_val)
        
        xgb_trans_auroc = roc_auc_score(val_true, xgb_trans_probs)
        results["xgboost_trans"]["auroc"].append(xgb_trans_auroc)
        results["xgboost_trans"]["auprc"].append(average_precision_score(val_true, xgb_trans_probs))
        results["xgboost_trans"]["f1"].append(f1_score(val_true, (xgb_trans_probs > 0.5).astype(int)))
        
        print(f"\nFold {fold+1} Results:")
        print(f"  Multimodal NN:    AUROC={mm_auroc:.4f}  AUPRC={mm_auprc:.4f}  F1={mm_f1:.4f}")
        print(f"  Trans-only NN:    AUROC={trans_auroc:.4f}  AUPRC={trans_auprc:.4f}  F1={trans_f1:.4f}")
        print(f"  XGBoost (all):    AUROC={xgb_all_auroc:.4f}  AUPRC={xgb_all_auprc:.4f}")
        print(f"  XGBoost (trans):  AUROC={xgb_trans_auroc:.4f}")
        
        # Track best model
        if mm_auroc > best_auroc:
            best_auroc = mm_auroc
            best_model_state = fold_model_state
        
        # Save predictions
        all_predictions.append({
            "fold": fold,
            "val_idx": val_idx,
            "y_true": val_true,
            "mm_probs": mm_probs,
            "xgb_probs": xgb_all_probs,
        })
    
    # ---- Summary ----
    print(f"\n{'='*60}")
    print("CROSS-VALIDATION SUMMARY")
    print(f"{'='*60}")
    
    for model_name, metrics in results.items():
        auroc_mean = np.mean(metrics["auroc"])
        auroc_std = np.std(metrics["auroc"])
        auprc_mean = np.mean(metrics["auprc"])
        f1_mean = np.mean(metrics["f1"])
        print(f"{model_name:25s}: AUROC={auroc_mean:.4f}±{auroc_std:.4f}  "
              f"AUPRC={auprc_mean:.4f}  F1={f1_mean:.4f}")
    
    # Save results
    os.makedirs("/data/results", exist_ok=True)
    
    with open("/data/results/cv_results.pkl", "wb") as f:
        pickle.dump(results, f)
    
    with open("/data/results/predictions.pkl", "wb") as f:
        pickle.dump(all_predictions, f)
    
    # Save best model
    torch.save(best_model_state, "/data/results/best_multimodal_model.pt")
    
    # Save JSON summary
    summary = {}
    for model_name, metrics in results.items():
        summary[model_name] = {
            "auroc_mean": float(np.mean(metrics["auroc"])),
            "auroc_std": float(np.std(metrics["auroc"])),
            "auprc_mean": float(np.mean(metrics["auprc"])),
            "f1_mean": float(np.mean(metrics["f1"])),
        }
    
    with open("/data/results/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    volume.commit()
    
    return summary


@app.function(
    image=ml_image,
    volumes={"/data": volume},
    timeout=3600,
    gpu="T4",
    memory=16384,
)
def hyperparameter_search():
    """
    Optuna-based hyperparameter optimization.
    Run this if time permits after the initial training.
    """
    import optuna
    import torch
    import numpy as np
    import pickle
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from model import MultimodalMTXPredictor, MTXResponseLoss
    
    # Load data (same as train_multimodal)
    with open("/data/processed/gse93272_features_enriched.pkl", "rb") as f:
        gse_data = pickle.load(f)
    with open("/data/processed/lipidomics_features.pkl", "rb") as f:
        lipid_data = pickle.load(f)
    with open("/data/processed/cell_deconvolution.pkl", "rb") as f:
        deconv_data = pickle.load(f)
    
    # Prepare data (abbreviated — same logic as train_multimodal)
    # ... [data preparation code] ...
    
    def objective(trial):
        latent_dim = trial.suggest_categorical("latent_dim", [64, 128, 256])
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        kl_weight = trial.suggest_float("kl_weight", 0.001, 0.1, log=True)
        recon_weight = trial.suggest_float("recon_weight", 0.01, 0.5, log=True)
        contrastive_weight = trial.suggest_float("contrastive_weight", 0.01, 0.5, log=True)
        n_heads = trial.suggest_categorical("n_heads", [2, 4, 8])
        
        # Quick 3-fold CV
        aurocs = []
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        
        # [training loop with early stopping at 50 epochs]
        # [collect aurocs]
        
        return np.mean(aurocs)
    
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=50, timeout=3600)
    
    print(f"Best params: {study.best_params}")
    print(f"Best AUROC: {study.best_value:.4f}")
    
    with open("/data/results/optuna_study.pkl", "wb") as f:
        pickle.dump(study, f)
    
    volume.commit()
    return study.best_params

@app.local_entrypoint()
def main():
    # This lets you run 'modal run train.py' standalone
    train_multimodal.remote()