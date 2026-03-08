# modal_app/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ModalityEncoder(nn.Module):
    """
    Encodes a single data modality into a shared latent space.
    Uses residual connections and layer normalization for stability.
    """
    def __init__(self, input_dim, hidden_dims, latent_dim, dropout=0.3):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        for hdim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hdim),
                nn.LayerNorm(hdim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hdim
        
        self.encoder = nn.Sequential(*layers)
        self.to_latent = nn.Linear(prev_dim, latent_dim)
        self.to_mu = nn.Linear(prev_dim, latent_dim)
        self.to_logvar = nn.Linear(prev_dim, latent_dim)
    
    def forward(self, x):
        h = self.encoder(x)
        mu = self.to_mu(h)
        logvar = self.to_logvar(h)
        
        # Reparameterization trick
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu
        
        return z, mu, logvar


class CrossModalAttention(nn.Module):
    """
    Cross-attention between modalities.
    Allows each modality to attend to information from other modalities.
    Inspired by Noetik's approach to learning cross-modal biological relationships.
    """
    def __init__(self, latent_dim, n_heads=4, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(latent_dim)
        self.norm2 = nn.LayerNorm(latent_dim)
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 4, latent_dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, query, key_value):
        """
        query: (batch, latent_dim) - the modality being enriched
        key_value: (batch, n_modalities, latent_dim) - other modalities
        """
        # Add sequence dimension to query
        q = query.unsqueeze(1)  # (batch, 1, latent_dim)
        
        # Cross-attention
        attn_out, attn_weights = self.attention(q, key_value, key_value)
        attn_out = self.norm1(q + attn_out)
        
        # FFN
        ffn_out = self.ffn(attn_out)
        out = self.norm2(attn_out + ffn_out)
        
        return out.squeeze(1), attn_weights


class MultimodalMTXPredictor(nn.Module):
    """
    Noetik-inspired multimodal architecture for predicting MTX response.
    
    Architecture:
    1. Modality-specific encoders (transcriptomics, lipidomics, cell signatures)
    2. Cross-modal attention fusion
    3. Shared biological latent space
    4. Prediction head with uncertainty estimation
    
    Key insight: The model learns to integrate different biological views
    (gene expression, lipid profiles, cell type compositions) into a unified
    representation that captures the patient's immune state.
    """
    def __init__(
        self,
        transcriptomics_dim,
        lipidomics_dim,
        cell_signature_dim,
        pathway_dim,
        latent_dim=128,
        n_attention_heads=4,
        dropout=0.3,
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        
        # ---- Modality-specific encoders ----
        self.transcriptomics_encoder = ModalityEncoder(
            transcriptomics_dim, [512, 256], latent_dim, dropout
        )
        
        self.lipidomics_encoder = ModalityEncoder(
            lipidomics_dim, [128, 64], latent_dim, dropout
        )
        
        self.cell_signature_encoder = ModalityEncoder(
            cell_signature_dim, [64, 64], latent_dim, dropout
        )
        
        self.pathway_encoder = ModalityEncoder(
            pathway_dim, [64, 64], latent_dim, dropout
        )
        
        # ---- Modality embeddings (learnable) ----
        self.modality_embeddings = nn.Embedding(4, latent_dim)
        
        # ---- Cross-modal attention layers ----
        self.cross_attention_layers = nn.ModuleList([
            CrossModalAttention(latent_dim, n_attention_heads, dropout)
            for _ in range(3)  # 3 layers of cross-attention
        ])
        
        # ---- Fusion layer ----
        self.fusion = nn.Sequential(
            nn.Linear(latent_dim * 4, latent_dim * 2),
            nn.LayerNorm(latent_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        
        # ---- Prediction heads ----
        # Binary classification: responder vs non-responder
        self.response_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        
        # Regression: predict DAS28 change
        self.das28_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),  # mean + log_variance (heteroscedastic)
        )
        
        # ---- Auxiliary: modality reconstruction (self-supervised) ----
        self.transcriptomics_decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Linear(256, transcriptomics_dim),
        )
        
        self.lipidomics_decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, lipidomics_dim),
        )
    
    def encode_modalities(self, transcriptomics, lipidomics, cell_signatures, pathways,
                          mask=None):
        """
        Encode each modality. Supports missing modalities via masking.
        mask: dict of booleans indicating which modalities are available
        """
        z_list = []
        mu_list = []
        logvar_list = []
        
        # Encode each modality
        encoders = [
            (self.transcriptomics_encoder, transcriptomics, 0),
            (self.lipidomics_encoder, lipidomics, 1),
            (self.cell_signature_encoder, cell_signatures, 2),
            (self.pathway_encoder, pathways, 3),
        ]
        
        for encoder, data, mod_idx in encoders:
            if data is not None:
                z, mu, logvar = encoder(data)
                # Add modality embedding
                mod_emb = self.modality_embeddings(
                    torch.tensor(mod_idx, device=z.device)
                )
                z = z + mod_emb
                z_list.append(z)
                mu_list.append(mu)
                logvar_list.append(logvar)
            else:
                # Missing modality: use learnable default
                batch_size = transcriptomics.shape[0] if transcriptomics is not None else lipidomics.shape[0]
                mod_emb = self.modality_embeddings(
                    torch.tensor(mod_idx, device=next(self.parameters()).device)
                )
                z_list.append(mod_emb.unsqueeze(0).expand(batch_size, -1))
                mu_list.append(torch.zeros(batch_size, self.latent_dim, device=mod_emb.device))
                logvar_list.append(torch.zeros(batch_size, self.latent_dim, device=mod_emb.device))
        
        return z_list, mu_list, logvar_list
    
    def forward(self, transcriptomics=None, lipidomics=None, 
                cell_signatures=None, pathways=None):
        """
        Forward pass with optional missing modalities.
        """
        # Encode
        z_list, mu_list, logvar_list = self.encode_modalities(
            transcriptomics, lipidomics, cell_signatures, pathways
        )
        
        # Stack for cross-attention: (batch, n_modalities, latent_dim)
        z_stack = torch.stack(z_list, dim=1)
        
        # Cross-modal attention: each modality attends to all others
        enriched = []
        for i, z in enumerate(z_list):
            # Mask out self from key-value
            other_indices = [j for j in range(len(z_list)) if j != i]
            kv = z_stack[:, other_indices, :]
            
            z_enriched = z
            for attn_layer in self.cross_attention_layers:
                z_enriched, _ = attn_layer(z_enriched, kv)
            enriched.append(z_enriched)
        
        # Concatenate all enriched modality representations
        z_concat = torch.cat(enriched, dim=-1)
        
        # Fuse
        z_fused = self.fusion(z_concat)
        
        # Predictions
        response_logit = self.response_head(z_fused)
        das28_pred = self.das28_head(z_fused)
        das28_mean = das28_pred[:, 0]
        das28_log_var = das28_pred[:, 1]
        
        # Reconstruction (self-supervised auxiliary loss)
        transcriptomics_recon = self.transcriptomics_decoder(z_fused)
        lipidomics_recon = self.lipidomics_decoder(z_fused)
        
        return {
            "response_logit": response_logit.squeeze(-1),
            "das28_mean": das28_mean,
            "das28_log_var": das28_log_var,
            "transcriptomics_recon": transcriptomics_recon,
            "lipidomics_recon": lipidomics_recon,
            "z_fused": z_fused,
            "z_modalities": z_list,
            "mu_list": mu_list,
            "logvar_list": logvar_list,
        }


class MTXResponseLoss(nn.Module):
    """
    Multi-task loss function combining:
    1. Binary cross-entropy for response prediction
    2. Heteroscedastic regression loss for DAS28
    3. VAE KL divergence for regularization
    4. Reconstruction loss for self-supervised learning
    5. Contrastive loss for modality alignment
    """
    def __init__(self, recon_weight=0.1, kl_weight=0.01, contrastive_weight=0.1):
        super().__init__()
        self.recon_weight = recon_weight
        self.kl_weight = kl_weight
        self.contrastive_weight = contrastive_weight
    
    def forward(self, outputs, targets):
        """
        targets: dict with keys 'response', 'das28_change', 
                 'transcriptomics', 'lipidomics'
        """
        losses = {}
        
        # 1. Response prediction loss (focal loss for class imbalance)
        response_logit = outputs["response_logit"]
        response_target = targets["response"].float()
        
        bce = F.binary_cross_entropy_with_logits(
            response_logit, response_target, reduction='none'
        )
        # Focal loss modification
        pt = torch.exp(-bce)
        focal_loss = ((1 - pt) ** 2 * bce).mean()
        losses["response"] = focal_loss
        
        # 2. DAS28 regression (heteroscedastic)
        if "das28_change" in targets and targets["das28_change"] is not None:
            das28_mean = outputs["das28_mean"]
            das28_log_var = outputs["das28_log_var"]
            das28_target = targets["das28_change"]
            
            # Negative log-likelihood of Gaussian
            precision = torch.exp(-das28_log_var)
            nll = 0.5 * (precision * (das28_target - das28_mean)**2 + das28_log_var)
            losses["das28"] = nll.mean()
        
        # 3. KL divergence
        kl_total = 0
        for mu, logvar in zip(outputs["mu_list"], outputs["logvar_list"]):
            kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
            kl_total += kl.mean()
        losses["kl"] = self.kl_weight * kl_total
        
        # 4. Reconstruction loss
        if targets.get("transcriptomics") is not None:
            recon_loss_t = F.mse_loss(
                outputs["transcriptomics_recon"], targets["transcriptomics"]
            )
            losses["recon_transcriptomics"] = self.recon_weight * recon_loss_t
        
        if targets.get("lipidomics") is not None:
            recon_loss_l = F.mse_loss(
                outputs["lipidomics_recon"], targets["lipidomics"]
            )
            losses["recon_lipidomics"] = self.recon_weight * recon_loss_l
        
        # 5. Cross-modal contrastive loss (NT-Xent / InfoNCE style)
        if len(outputs["z_modalities"]) >= 2:
            z1 = F.normalize(outputs["z_modalities"][0], dim=-1)
            z2 = F.normalize(outputs["z_modalities"][1], dim=-1)
            
            # Positive pairs: same sample across modalities
            # Negative pairs: different samples
            similarity = torch.mm(z1, z2.t()) / 0.07  # temperature
            labels = torch.arange(z1.shape[0], device=z1.device)
            contrastive = F.cross_entropy(similarity, labels)
            losses["contrastive"] = self.contrastive_weight * contrastive
        
        # Total loss
        total = sum(losses.values())
        losses["total"] = total
        
        return total, losses


# ============================================================
# Simpler baseline model for comparison (XGBoost wrapper)
# ============================================================
class XGBoostBaseline:
    """XGBoost baseline for unimodal and concatenated multimodal."""
    
    def __init__(self):
        from xgboost import XGBClassifier
        self.model = XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=1.0,
            eval_metric='logloss',
            use_label_encoder=False,
            random_state=42,
        )
    
    def fit(self, X, y, X_val=None, y_val=None):
        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(
            X, y,
            eval_set=eval_set,
            verbose=False,
        )
        return self
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]
    
    def feature_importance(self):
        return self.model.feature_importances_