"""
Part E: PySpark Wheel Integration & PyTorch Deep Learning (Unit V / CO4 - 6 Marks).

Implements:
1. Imports `run_spark_etl_and_audit` from the packaged `.whl` (`saas_spark_audit`).
2. Prepares PyTorch `TensorDataset` & `DataLoader` from PySpark DataFrame features
   using a leak-free train/test split & scaler fit only on training rows.
3. Trains a dual-head PyTorch neural network (`SaaSChurnLTVNet`) predicting both
   Churn Probability (`BCEWithLogitsLoss`) and Customer LTV (`MSELoss`).
4. Evaluates test ROC-AUC (Churn) and Test R2 / RMSE (LTV), saving weights to disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from saas_spark_audit import run_spark_etl_and_audit


class SaaSChurnLTVNet(nn.Module):
    """Beginner-friendly dual-head MLP for joint SaaS Churn & LTV prediction."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.churn_head = nn.Linear(32, 1)
        self.ltv_head = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        churn_logit = self.churn_head(h).squeeze(-1)
        ltv_pred_scaled = self.ltv_head(h).squeeze(-1)
        return churn_logit, ltv_pred_scaled


def train_pytorch_from_spark_features(
    features_df: pd.DataFrame,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    model_path: str | Path = "outputs/models/saas_churn_ltv_net.pt",
) -> Dict[str, Any]:
    """Train and evaluate `SaaSChurnLTVNet` on features produced by PySpark."""
    torch.manual_seed(42)
    np.random.seed(42)

    num_cols = [
        "seats",
        "mrr",
        "is_annual",
        "avg_api_calls",
        "avg_active_users",
        "avg_tickets",
        "avg_nps",
        "seat_utilization",
        "api_per_seat",
        "mrr_rank_in_plan",
    ]
    cat_cols = ["plan_tier", "region", "company_size"]

    X = features_df[num_cols + cat_cols]
    y_churn = features_df["churned"].to_numpy(dtype=np.float32)
    y_ltv = features_df["ltv_realized"].to_numpy(dtype=np.float32)

    X_train, X_test, yc_train, yc_test, yl_train, yl_test = train_test_split(
        X, y_churn, y_ltv, test_size=0.20, stratify=y_churn, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    X_train_np = preprocessor.fit_transform(X_train).astype(np.float32)
    X_test_np = preprocessor.transform(X_test).astype(np.float32)

    # Standardize LTV target using training stats only for stable neural training
    ltv_mean = float(yl_train.mean())
    ltv_std = float(max(yl_train.std(), 1.0))
    yl_train_scaled = ((yl_train - ltv_mean) / ltv_std).astype(np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(X_train_np),
        torch.from_numpy(yc_train),
        torch.from_numpy(yl_train_scaled),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = SaaSChurnLTVNet(in_features=X_train_np.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    bce_loss_fn = nn.BCEWithLogitsLoss()
    mse_loss_fn = nn.MSELoss()

    loss_history = []
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        for bx, by_churn, by_ltv in train_loader:
            optimizer.zero_grad()
            logit, ltv_hat = model(bx)
            loss = bce_loss_fn(logit, by_churn) + mse_loss_fn(ltv_hat, by_ltv)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(bx)
        loss_history.append(round(epoch_loss / len(train_ds), 4))

    model.eval()
    with torch.no_grad():
        test_logits, test_ltv_scaled = model(torch.from_numpy(X_test_np))
        churn_probs = torch.sigmoid(test_logits).numpy()
        ltv_preds = test_ltv_scaled.numpy() * ltv_std + ltv_mean

    out_model = Path(model_path)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "in_features": X_train_np.shape[1],
            "ltv_mean": ltv_mean,
            "ltv_std": ltv_std,
        },
        out_model,
    )

    return {
        "n_train": int(len(X_train_np)),
        "n_test": int(len(X_test_np)),
        "n_input_features": int(X_train_np.shape[1]),
        "epochs": epochs,
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
        "churn_test_roc_auc": round(float(roc_auc_score(yc_test, churn_probs)), 4),
        "ltv_test_r2": round(float(r2_score(yl_test, ltv_preds)), 4),
        "ltv_test_rmse": round(float(root_mean_squared_error(yl_test, ltv_preds)), 2),
        "model_path": str(out_model),
    }


def run_part_e(
    raw_dir: str | Path = "data/raw",
    plan_output_path: str | Path = "outputs/catalyst_plan.txt",
) -> Dict[str, Any]:
    """Run packaged PySpark ETL/audit + PyTorch Deep Learning training."""
    spark_res = run_spark_etl_and_audit(raw_dir=raw_dir, plan_output_path=plan_output_path)
    dl_res = train_pytorch_from_spark_features(spark_res["features_df"])
    return {
        "spark_rdd_audit": spark_res["rdd_audit_df"],
        "catalyst_plan_path": spark_res["catalyst_plan_path"],
        "catalyst_plan_preview": spark_res["catalyst_plan_preview"],
        "dl_metrics": dl_res,
    }
