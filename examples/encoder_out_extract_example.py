##############################################################
# This shows an example for extracting TabPFN encoder output
##############################################################

#%%
# Imports
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

#%%
# First, direct to modified local TabPFN version
import sys

LOCAL_TPFN = r"C:/My Files/repos/TabPFN-main/src"   # navigate to the source folder in the cloned repo on your local machine

if LOCAL_TPFN not in sys.path:
    sys.path.insert(0, LOCAL_TPFN)

from tabpfn.model_loading import load_model

import tabpfn
print("Using TabPFN from:", tabpfn.__file__)    # Checks if local version is being used
#%%
# Load testing data
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion
from tabpfn_extensions.embedding import TabPFNEmbedding

# ------------------------------------------------------------
# Load a regression dataset
# ------------------------------------------------------------
X, y = load_diabetes(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------------------------------------
# Initialize TabPFN regressor
# ------------------------------------------------------------
reg = TabPFNRegressor.create_default_for_version(
    ModelVersion.V2,
    device=device,
)

# ------------------------------------------------------------
# Fit model (standard TabPFN inference-style fit)
# ------------------------------------------------------------
reg.fit(X_train, y_train)

#%%
# ============================================================
# 1) High-level: Extract label-token embeddings (recommended)
# ============================================================

embedding_extractor = TabPFNEmbedding(
    tabpfn_reg=reg,
    n_fold=0,
)

embedding_extractor.fit(X_train, y_train)

Z_train = embedding_extractor.get_embeddings(
    X_train,
    y_train,
    X_test,
    data_source="train",
)

Z_test = embedding_extractor.get_embeddings(
    X_train,
    y_train,
    X_test,
    data_source="test",
)

print("Train embeddings shape:", Z_train.shape)
print("Test embeddings shape :", Z_test.shape)
# (n_estimators, n_samples, embedding_dim)

#%%
# ============================================================
# 2) Low-level: Direct encoder hidden-state extraction
#    (research / diagnostic use)
# ============================================================

@torch.no_grad()
def extract_all_encoder_layer_embeddings(
    reg,
    X,
    y,
    *,
    device,
    pool="mean",
):
    model = reg.model_
    model.train()   # 🔑 enable stochasticity (dropout, layer dropout)

    X = torch.as_tensor(X, dtype=torch.float32, device=device).unsqueeze(0)
    y = torch.as_tensor(y, dtype=torch.float32, device=device).unsqueeze(0)

    embeddings = {}

    for est_idx in range(reg.n_estimators):
        out = model(
            X,
            y,
            only_return_standard_out=False,
            return_hidden_states=True,
        )

        hidden_states = out["hidden_states"]
        layer_dict = {}

        for layer_idx, hs in enumerate(hidden_states):
            # hs: (B, S, F+1, E)
            if pool == "mean":
                z = hs.mean(dim=(1, 2))
            elif pool == "cls":
                z = hs[:, -1, -1]
            else:
                raise ValueError(pool)

            layer_dict[layer_idx] = z.cpu()

        embeddings[est_idx] = layer_dict

    model.eval()  # restore default
    return embeddings

def stack_encoder_embeddings(encoder_embeddings):
    """
    Converts:
        dict[est_idx][layer_idx] -> (N, E)
    into:
        array (n_estimators, n_layers, N, E)
    """
    est_indices = sorted(encoder_embeddings.keys())
    layer_indices = sorted(encoder_embeddings[est_indices[0]].keys())

    stacked = []

    for est_idx in est_indices:
        layers = []
        for layer_idx in layer_indices:
            layers.append(encoder_embeddings[est_idx][layer_idx])
        stacked.append(np.stack(layers, axis=0))   # (n_layers, N, E)

    return np.stack(stacked, axis=0)                # (n_estimators, n_layers, N, E)

#%%
# ============================================================
# Extract embeddings from ALL encoder layers
# ============================================================

encoder_embeddings = extract_all_encoder_layer_embeddings(
    reg,
    X_train,
    y_train,
    device=device,
)

Z = stack_encoder_embeddings(encoder_embeddings)

print("Final shape:", Z.shape)

# ============================================================
# Notes
# ============================================================
# - encoder_embeddings[layer_idx] gives a (N, E) matrix
# - These are pooled encoder hidden states
# - They are NOT token embeddings and NOT decoder outputs
# ============================================================

