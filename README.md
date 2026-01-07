# Modified TabPFN – Encoder & Label-Token Embedding Hooks

This repository contains a **research-oriented modification of TabPFN** that exposes internal representations for analysis, diagnostics, and representation learning experiments.

The primary additions are **explicit, opt-in hooks** that allow extraction of:

- hidden states from **individual transformer encoder layers**
- final **label-token embeddings** used internally by TabPFN for prediction

This repository is intended for **research and experimentation**, not for production deployment.

---

## ❗ Non-Affiliation Disclaimer

This repository is **not affiliated with, endorsed by, or maintained by the TabPFN / Prior Labs team**.

- TabPFN is developed and maintained by Prior Labs GmbH  
- This fork modifies internal forward passes solely for research inspection  
- Any conclusions, analyses, or claims made using this code are **our own**

If you are looking for the official implementation, please refer to the original TabPFN repository at https://github.com/PriorLabs/TabPFN

---

## Original TabPFN Embedding Functionality (TabPFN “Embeddings”)

**TabPFN embeddings are the final hidden states of the label token**, not feature-token embeddings.

The embedding extractor returns:

```
output["train_embeddings"]
output["test_embeddings"]
```

#### What These Embeddings Are

- Final hidden-state representations of the **label (y) token**
- Computed after full attention over:
  - feature tokens
  - training rows
  - training labels

Shape returned by the embedding interface:

```
(n_estimators, n_samples, embedding_dim)
```

These embeddings represent the model’s **internal belief state** about the target conditioned on the training context.

---

### What These Embeddings Are Not

It is important to be explicit about what is *not* being exposed.

**Not feature embeddings**
- These are not per-feature or per-column representations
- Feature tokens remain internal and are not pooled by default

**Not raw encoder outputs**
- They are post-attention, post-mixing representations
- Extracted after the final encoder layer

**Not model parameters or weights**
- These are activations, not learned weights
- They change with input data and conditioning context

**Not guaranteed to be meaningful under distribution shift**
- Test embeddings are meaningful only insofar as:
  - the test data is predictable from the training context
  - the learned inductive bias remains valid

---

## How to Extract Token Embeddings

```
from tabpfn_extensions.embedding import TabPFNEmbedding

embedding_extractor = TabPFNEmbedding(tabpfn_reg=reg, n_fold=0)
embedding_extractor.fit(X_train, y_train)

Z_train = embedding_extractor.get_embeddings(
    X_train, y_train, X_test, data_source="train"
)

Z_test = embedding_extractor.get_embeddings(
    X_train, y_train, X_test, data_source="test"
)
```

Output shape:

```
(n_estimators, n_samples, embedding_dim)
```

## What This Modification Adds

### Encoder Hidden-State Extraction

The transformer encoder stack (`transformer_encoder`) has been instrumented to optionally return **per-layer hidden states** during a forward pass.

This is controlled via:

```
return_hidden_states=True
```

When enabled, the forward pass returns:

```
output["hidden_states"]
```

where:

```
hidden_states[k] = output after encoder layer k
```

#### Shape Conventions

Each encoder hidden state has shape:

```
(B, S, F+1, E)
```

where:

- `B` = batch size  
- `S` = number of rows (training + test rows processed)  
- `F+1` = feature tokens plus the label token  
- `E` = embedding dimension  

These are **raw transformer encoder states**, before decoding and head projection.

---

### Extracting Encoder Hidden States Directly (Research / Diagnostic Use)

The repository provides a **low-level, estimator-aware extraction path** that exposes encoder hidden states **per estimator and per layer**.

Key properties of this extraction:

- Runs the model in `train()` mode to enable:
  - dropout
  - layer dropout
- Repeats forward passes across `n_estimators`
- Returns **all encoder layers**, not just the final layer
- Supports explicit pooling strategies

Example usage:

```
encoder_embeddings = extract_all_encoder_layer_embeddings(
    reg,
    X_train,
    y_train,
    device=device,
)
```

The raw output structure is:

```
encoder_embeddings[estimator_index][layer_index] -> (N, E)
```

A helper function converts this into a single tensor:

```
Z = stack_encoder_embeddings(encoder_embeddings)
```

Final stacked shape:

```
(n_estimators, n_layers, n_samples, embedding_dim)
```

#### Pooling Options

Pooling is applied to the encoder hidden states of shape `(B, S, F+1, E)`:

- `"mean"`: mean over sequence and token dimensions  
- `"cls"`: select the label token at the final position  

Pooling choice is explicit and controlled in the extraction function.

---

## Why This Is Useful

These hooks enable:

- studying estimator-to-estimator variability
- probing representation geometry across layers


---

## 🔧 Modifications to the Original TabPFN Repository

This repository is a **forked and modified version of TabPFN** created solely for **research and experimentation**.

### Telemetry Disabled

All telemetry or usage reporting functionality present in the original repository has been **disabled** to allow offline execution

---

### Encoder Hidden-State Hooks Added

**Location**

```
src/tabpfn/architectures/base/transformer.py
```

**What Was Added**

- A `return_hidden_states` flag propagated through the transformer encoder
- The internal `LayerStack` supports returning **all intermediate layer outputs**
- Hidden states are exposed via:

```
output["hidden_states"]
```

where:

```
hidden_states[i] corresponds to encoder layer i
```

Each entry contains the **post-attention, post-MLP** representation at that layer.

**What This Is Not**

- Not token embeddings
- Not decoder outputs
- Not learned lookup embeddings

These are **contextual, data-dependent latent representations** produced by the encoder.

---

## 🚀 How to Run This Repository

This repository must be used **locally**, as it modifies internal TabPFN source files.  
It cannot be used as a drop-in replacement via `pip install tabpfn`.

### 1️⃣ Clone the Repository

```
git clone <this-repository-url>
cd <this-repository-name>
```

The modified TabPFN source lives under `src/`.

---

### 2️⃣ Point Python to the Local TabPFN Version

Insert the local `src/` path **before importing TabPFN**:

```
import sys

LOCAL_TPFN = "/path/to/this/repo/src"
if LOCAL_TPFN not in sys.path:
    sys.path.insert(0, LOCAL_TPFN)

import tabpfn
print("Using TabPFN from:", tabpfn.__file__)
```

This ensures the modified version is used instead of a pip-installed release.

---

### 3️⃣ Run the Provided Example

An end-to-end example is available in the `examples/` directory:

```
python examples/encoder_out_extract_example.py
```

The example demonstrates:

- standard TabPFN regression fitting
- label-token embedding extraction
- estimator-aware, per-layer encoder hidden-state extraction

---

## ✅ Summary

```
Change                     Purpose
--------------------------------------------------------
Telemetry disabled         Offline, execution
Hidden-state hooks         Representation analysis
No architecture changes    Core TabPFN behavior preserved
```

All additions are **strictly opt-in** and do not alter default TabPFN inference unless explicitly enabled.
