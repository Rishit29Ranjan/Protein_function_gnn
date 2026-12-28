# GNN-Based Protein Function Prediction (GO Molecular Function)

Predicts **Gene Ontology (GO) Molecular Function** terms from protein sequences and AlphaFold 3D structures using **ESM-2** embeddings and a **GATv2** Graph Neural Network, evaluated under a leakage-free **30% sequence-identity split (MMseqs2)**.

## Pipeline
`UniProt + AlphaFold DB` → `GO label propagation` → `MMseqs2 30% cluster split` → `ESM-2 (35M) embeddings` → `Baselines + GATv2` → `Fmax / Smin / AUPR`

- **Dataset:** 5,983 reviewed UniProt proteins (length 50–500) matched to AlphaFold C$\alpha$ structures, spanning **328 GO-MF terms** (avg 10.8 labels/protein).
- **Split:** 3,366 MMseqs2 clusters at 30% identity (`4,804` train / `581` val / `598` test).
- **Graph:** C$\alpha$ contact graph ($\leq 10\text{ \AA}$, max 24 neighbors), 16 RBF distance + sequence-separation edge features, ESM-2 (480-d) + pLDDT node features.

## Results (Test Set, $n=598$)

| Model | $F_{\max}$ | 95% CI | $S_{\min}$ ↓ | AUPR (micro) | AUPR (macro) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `train_prior` | 0.3002 | — | — | 0.2268 | 0.0315 |
| `mmseqs_knn` | 0.4504 | [0.415, 0.481] | 10.097 | 0.3050 | 0.2750 |
| `esm_mlp` | **0.5975** | [0.576, 0.620] | 9.004 | 0.6062 | 0.4102 |
| `gnn_only` | 0.5935 | [0.571, 0.614] | 9.004 | 0.5961 | 0.4110 |
| `gnn_esm` (fusion) | 0.5952 | [0.573, 0.619] | **8.900** | **0.6076** | **0.4218** |

*On the strict subset (no hit or $<30\%$ identity to train, $n=384$):* `esm_mlp` **0.537**, `gnn_only` 0.532, `gnn_esm` 0.528, `mmseqs_knn` 0.180.

## Key Takeaway
Both sequence and structure models beat homology transfer (`mmseqs_knn`) by **+0.145 to +0.147 $F_{\max}$** overall and by **+0.35 $F_{\max}$** on low-identity proteins. Late fusion (`gnn_esm`) achieves the best $S_{\min}$ and AUPR, while paired bootstrap tests show overlapping $F_{\max}$ CIs with `esm_mlp` at this dataset scale (6k proteins, ESM-2 35M).

## Run
Open in **Google Colab** (`Runtime > Change runtime type > T4 GPU`) and run top-to-bottom. Set `CFG["use_drive"] = True` to cache structures, embeddings, and checkpoints in Google Drive.

```bash
pip install torch_geometric obonet transformers
