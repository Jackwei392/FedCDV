# FedCDV: Federated Graph Anomaly Detection via Complementary Deviation Views

PyTorch implementation of FedCDV, an unsupervised method for federated graph anomaly detection. FedCDV trains a Context-aware Encoder and a Distribution-aware Autoencoder with FedAvg. Each client then scores its nodes from two views, the Local-Context Deviation View and the Distributional Deviation View, and a node receives a high anomaly score if it deviates strongly in either view.

![Overall framework of FedCDV](framework.png)

## Requirements

The code was run with the following versions.

- Python 3.11.18
- PyTorch 2.7.1
- NumPy 1.26.4
- SciPy 1.13.1
- scikit-learn 1.5.2

FedCDV runs on the CPU. No GPU is needed.

## Files

| File | Contents |
| --- | --- |
| `run.py` | Entry point: training, scoring, and evaluation |
| `model.py` | The two models and their local objectives, including the Prototype-aware Regularization |
| `federated.py` | Local training, FedAvg, and federated prototypes |
| `scoring.py` | The two deviation views and the scoring rules |
| `utils.py` | Data loading, client-local preprocessing, W-AUROC, and W-AP |
| `dataset/` | The six datasets |
| `partitions/` | The METIS partitions used in the paper |
| `framework.png` | The framework figure shown above |

## Datasets

| Dataset | Nodes | Edges | Attributes | Anomalies | Anomaly type | Source |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Amazon | 10,224 | 175,608 | 25 | 693 | Real | [TAM](https://github.com/mala-lab/TAM-master), originally [CARE-GNN](https://github.com/YingtongDou/CARE-GNN) |
| Reddit | 10,984 | 78,516 | 64 | 366 | Real | [PyGOD](https://github.com/pygod-team/data) |
| YelpChi | 23,831 | 49,315 | 32 | 1,217 | Real | TAM, originally CARE-GNN |
| Cora | 2,708 | 5,803 | 1,433 | 150 | Injected | [FedDCL](https://github.com/weihus/FedDCL) |
| ACM | 16,484 | 74,073 | 8,337 | 597 | Injected | TAM, originally [CoLA](https://github.com/yixinliu233/CoLA) |
| BlogCatalog | 5,196 | 172,783 | 8,189 | 300 | Injected | TAM, originally CoLA |

Amazon and YelpChi are the subgraphs used by TAM, not the full CARE-GNN graphs. All graphs are stored as undirected and unweighted, without self-loops. Attributes are not normalized. The datasets belong to their original authors and are included here only to reproduce the experiments.

Each file in `dataset/` contains the following arrays.

| Array | Contents |
| --- | --- |
| `adj_data`, `adj_indices`, `adj_indptr`, `adj_shape` | Adjacency matrix in CSR format |
| `features` | Node attributes |
| `anomaly` | Labels, 1 for anomalies and 0 for normal nodes, read only by `evaluate` in `utils.py` |

The remaining arrays (`eval_mask`, `orig_index`, `anomaly_type`) are not used by the code.

Files in `partitions/` are named `{dataset}_metis_K{K}_seed0.npz` for K = 5, 10, 15, 20, and 25. The arrays `client_0` to `client_{K-1}` list the global node IDs of each client. METIS uses only the graph structure. All training seeds share the same partition, and edges between clients are dropped.

## Running the experiments

```sh
python run.py --dataset Cora --clients 10 --seed 0
```

The paper reports the mean and standard deviation over seeds 0, 1, and 2.

| Argument | Default | Description |
| --- | --- | --- |
| `--dataset` | required | `Amazon`, `Reddit`, `YelpChi`, `Cora`, `ACM`, or `BlogCatalog` |
| `--clients` | `10` | Number of clients: 5, 10, 15, 20, or 25 |
| `--seed` | `0` | Training seed |
| `--rounds` | `50` | Communication rounds |
| `--epochs` | `10` | Local epochs per round |
| `--lr-context` | `5e-5` | Learning rate of the Context-aware Encoder |
| `--lr-distribution` | `5e-4` | Learning rate of the Distribution-aware Autoencoder |
| `--prototypes` | `32` | Number of prototypes |
| `--proto-weight` | `0.5` | Weight of the Prototype-aware Regularization, 0 disables it |
| `--reading` | dataset default | Reading of the Local-Context Deviation View, see below |
| `--out` | `results/{dataset}_K{clients}_seed{seed}` | Output directory, overwritten if it exists |

Each run writes `scores.npz` (client IDs and anomaly scores, ordered by global node ID) and `metrics.json`. One run evaluates five scores.

| Name in the output | Score in the paper |
| --- | --- |
| `FedCDV` | FedCDV, which uses the Max-Z rule |
| `local_context_view` | Variant CAE-PAR (variant CAE with `--proto-weight 0`) |
| `distributional_view` | Variant DAE |
| `mean_z` | Mean-Z rule |
| `mean_rank` | Mean-Rank rule |

The experiments in the paper use the following settings. Arguments that are not listed keep their defaults.

| Experiment | Settings |
| --- | --- |
| Performance comparison, ablation study, scoring rules | `--clients` 5, 10, 15 |
| Variant CAE | `--clients` 5, 10, 15 with `--proto-weight 0` |
| Number of clients | `--clients` 5, 10, 15, 20, 25 |
| Communication rounds | `--clients 10` with `--rounds` 10, 20, ..., 100 |
| Regularization weight | `--clients 10` with `--proto-weight` 0, 0.1, 0.25, 0.5, 1 |
| Number of prototypes | `--clients 10` with `--prototypes` 8, 16, 32, 64 |

The paper's results were computed on an Intel i5-14600KF with three threads per run, which `run.py` sets unless `OMP_NUM_THREADS` and `MKL_NUM_THREADS` are already defined. Other hardware, library versions, or thread counts can change the results slightly.

## Implementation details

**Reading of the Local-Context Deviation View.** The view compares a node with its neighbors in one of two ways.

| `--reading` | Score | Default for |
| --- | --- | --- |
| `neighbors` | One minus the mean cosine similarity to the individual neighbors, as written in the paper | Amazon, Cora, ACM, BlogCatalog |
| `mean` | One minus the cosine similarity to the mean direction of the neighbors | Reddit, YelpChi |

The default was selected for each dataset by W-AUROC with K = 10 and seed 0, then fixed for all client counts and seeds. This selection uses labels and follows the same rule as the hyperparameter selection of the baselines. Training and scoring do not use labels.

**Preprocessing.** The Context-aware Encoder takes attributes divided by their sum over each node. The Distribution-aware Autoencoder takes attributes mapped to normal quantiles by their rank within the client and then centered. For Cora, ACM, and BlogCatalog the first layer uses an equivalent sparse form.

**Training.** Both models use AdamW with a weight decay of 1e-4 and full-batch updates. A new optimizer is created for each client in each round. The contrastive loss uses 32 negative samples per node and a temperature of 0.2.

**Scoring.**

- Nodes without neighbors in their client receive the median local-context score of the client's connected nodes.
- Latent dimensions with a standard deviation of at most 1e-12 within a client are set to zero.
- View scores are rounded to 10 decimals, so that scores differing only by floating-point error are equal.
- The robust z-score uses the median and 1.4826 times the median absolute deviation (MAD). If the MAD is zero, the standard deviation is used, and if that is also zero, the scale is 1.

**Evaluation.** AUROC and AP are computed within each client and averaged with the number of nodes as weights. Clients with a single class are skipped.

## Baselines

The code of the baselines is not included. DOMINANT, CoLA, and CONAD are trained separately on each client's subgraph. FedGAD, FedCLGN, and FedDCL follow their own federated protocols.

| Method | Implementation | Settings shared by all datasets |
| --- | --- | --- |
| DOMINANT | PyGOD 0.4.0 | 100 epochs, dropout 0.3, attribute weight 0.8 |
| CONAD | PyGOD 0.4.0 | 100 epochs, dropout 0 |
| CoLA | Official code, with the subgraph sampling ported to a current environment | Batch size 300, subgraph size 4, 256 test rounds |
| FedGAD | Reimplemented from the paper | 200 rounds, 1 local epoch, 20 scoring samples |
| FedCLGN | Official code, adapted to our data and partitions | 50 rounds, 15 test rounds |
| FedDCL | Official code, adapted to our data and partitions | 50 rounds for the encoder, 10 rounds for the diffusion model |

The remaining settings depend on the dataset.

| Method | Setting | Amazon | Reddit | YelpChi | Cora | ACM | BlogCatalog |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DOMINANT | Learning rate | 5e-3 | 5e-3 | 1e-3 | 1e-3 | 5e-3 | 1e-3 |
| | Row-normalized input | yes | no | no | no | no | no |
| CONAD | Learning rate | 4e-3 | 4e-3 | 1e-3 | 1e-3 | 4e-3 | 1e-3 |
| | Attribute weight | 0.7 | 0.5 | 0.7 | 0.7 | 0.7 | 0.7 |
| | Row-normalized input | yes | no | no | no | no | no |
| CoLA | Learning rate | 5e-4 | 3e-3 | 5e-4 | 1e-3 | 5e-4 | 3e-3 |
| | Epochs | 100 | 400 | 100 | 100 | 400 | 400 |
| FedGAD | Learning rate | 1e-3 | 1e-3 | 1e-3 | 1e-3 | 5e-3 | 5e-3 |
| | Weight of the two views (α) | 0.75 | 0.75 | 0.75 | 0.75 | 0.75 | 0.25 |
| FedCLGN | Learning rate | 1e-3 | 1e-3 | 1e-3 | 1e-3 | 1e-3 | 3e-3 |
| | Local epochs | 15 | 15 | 15 | 15 | 15 | 100 |
| | Batch size | 300 | 60 | 300 | 300 | 300 | 300 |
| | Weight decay | 1e-5 | 0 | 1e-5 | 1e-5 | 0 | 0 |
| FedDCL | Learning rate of the encoder | 1e-3 | 1e-2 | 1e-3 | 1e-2 | 1e-2 | 1e-3 |
| | Local epochs | 30 | 15 | 30 | 30 | 30 | 30 |

Learning rates, epochs, and batch sizes reported by the original papers or official code for a dataset are used directly (CoLA on Cora, ACM, and BlogCatalog, FedCLGN on Cora and BlogCatalog). The other settings were selected from a small grid by W-AUROC with K = 10 and seed 0, then fixed for all client counts and seeds.
