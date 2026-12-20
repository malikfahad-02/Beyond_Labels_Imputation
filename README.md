# Beyond Labels: Evaluating Semantic Context in Categorical Data Imputation

Experimental codebase for the study ***"Beyond Labels: Evaluating the Efficacy of Semantic Context in Mitigating Missingness in Categorical Attributes"*** (target venue: IEEE Access / Elsevier).

This repository implements the **Dual-Stream Semantic-Structural Imputation Framework** in [`Beyond_Labels.ipynb`](Beyond_Labels.ipynb) and benchmarks it against four classical and neural baselines plus three ablation variants across multiple missingness mechanisms, missingness rates, and random seeds.

> [!CAUTION]
> **Security note before pushing to GitHub:** Cell 2 of `Beyond_Labels.ipynb` currently contains a hardcoded `HF_TOKEN` fallback value (`os.environ["HF_TOKEN"] = "..."`). Remove that line and rotate the token in your Hugging Face settings before making the repository public. Load `HF_TOKEN` from your environment or a git-ignored `.env` file instead.

---

## Research Questions

- **RQ1:** Can LLM-based semantic embeddings improve imputation accuracy for high-cardinality categorical attributes where frequency-based methods fail?
- **RQ2:** Does incorporating graph-based structural information yield measurable gains over semantic-only imputation?

---

## Architecture Overview

The framework combines **Sentence-BERT semantic embeddings** (Stream A) with a **Bipartite Graph Attention Network (GAT)** (Stream B), fused through a learned per-instance gate and paired with a **Chained Random Forest** imputer during inference.

```mermaid
flowchart LR
    D["Input DataFrame<br/>(MCAR / MNAR Missingness)"] --> A["Stream A: Semantic Encoder<br/>all-MiniLM-L6-v2 (384-d)"]
    D --> C["Per-Target Feature Context<br/>(Leakage-Excluded Numeric + Cat)"]
    A --> P["Prototype Clustering<br/>MiniBatchKMeans (n_proto=40, min_cats=8)"]
    A --> G["Stream B: Bipartite Graph + GAT<br/>2-layer GATConv (hid=128, heads=2)"]
    P --> F["Learned Gated Fusion<br/>z = alpha * s + (1 - alpha) * g"]
    G --> F
    C --> RF["Chained Random Forest<br/>(Capped 10:1 sample weights)"]
    F --> MLP["Per-Column MLP Classifiers<br/>(Focal Loss, gamma=2.0)"]
    RF --> EV["Adaptive Blend Evaluator<br/>+ Deterministic Override"]
    MLP --> EV
    EV --> OUT["Imputed DataFrame & Metrics<br/>Accuracy | Macro-F1 | SCS | Downstream-F1"]
```

### Core Components

| Component | Class / Function | Role |
|---|---|---|
| **Stream A (Semantic)** | `SemanticEncoder`, `ACSSemanticEncoder` | Encodes unique categorical values into 384-d embeddings using `sentence-transformers` (`all-MiniLM-L6-v2`). Maps ICD-9 codes (`ICD9_TEXTS`) and ACS PUMS codes (`_OCCP_DESCRIPTIONS`, `_INDP_DESCRIPTIONS`) to human-readable text before encoding. |
| **Prototype Clustering** | `PrototypeClusterer` | Reduces pairwise cosine complexity for columns with `> 8` unique values using `MiniBatchKMeans` with `K = min(40, N // 2)`. |
| **Stream B (Structural)** | `BipartiteGraphBuilder`, `StructuralGATEncoder` | Builds a bipartite graph `G = (V_r, V_c, E)` linking row nodes to observed category nodes and propagates context through a 2-layer `GATConv` (`hid=128`, `heads=2`, `dropout=0.20`). |
| **Cross-Column Context** | `CrossColumnContextBuilder` | Computes mean SBERT embeddings over all *other* observed target columns per row. |
| **Gated Fusion** | `GatedFusion` | Learns per-instance gate `alpha in [0, 1]` via `Linear(768->64) -> ReLU -> Linear(64->1) -> Sigmoid` to balance `z = alpha * s + (1 - alpha) * g`. |
| **Training Objective** | `DualStreamTrainer`, `focal_loss` | Trains GAT, fusion gate, and per-column `ColumnClassifier` MLPs with focal loss (`gamma=2.0`), label smoothing (`0.05`), inverse-frequency class weights, cosine auxiliary loss (`cosine_w=0.15`), optional ICD chapter head (`chapter_w=0.25`), `Adam`, `CosineAnnealingLR`, and early stopping (`patience=15`). |
| **Chained RF Stream** | `ChainedRFImputer` | MICE-style chained `RandomForestClassifier` trained in a fixed `imputation_order` with capped 10:1 inverse-frequency sample weights to avoid minority-class collapse. |
| **Leakage Protection** | `PerTargetFeatureContextEncoder` | Drops deterministically linked features from RF training (e.g., excludes `education-num` when training the `education` classifier). |
| **Deterministic Override** | `DeterministicOverride` | Post-processing lookup applied at inference on Adult Census (`education-num -> education`, 16 exact mappings). |
| **Evaluation & Restoration** | `ImputationEvaluator`, `DatasetRestorerV11` | Adaptively blends RF and trained MLP probabilities based on cardinality, applies degenerate-RF neural rescue if needed, computes `Accuracy`, `Macro-F1`, `SCS`, and restores full CSVs. |
| **Downstream Utility** | `evaluate_downstream_utility` | Trains `GradientBoostingClassifier` (`n_estimators=100`, `max_depth=4`) with stratified CV on imputed vs. complete (oracle) data at 30% MCAR and reports `Downstream-F1`, `Oracle-F1`, and `Retention-Pct`. |
| **Statistics & Profiling** | `aggregate_results`, `significance_tests`, `timer_context` | Aggregates mean ± std across 5 seeds, runs paired *t*-tests (`scipy.stats.ttest_rel`) vs. MissForest, and records wall-clock time and peak RAM via `tracemalloc`. |

---

## Notebook Walkthrough (`Beyond_Labels.ipynb`)

The notebook contains **42 cells** (Python 3.13, PyTorch `2.10.0+cpu`, CPU execution in the saved run):

| Section | Description |
|---|---|
| **1. Imports** | Loads PyTorch, PyTorch Geometric, Sentence-Transformers, scikit-learn, SciPy, Matplotlib/Seaborn, and configures seeds and `HF_TOKEN`. |
| **2. Configuration** | Defines `DatasetConfig` (`ADULT_CFG`, `DIABETES_CFG`, `AMAZON_CFG`, `ACS_CFG`) and global `ExperimentConfig` (`EXP_CFG`). |
| **3. Data Loading & Missingness** | `DataPreparer` v6 with fail-fast timeouts (`15s`), local cache priority (`data_cache/`), and synthetic fallbacks. Includes `MissingnessSimulator` (`MCAR` and `MNAR`). |
| **4. Feature Context Encoder** | `FeatureContextEncoder` and `PerTargetFeatureContextEncoder` for non-target feature encoding with per-target `leakage_exclusions`. |
| **5. Chained RF Imputer** | `ChainedRFImputer` patched to accept per-target leakage-excluded feature matrices. |
| **5b. Baseline Imputers** | Implements `ModeImputer` (conditional Cramér's V / point-biserial mode), `MICEImputer`, `MissForestImputer`, and `SemanticNNImputer` (`k=5`), plus statistical and efficiency helpers. |
| **6. ICD / Prior / Cross-Column** | `ICDChapterMapper` (18 chapters), `FrequencyPrior`, and `CrossColumnContextBuilder`. |
| **7. Semantic Encoder (Stream A)** | `SemanticEncoder` (`all-MiniLM-L6-v2`, 384-d) and `ACSSemanticEncoder` for ACS PUMS code descriptions. |
| **7b. Prototype Clustering** | `PrototypeClusterer` (`MiniBatchKMeans`, `n_proto=40`, `min_cats=8`). |
| **8. Structural Encoder (Stream B)** | `BipartiteGraphBuilder` and 2-layer `StructuralGATEncoder`. |
| **9. Gated Fusion & Classifiers** | `GatedFusion`, `ColumnClassifier`, and `build_classifiers`. |
| **10. Dual-Stream Trainer** | `focal_loss`, `_class_weights`, and `DualStreamTrainer`. |
| **11. Imputation Evaluator** | `ImputationEvaluator` with MLP-based inference (fixing train/eval mismatch), adaptive RF/MLP blending, and hierarchical ICD decoding. |
| **12. Restorer & Visualiser** | `DeterministicOverride`, `DatasetRestorerV11`, and `ResultsVisualizer`. |
| **12b. RQ2 Ablation & Downstream** | Legacy `run_condition_semantic_only`, `evaluate_downstream_utility`, and `run_all_baselines`. |
| **13. Experiment Pipeline** | Defines clean v2 ablations (`run_ablation_semantic_only`, `run_ablation_structural_only`, `run_ablation_no_focal`), `run_condition_v2`, `run_master_pipeline_v2`, and executes the 5-seed publication run. |

---

## Datasets & Missingness Simulation

Missingness is injected on target columns at **10%**, **30%**, and **50%** under two mechanisms:
- **MCAR (Missing Completely At Random):** values masked uniformly at random.
- **MNAR (Missing Not At Random):** rows where `condition_col` exceeds its median (or equals its mode for categoricals) are masked at `min(1.5 * rate, 1.0)`, while the remaining rows are masked at `0.5 * rate`.

| Dataset | Loaded Rows (Run) | Target Columns (`imputation_order`) | Conditioning Column | Source Used in Saved Run | Downstream Target |
|---|---|---|---|---|---|
| **Adult Census** | `5,000` (sampled from `46,033`) | `education` (16 cls), `workclass` (7 cls), `occupation` (14 cls) | `age` | `data_cache/adult.parquet` | `income` |
| **Early Stage Diabetes Risk** (UCI 529) | `520` | `sudden_weight_loss`, `Polydipsia`, `Polyuria` (2 cls each) | `Age` | `data_cache/diabetes.csv` | `class` |
| **Amazon Reviews** (`All_Beauty`) | `2,000` | `rating_bin` (`Low`, `Medium`, `High` from `average_rating` quantiles) | `rating_number` | Synthetic fallback *(HF download timed out)* | `rating_number` |
| **ACS PUMS** *(optional, not run)* | `15,000` default | `OCCP`, `INDP` (500+ codes each) | `AGEP` | `folktables` CA 2019 (or synthetic fallback) | — |

> [!NOTE]
> `data_cache/` also includes `amazon_Electronics.parquet`, `amazon_Gift_Cards.parquet`, and `amazon_Handmade_Products.parquet` (200 rows each) from an earlier multi-category setup, plus `diabetes_full.csv` (identical row count to `diabetes.csv`). The active `_load_amazon_v2` loader looks for `amazon_All_Beauty.parquet` and falls back to synthetic data when offline.

### Prototype Clustering Summary (Adult Census)

Only columns with `> 8` unique values are clustered (`min_cats=8`):
- `occupation`: 14 categories → 7 target clusters (`6` non-empty, avg `2.3` cats/cluster, max `6`) — **2.0x** reduction
- `education`: 16 categories → 8 clusters (avg `2.0` cats/cluster, max `5`) — **2.0x** reduction

---

## Experimental Setup & Hyperparameters

Global settings (`EXP_CFG`):
- **Seeds:** `[42, 101, 202, 303, 404]` (5 seeds for publication run)
- **Missing rates:** `[0.10, 0.30, 0.50]`
- **Mechanisms:** `['MCAR', 'MNAR']`
- **Embedding / GAT:** `embed_dim=384`, `gat_hidden=128`, `gat_heads=2`, `dropout=0.20`
- **Loss & optimization:** `focal_gamma=2.0`, `label_smoothing=0.05`, `cosine_weight=0.15`, `chapter_weight=0.25`, `weight_decay=1e-4`, `early_stop_patience=15`
- **Default blend weights:** `rf_w=0.85`, `cos_w=0.15`, `infer_temp=1.5` (automatically adjusted to `0.95 / 0.05` when `n_cats > 8`)

Per-dataset settings:

| Config | `sample_size` | `epochs` | `temperature` | `lr` | `rf_trees` | `rf_max_depth` | `use_balanced_rf` | `leakage_exclusions` |
|---|---|---|---|---|---|---|---|---|
| `ADULT_CFG` | `5,000` | `120` | `6.0` | `5e-4` | `600` | `20` | `True` | `{'education': ['education-num']}` |
| `DIABETES_CFG` | `520` | `100` | `4.0` | `6e-4` | `500` | `None` | `True` | `{}` |
| `AMAZON_CFG` | `2,000` | `100` | `4.0` | `5e-4` | `300` | `20` | `True` | `{}` |
| `ACS_CFG` *(optional)* | `15,000` | `60` | `6.0` | `5e-4` | `200` | `20` | `True` | `{}` |

### Baselines & Ablations

| Model | Description |
|---|---|
| `Mode` | Conditional group-based mode using top-5 correlated context columns (Cramér's V / point-biserial) |
| `MICE` | Chained imputation (`max_iter=30`, `n_estimators=300`, ExtraTrees for `occupation`, capped sample weights, top-30 feature selection) |
| `MissForest` | Iterative RF imputation (`max_iter=15`, `n_estimators=350`, capped sample weights, top-30 feature selection) |
| `SemNN` | SBERT `k=5` nearest-neighbour majority vote over observed row context embeddings |
| `AblSemanticOnly` | Pure Stream A: mean SBERT row embeddings + raw cosine similarity (no RF, no GAT, no trained MLP) |
| `AblStructuralOnly` | Pure Stream B: GAT + RF with fusion gate locked to `alpha = 0` |
| `AblNoFocal` | Full Dual-Stream with standard weighted cross-entropy (`focal_gamma = 0.0`) |
| `DualStream` | Full proposed framework (SBERT + GAT + Gated Fusion + Focal Loss + Chained RF) |

---

## Results (5-Seed Publication Run)

> All tables below reflect the **v2 5-seed run** (`seeds=[42, 101, 202, 303, 404]`) saved in [`Beyond_Labels_Output/comparison_table_agg.csv`](Beyond_Labels_Output/comparison_table_agg.csv), [`significance_tests.csv`](Beyond_Labels_Output/significance_tests.csv), [`efficiency_table.csv`](Beyond_Labels_Output/efficiency_table.csv), and notebook Cell 41 output.
> Note: [`Beyond_Labels_Output/comparison_table.csv`](Beyond_Labels_Output/comparison_table.csv) is a leftover artifact from an earlier single-seed v1 run (Adult Census & Diabetes only).

### Overall Model Comparison (Mean Across All 6 Conditions)

| Dataset | Model | Accuracy | Macro-F1 | SCS |
|---|---|---:|---:|---:|
| **Adult Census** | Mode | 0.5743 | 0.2248 | 0.6748 |
| **Adult Census** | MICE | 0.6268 | 0.4587 | 0.7126 |
| **Adult Census** | MissForest | 0.6273 | 0.4618 | 0.7134 |
| **Adult Census** | SemNN | 0.3894 | 0.1111 | 0.5665 |
| **Adult Census** | AblSemanticOnly | 0.4672 | 0.4695 | 0.6003 |
| **Adult Census** | AblStructuralOnly | **0.6518** | **0.5138** | **0.7284** |
| **Adult Census** | AblNoFocal | 0.6514 | 0.5133 | 0.7282 |
| **Adult Census** | **DualStream** | **0.6517** | **0.5137** | **0.7284** |
| **Early Stage Diabetes Risk** | Mode | **0.8256** | **0.8251** | **0.9535** |
| **Early Stage Diabetes Risk** | MICE | 0.7634 | 0.7625 | 0.9369 |
| **Early Stage Diabetes Risk** | MissForest | 0.7680 | 0.7672 | 0.9382 |
| **Early Stage Diabetes Risk** | SemNN | 0.6802 | 0.6686 | 0.9148 |
| **Early Stage Diabetes Risk** | AblSemanticOnly | 0.6871 | 0.6840 | 0.9166 |
| **Early Stage Diabetes Risk** | AblStructuralOnly | 0.6633 | 0.6575 | 0.9103 |
| **Early Stage Diabetes Risk** | AblNoFocal | 0.6648 | 0.6591 | 0.9107 |
| **Early Stage Diabetes Risk** | **DualStream** | 0.6643 | 0.6583 | 0.9106 |
| **Amazon Reviews** *(synthetic)* | Mode | 0.8601 | 0.8614 | 0.9195 |
| **Amazon Reviews** *(synthetic)* | MICE | 1.0000 | 1.0000 | 1.0000 |
| **Amazon Reviews** *(synthetic)* | MissForest | 1.0000 | 1.0000 | 1.0000 |
| **Amazon Reviews** *(synthetic)* | SemNN | 0.3088 | 0.1570 | 0.6215 |
| **Amazon Reviews** *(synthetic)* | AblSemanticOnly | 0.3279 | 0.1644 | 0.6171 |
| **Amazon Reviews** *(synthetic)* | AblStructuralOnly | 1.0000 | 1.0000 | 1.0000 |
| **Amazon Reviews** *(synthetic)* | AblNoFocal | 1.0000 | 1.0000 | 1.0000 |
| **Amazon Reviews** *(synthetic)* | **DualStream** | 1.0000 | 1.0000 | 1.0000 |

![Model Comparison](Beyond_Labels_Output/model_comparison.png)

### DualStream Detailed Results & Statistical Significance vs. MissForest

Paired *t*-tests (`ttest_rel`, 5 seeds, `alpha = 0.05`) from [`significance_tests.csv`](Beyond_Labels_Output/significance_tests.csv):

| Dataset | Mechanism | Rate | DualStream Acc | DualStream F1 | DualStream SCS | MissForest F1 | *t*-stat | *p*-value | Sig. (p < 0.05) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Adult Census | MCAR | 10% | 0.6456 ± 0.0005 | 0.5308 ± 0.0004 | 0.7255 ± 0.0004 | 0.4791 | +264.44 | 0.0000 | Yes (DualStream) |
| Adult Census | MCAR | 30% | 0.6496 ± 0.0002 | 0.5034 ± 0.0001 | 0.7259 ± 0.0002 | 0.4673 | +655.72 | 0.0000 | Yes (DualStream) |
| Adult Census | MCAR | 50% | 0.6699 ± 0.0003 | 0.5258 ± 0.0002 | 0.7434 ± 0.0002 | 0.4686 | +803.04 | 0.0000 | Yes (DualStream) |
| Adult Census | MNAR | 10% | 0.6419 ± 0.0005 | 0.5116 ± 0.0004 | 0.7206 ± 0.0003 | 0.4840 | +168.61 | 0.0000 | Yes (DualStream) |
| Adult Census | MNAR | 30% | 0.6529 ± 0.0003 | 0.5061 ± 0.0005 | 0.7279 ± 0.0002 | 0.4526 | +255.75 | 0.0000 | Yes (DualStream) |
| Adult Census | MNAR | 50% | 0.6503 ± 0.0004 | 0.5047 ± 0.0001 | 0.7270 ± 0.0003 | 0.4192 | +1670.60 | 0.0000 | Yes (DualStream) |
| Diabetes | MCAR | 10% | 0.7014 ± 0.0057 | 0.6923 ± 0.0062 | 0.9204 ± 0.0015 | 0.7832 | -32.61 | 0.0000 | Yes (MissForest) |
| Diabetes | MCAR | 30% | 0.6954 ± 0.0022 | 0.6877 ± 0.0029 | 0.9188 ± 0.0006 | 0.7621 | -58.06 | 0.0000 | Yes (MissForest) |
| Diabetes | MCAR | 50% | 0.6472 ± 0.0019 | 0.6351 ± 0.0016 | 0.9060 ± 0.0005 | 0.7750 | -193.32 | 0.0000 | Yes (MissForest) |
| Diabetes | MNAR | 10% | 0.7000 ± 0.0117 | 0.6992 ± 0.0114 | 0.9201 ± 0.0031 | 0.7187 | -3.82 | 0.0187 | Yes (MissForest) |
| Diabetes | MNAR | 30% | 0.6328 ± 0.0012 | 0.6301 ± 0.0013 | 0.9022 ± 0.0003 | 0.7949 | -284.12 | 0.0000 | Yes (MissForest) |
| Diabetes | MNAR | 50% | 0.6088 ± 0.0033 | 0.6055 ± 0.0025 | 0.8958 ± 0.0009 | 0.7694 | -143.83 | 0.0000 | Yes (MissForest) |
| Amazon *(syn.)* | MCAR/MNAR | 10/30/50% | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 | — | — | No (tied at 1.0) |

### Downstream Utility (30% MCAR, Seed 42 Log)

| Dataset | Downstream Target | Downstream-F1 | Oracle-F1 | Retention (%) | Imputed CSV |
|---|---|---:|---:|---:|---|
| Adult Census | `income` | 0.7832 | 0.7863 | **99.6%** | `Adult_Census_Imputed_30MCAR.csv` *(74 residual nulls in non-target `native-country`)* |
| Early Stage Diabetes Risk | `class` | 0.9451 | 0.9757 | **96.9%** | `Early_Stage_Diabetes_Risk_Imputed_30MCAR.csv` *(0 nulls)* |
| Amazon Reviews *(synthetic)* | `rating_number` | 0.0490 | 0.0490 | **100.0%** | `Amazon_Reviews_Imputed_30MCAR.csv` *(0 nulls)* |

### Per-Dataset Figures (Accuracy, Macro-F1 & Learned Gate Alpha)

**Adult Census**

![Adult Census Results](Beyond_Labels_Output/Adult_Census.png)

**Early Stage Diabetes Risk**

![Early Stage Diabetes Risk Results](Beyond_Labels_Output/Early_Stage_Diabetes_Risk.png)

**Amazon Reviews** *(synthetic fallback)*

![Amazon Reviews Results](Beyond_Labels_Output/Amazon_Reviews.png)

### Computational Efficiency (`efficiency_table.csv`, `n_runs = 90` each)

| Stage / Model | Mean Time (s) | Std (s) | Peak RAM Mean (MB) | Peak RAM Std (MB) |
|---|---:|---:|---:|---:|
| `AblSemanticOnly_sec` | 0.2918 | 0.3251 | 8.6004 | 6.6442 |
| `Inference_sec` (DualStream) | 0.7425 | 0.8392 | 1.0131 | 1.1160 |
| `SemNN_Inference_sec` | 1.2308 | 1.8895 | 31.0856 | 27.4218 |
| `Mode_Inference_sec` | 4.3843 | 4.1726 | 1.7371 | 1.2270 |
| `RF_Training_sec` | 11.0922 | 7.2302 | 2.4012 | 1.3471 |
| `GAT_Training_sec` | 36.6402 | 38.3406 | 0.2441 | 0.0243 |
| `AblStructuralOnly_sec` | 47.0626 | 44.7528 | 33.8837 | 31.7248 |
| `AblNoFocal_sec` | 49.4790 | 48.0188 | 33.8833 | 31.7257 |
| `MissForest_Inference_sec` | 87.7021 | 68.5806 | 3.7736 | 2.6629 |
| `MICE_Inference_sec` | 102.6994 | 129.7841 | 3.4426 | 2.2647 |

Combined `DualStream` time (`RF_Training` + `GAT_Training` + `Inference`) averages **~48.5 s** per condition—faster than both `MissForest` (**87.7 s**) and `MICE` (**102.7 s**).

### Key Takeaways & Honest Caveats

1. **Adult Census (mixed tabular, higher cardinality):** `DualStream` consistently outperforms `Mode`, `MICE`, `MissForest`, and `SemNN` on Accuracy, Macro-F1, and SCS across all 6 conditions (`p < 0.0001`). Note that `DeterministicOverride` (`education-num -> education`) gives `100.0%` accuracy on `education` for `DualStream` and ablations at inference time, while `MICE`/`MissForest` use `education-num` as a regular input feature. Even so, `AblStructuralOnly` closely matches `DualStream` (`0.5138` vs `0.5137` Macro-F1), suggesting the RF + structural stream dominates over the semantic stream at inference for this dataset.
2. **Early Stage Diabetes Risk (small, binary all-categorical):** Classical baselines (`Mode`: 0.8251, `MissForest`: 0.7672, `MICE`: 0.7625) outperform `DualStream` (`0.6583` Macro-F1) because simple binary `Yes`/`No` labels carry minimal semantic distinction while `N=520` limits GAT generalization.
3. **Amazon Reviews (`rating_bin` ceiling effect):** In the saved run, Hugging Face timed out and triggered the synthetic fallback. Because `rating_bin` is derived from `average_rating` quantiles and `average_rating` remains observed, all tree-based models achieve `1.0000`. Real `All_Beauty` (or multi-category text) data without target leakage is recommended for a non-trivial e-commerce benchmark.
4. **High-cardinality next step:** `ACS_CFG` (`OCCP`/`INDP`, 500+ codes via `folktables`) is already implemented in the notebook to test RQ1/RQ2 in a true high-cardinality regime.

---

## Project Structure

```text
Beyond_Labels_Imputation/
├── Beyond_Labels.ipynb                          # Main notebook (pipeline, baselines, ablations, plots)
├── README.md                                    # Project documentation
├── data_cache/
│   ├── adult.parquet                            # Adult Census (46,033 x 15)
│   ├── diabetes.csv                             # Early Stage Diabetes Risk (520 x 17)
│   ├── diabetes_full.csv                        # Full copy of Diabetes CSV (520 x 17)
│   ├── amazon_Electronics.parquet               # Legacy cached subset (200 x 4)
│   ├── amazon_Gift_Cards.parquet                # Legacy cached subset (200 x 4)
│   └── amazon_Handmade_Products.parquet         # Legacy cached subset (200 x 4)
└── Beyond_Labels_Output/
    ├── Adult_Census.png                         # Per-condition Accuracy, Macro-F1, Gate alpha
    ├── Early_Stage_Diabetes_Risk.png            # Per-condition Accuracy, Macro-F1, Gate alpha
    ├── Amazon_Reviews.png                       # Per-condition Accuracy, Macro-F1, Gate alpha
    ├── model_comparison.png                     # 3x3 cross-model comparison grid
    ├── comparison_table_agg.csv                 # 5-seed aggregated baseline + ablation metrics (126 rows)
    ├── significance_tests.csv                   # Paired t-tests: DualStream vs MissForest (18 conditions)
    ├── efficiency_table.csv                     # Wall-clock timing & peak RAM (90 runs/label)
    ├── comparison_table.csv                     # Legacy v1 single-seed summary (Adult & Diabetes)
    ├── Adult_Census_Imputed_30MCAR.csv          # Restored 30% MCAR Adult dataset (5,000 x 15)
    ├── Early_Stage_Diabetes_Risk_Imputed_30MCAR.csv  # Restored 30% MCAR Diabetes dataset (520 x 17)
    └── Amazon_Reviews_Imputed_30MCAR.csv        # Restored 30% MCAR Amazon dataset (2,000 x 6)
```

---

## Setup & Usage

### Requirements

Python 3.10+ (saved run executed on **Python 3.13.9**, **PyTorch 2.10.0+cpu**).

```bash
pip install pandas numpy ucimlrepo sentence-transformers scikit-learn torch torch-geometric matplotlib seaborn requests folktables scipy
```

### Environment Variables

If downloading gated or rate-limited datasets from Hugging Face (e.g., `McAuley-Lab/Amazon-Reviews-2023`), export your token instead of hardcoding it in the notebook:

```bash
# Linux / macOS
export HF_TOKEN="your_huggingface_token"

# Windows PowerShell
$env:HF_TOKEN="your_huggingface_token"
```

### Running the Notebook

1. Open `Beyond_Labels.ipynb` in Jupyter or VS Code.
2. Run all cells sequentially. Cell 41 runs the full 5-seed experiment:
   ```python
   results_dual, results_base = run_master_pipeline_v2(
       dataset_configs=[ADULT_CFG, DIABETES_CFG, AMAZON_CFG]
   )
   ```
3. To run the optional high-cardinality **ACS PUMS** benchmark (requires `folktables` or falls back to synthetic codes):
   ```python
   results_acs, base_acs = run_master_pipeline_v2([ACS_CFG])
   ```
4. For faster development runs, set `seeds=[42]` in `ExperimentConfig` or pass `use_seeds=False` to `run_master_pipeline_v2`.

All generated figures, CSV summaries, and 30% MCAR imputed datasets are written automatically to `Beyond_Labels_Output/`.
