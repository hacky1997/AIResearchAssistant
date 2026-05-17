"""
module6/cells.py

All notebook cell content as parameterised Python strings.

Design rules:
  - Every cell is a function returning a string — no f-string sprawl in agent.py
  - Cells are self-contained — each can run independently (no hidden state)
  - Section 0 (setup) always runs first and sets all globals
  - The config dict is defined once in Section 1 and referenced everywhere
  - Comments explain WHY, not what — the code explains what

Cell ordering enforced by agent.py:
  0. Environment setup    (imports, seeds, GPU check)
  1. Config block         (all hyperparameters as single dict)
  2. Data loading         (from HF Hub or Drive via MCP)
  3. Exploratory analysis (shape, class distribution, sample rows)
  4. Baseline experiment  (simplest sensible baseline)
  5. Proposed method      (method from gap analysis)
  6. Evaluation           (standard metrics for the domain)
  7. Results table        (Pandas DataFrame + LaTeX export)
  8. Figures              (Matplotlib, saved to ./figures/)
"""

from __future__ import annotations

from module4.dataset_agent import Dataset
from module3.agent import Gap


# ---------------------------------------------------------------------------
# Section 0 — Environment setup
# ---------------------------------------------------------------------------

def cell_environment_setup(domain: str) -> str:
    """
    Reproducibility seeds, GPU check, common imports.
    Domain-aware: NLP imports differ from CV imports.
    """
    domain_lower = domain.lower()

    nlp_imports = ""
    cv_imports  = ""
    ml_imports  = ""

    if any(k in domain_lower for k in ["nlp", "language", "text", "clinical"]):
        nlp_imports = """
# NLP-specific imports
try:
    from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
    from transformers import TrainingArguments, Trainer
    import datasets as hf_datasets
    print("✓ HuggingFace transformers loaded")
except ImportError:
    print("⚠ transformers not installed: pip install transformers datasets")
"""
    elif any(k in domain_lower for k in ["vision", "image", "cv"]):
        cv_imports = """
# Computer vision imports
try:
    import torchvision
    from torchvision import transforms, models
    print("✓ torchvision loaded")
except ImportError:
    print("⚠ torchvision not installed: pip install torchvision")
"""
    else:
        ml_imports = """
# General ML imports
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
"""

    return f'''# ============================================================
# Section 0: Environment Setup
# Run this cell first. Sets reproducibility seeds and checks GPU.
# ============================================================

import os
import sys
import json
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for Colab/Kaggle
import seaborn as sns
warnings.filterwarnings("ignore")

# Reproducibility — MUST be set before any model initialisation
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

try:
    import torch
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"✓ PyTorch {{torch.__version__}} | Device: {{DEVICE}}")
except ImportError:
    DEVICE = "cpu"
    print("⚠ PyTorch not available — CPU only")
{nlp_imports}{cv_imports}{ml_imports}
# Output directory for figures
os.makedirs("./figures", exist_ok=True)
os.makedirs("./results", exist_ok=True)

print(f"✓ Environment ready | Python {{sys.version.split()[0]}} | Seed: {{SEED}}")'''


# ---------------------------------------------------------------------------
# Section 1 — Config block
# ---------------------------------------------------------------------------

def cell_config(
    topic: str,
    dataset_name: str,
    method_name: str,
    domain: str,
) -> str:
    """
    Single source of truth for all hyperparameters.
    All other cells reference CONFIG — never hardcode values elsewhere.
    """
    # Domain-aware default hyperparameters
    domain_lower = domain.lower()
    if any(k in domain_lower for k in ["nlp", "language", "text"]):
        batch_size  = 16
        max_len     = 512
        lr          = 2e-5
        epochs      = 5
        model_name  = "\"bert-base-uncased\""
    else:
        batch_size  = 32
        max_len     = 224
        lr          = 1e-4
        epochs      = 20
        model_name  = "\"resnet50\""

    return f'''# ============================================================
# Section 1: Configuration
# All hyperparameters live here. Edit this cell only.
# All other cells read from CONFIG — never hardcode values.
# ============================================================

CONFIG = {{
    # Experiment identity
    "topic":        "{topic}",
    "method_name":  "{method_name}",
    "dataset":      "{dataset_name}",

    # Training
    "seed":         SEED,
    "batch_size":   {batch_size},
    "max_length":   {max_len},
    "learning_rate": {lr},
    "epochs":       {epochs},
    "model_name":   {model_name},

    # Paths
    "output_dir":   "./results",
    "figures_dir":  "./figures",

    # Experiment flags
    "run_baseline":    True,
    "run_proposed":    True,
    "save_predictions": True,
}}

print("CONFIG loaded:")
for k, v in CONFIG.items():
    print(f"  {{k}}: {{v}}")'''


# ---------------------------------------------------------------------------
# Section 2 — Data loading
# ---------------------------------------------------------------------------

def cell_data_loading(
    dataset: Dataset,
    domain: str,
) -> str:
    """
    Loads dataset from HuggingFace Hub or local path.
    Validates shape and required columns before proceeding.
    """
    domain_lower = domain.lower()
    is_nlp = any(k in domain_lower for k in ["nlp", "language", "text", "clinical"])

    if is_nlp:
        extra_validation = """
    # Validate expected columns exist
    required_cols = ["text", "label"]
    for col in required_cols:
        if col not in df_train.columns:
            print(f"⚠ Missing column '{col}' — rename your columns to match CONFIG")
    """
        extra_preview = """
# Preview text samples
print("\\nSample texts:")
for i in range(min(3, len(df_train))):
    print(f"  [{df_train['label'].iloc[i]}] {df_train['text'].iloc[i][:80]}...")"""
    else:
        extra_validation = ""
        extra_preview = ""

    return f'''# ============================================================
# Section 2: Data Loading
# Loads from HuggingFace Hub. Replace with local path if needed.
# ============================================================

DATASET_NAME = CONFIG["dataset"]   # e.g. "{dataset.name}"

try:
    import datasets as hf_datasets

    # Load from HuggingFace Hub
    raw = hf_datasets.load_dataset(DATASET_NAME)
    print(f"✓ Loaded {{DATASET_NAME}} from HuggingFace Hub")
    print(f"  Splits: {{list(raw.keys())}}")

    # Convert to pandas for EDA
    df_train = raw["train"].to_pandas()
    df_val   = raw.get("validation", raw.get("val", raw["train"])).to_pandas()
    df_test  = raw.get("test", raw["train"]).to_pandas()

except Exception as e:
    print(f"⚠ HF load failed ({{e}}) — attempting local CSV fallback")
    # Fallback: load from CSV (place your files in ./data/)
    df_train = pd.read_csv("./data/train.csv")
    df_val   = pd.read_csv("./data/val.csv")
    df_test  = pd.read_csv("./data/test.csv")
{extra_validation}
# Validate data loaded correctly
assert len(df_train) > 0, "Training set is empty!"
assert len(df_test)  > 0, "Test set is empty!"

print(f"\\nDataset shape:")
print(f"  Train: {{df_train.shape}}")
print(f"  Val:   {{df_val.shape}}")
print(f"  Test:  {{df_test.shape}}")
{extra_preview}'''


# ---------------------------------------------------------------------------
# Section 3 — Exploratory Data Analysis
# ---------------------------------------------------------------------------

def cell_eda(domain: str) -> str:
    return '''# ============================================================
# Section 3: Exploratory Data Analysis
# Understand class distribution, missing values, data quality.
# ============================================================

print("=== Data Quality Check ===")
print(f"Missing values (train):")
print(df_train.isnull().sum())

# Class distribution
if "label" in df_train.columns:
    print("\\n=== Class Distribution (train) ===")
    dist = df_train["label"].value_counts()
    print(dist)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    dist.plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
    ax.set_title("Class Distribution — Training Set")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{CONFIG[\'figures_dir\']}/class_distribution.png", dpi=150)
    plt.show()
    print(f"✓ Figure saved: {CONFIG[\'figures_dir\']}/class_distribution.png")

print("\\n=== Summary Statistics ===")
print(df_train.describe(include="all").T.head(10))'''


# ---------------------------------------------------------------------------
# Section 4 — Baseline experiment
# ---------------------------------------------------------------------------

def cell_baseline(domain: str, metric: str = "accuracy") -> str:
    """
    Simplest sensible baseline for the domain.
    NLP: TF-IDF + LogisticRegression
    Other: majority class + simple features
    """
    domain_lower = domain.lower()
    is_nlp = any(k in domain_lower for k in ["nlp", "language", "text", "clinical"])

    if is_nlp:
        baseline_code = """
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score

print("Training TF-IDF + Logistic Regression baseline...")

# Fit TF-IDF
tfidf = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2))
X_train = tfidf.fit_transform(df_train["text"].fillna("").astype(str))
X_test  = tfidf.transform(df_test["text"].fillna("").astype(str))
y_train = df_train["label"].values
y_test  = df_test["label"].values

# Fit classifier
baseline_model = LogisticRegression(max_iter=1000, random_state=SEED)
baseline_model.fit(X_train, y_train)
baseline_preds = baseline_model.predict(X_test)

# Metrics
baseline_acc = accuracy_score(y_test, baseline_preds)
baseline_f1  = f1_score(y_test, baseline_preds, average="weighted")

print(f"\\nBaseline results:")
print(f"  Accuracy: {baseline_acc:.4f}")
print(f"  F1 (weighted): {baseline_f1:.4f}")
print("\\nClassification report:")
print(classification_report(y_test, baseline_preds))
"""
    else:
        baseline_code = """
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

# Majority class baseline
baseline_model = DummyClassifier(strategy="most_frequent", random_state=SEED)
X_train = df_train.drop(columns=["label"], errors="ignore").select_dtypes(include="number")
y_train = df_train["label"].values
X_test  = df_test.drop(columns=["label"], errors="ignore").select_dtypes(include="number")
y_test  = df_test["label"].values

baseline_model.fit(X_train, y_train)
baseline_preds = baseline_model.predict(X_test)

baseline_acc = accuracy_score(y_test, baseline_preds)
baseline_f1  = f1_score(y_test, baseline_preds, average="weighted")

print(f"Majority class baseline — Accuracy: {baseline_acc:.4f} | F1: {baseline_f1:.4f}")
"""

    return f'''# ============================================================
# Section 4: Baseline Experiment
# Simplest reasonable baseline — sets the performance floor.
# The proposed method must beat this to be worth publishing.
# ============================================================
{baseline_code}
# Store for results table
baseline_results = {{
    "model":    "Baseline (TF-IDF + LR)" if True else "Majority Class",
    "accuracy": round(baseline_acc, 4),
    "f1":       round(baseline_f1, 4),
}}
print(f"✓ Baseline stored: {{baseline_results}}")'''


# ---------------------------------------------------------------------------
# Section 5 — Proposed method
# ---------------------------------------------------------------------------

def cell_proposed_method(
    method_name: str,
    domain: str,
    top_gaps: list[Gap],
) -> str:
    """
    Skeleton for the proposed method experiment.
    Addresses the top gap's suggested experiment directly.
    """
    gap_comment = ""
    if top_gaps:
        gap_comment = f"# Addressing gap: {top_gaps[0].title}\n# {top_gaps[0].suggested_experiment}\n"

    domain_lower = domain.lower()
    is_nlp = any(k in domain_lower for k in ["nlp", "language", "text", "clinical"])

    if is_nlp:
        method_skeleton = f"""
# ── Fine-tune pretrained model ────────────────────────────────────────────
# Replace this section with your actual proposed method implementation.
# The structure below follows standard HuggingFace Trainer pattern.

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, f1_score

MODEL_NAME = CONFIG["model_name"]
tokenizer  = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=CONFIG["max_length"],
    )

# TODO: implement {method_name} architecture modifications here
# This is where your novel contribution goes (e.g. sparse attention layer,
# domain adapter, modified loss function, etc.)

# Placeholder metrics — replace with actual training loop
proposed_acc = 0.0   # TODO: fill after training
proposed_f1  = 0.0   # TODO: fill after training
print(f"TODO: Train {{MODEL_NAME}} with {{method_name}} modifications and record metrics.")
"""
    else:
        method_skeleton = f"""
# TODO: Implement {method_name} here.
# Replace this with your actual proposed method.

proposed_acc = 0.0   # TODO
proposed_f1  = 0.0   # TODO
print("TODO: Implement proposed method and record metrics.")
"""

    return f'''# ============================================================
# Section 5: Proposed Method — {method_name}
# {gap_comment}# TODO: Replace skeleton with actual implementation.
# Expected output: proposed_acc, proposed_f1 (and any other metrics)
# ============================================================
{method_skeleton}
# Store for results table
proposed_results = {{
    "model":    "{method_name}",
    "accuracy": round(proposed_acc, 4),
    "f1":       round(proposed_f1, 4),
}}
print(f"✓ Proposed results stored: {{proposed_results}}")'''


# ---------------------------------------------------------------------------
# Section 6 — Evaluation
# ---------------------------------------------------------------------------

def cell_evaluation(domain: str) -> str:
    return '''# ============================================================
# Section 6: Evaluation
# Compute all metrics. Save predictions for error analysis.
# ============================================================

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix, classification_report
)

def evaluate(y_true, y_pred, label: str) -> dict:
    """Compute standard classification metrics."""
    return {
        "model":     label,
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "f1":        round(f1_score(y_true, y_pred, average="weighted"), 4),
        "precision": round(precision_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, average="weighted", zero_division=0), 4),
    }

# Confusion matrix (if predictions are available)
if "baseline_preds" in dir() and "y_test" in dir():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, preds, title in [
        (axes[0], baseline_preds, "Baseline"),
        (axes[1], baseline_preds, "Proposed (placeholder)"),   # replace with proposed_preds
    ]:
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="Blues")
        ax.set_title(f"Confusion Matrix — {title}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(f"{CONFIG[\'figures_dir\']}/confusion_matrices.png", dpi=150)
    plt.show()
    print(f"✓ Confusion matrices saved")

print("✓ Evaluation complete")'''


# ---------------------------------------------------------------------------
# Section 7 — Results table
# ---------------------------------------------------------------------------

def cell_results_table() -> str:
    return '''# ============================================================
# Section 7: Results Table
# Aggregates all experiment results. Exports to JSON + LaTeX.
# ============================================================

# Aggregate results
all_results = []
if "baseline_results" in dir():
    all_results.append(baseline_results)
if "proposed_results" in dir():
    all_results.append(proposed_results)

if not all_results:
    print("⚠ No results collected yet — run Sections 4 and 5 first.")
else:
    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values("f1", ascending=False).reset_index(drop=True)
    results_df.index += 1   # 1-indexed rank

    print("=== Results Summary ===")
    print(results_df.to_string())

    # Save as JSON (for results parser in Module 7)
    results_json_path = f"{CONFIG[\'output_dir\']}/results.json"
    results_df.to_json(results_json_path, orient="records", indent=2)
    print(f"\\n✓ JSON saved: {results_json_path}")

    # Export LaTeX table
    latex_table = results_df.to_latex(
        index=True,
        float_format="{:.4f}".format,
        caption=f"Experimental results on {CONFIG[\'dataset\']}.",
        label="tab:results",
        column_format="lcccc",
    )
    latex_path = f"{CONFIG[\'output_dir\']}/results_table.tex"
    with open(latex_path, "w") as f:
        f.write(latex_table)
    print(f"✓ LaTeX table saved: {latex_path}")
    print("\\nLaTeX table:")
    print(latex_table)'''


# ---------------------------------------------------------------------------
# Section 8 — Figures
# ---------------------------------------------------------------------------

def cell_figures(method_name: str) -> str:
    return f'''# ============================================================
# Section 8: Figures
# Generates publication-ready figures. Saved to ./figures/
# ============================================================

if "all_results" in dir() and all_results:
    fig, ax = plt.subplots(figsize=(8, 5))

    models = [r["model"] for r in all_results]
    f1s    = [r["f1"]    for r in all_results]
    accs   = [r["accuracy"] for r in all_results]

    x = range(len(models))
    width = 0.35
    bars1 = ax.bar([i - width/2 for i in x], accs, width, label="Accuracy", color="#4C72B0")
    bars2 = ax.bar([i + width/2 for i in x], f1s,  width, label="F1 (weighted)", color="#DD8452")

    ax.set_xticks(list(x))
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Comparison — Accuracy & F1")
    ax.legend()
    ax.axhline(y=max(f1s), color="red", linestyle="--", alpha=0.3, label="Best F1")

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{{bar.get_height():.3f}}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{{bar.get_height():.3f}}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    fig_path = f"{{CONFIG[\'figures_dir\']}}/model_comparison.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"✓ Comparison figure saved: {{fig_path}}")

print("\\n=== Experiment Complete ===")
print(f"Results: {{CONFIG[\'output_dir\']}}/results.json")
print(f"LaTeX:   {{CONFIG[\'output_dir\']}}/results_table.tex")
print(f"Figures: {{CONFIG[\'figures_dir\']}}/")
print("\\nNext: Upload results.json to HuggingFace Hub or Google Drive,")
print("then share the ID/link with the research assistant for final paper writing.")'''
