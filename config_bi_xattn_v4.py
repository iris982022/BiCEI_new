import os

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

# =========================
# Input paths
# =========================
DATA_TSV = os.environ.get("BICEI_DATA_TSV", os.path.join(REPO_DIR, "data", "final_data_index.tsv"))
MAP_EXPR = os.environ.get("BICEI_MAP_EXPR", os.path.join(REPO_DIR, "data", "mapping_features_expr.tsv"))
MAP_EDIT = os.environ.get("BICEI_MAP_EDIT", os.path.join(REPO_DIR, "data", "mapping_features_edit.tsv"))
CONDITIONS_TSV = os.environ.get(
    "BICEI_CONDITIONS_TSV", os.path.join(REPO_DIR, "data", "combined_metadata.lite.tsv")
)

# =========================
# Output
# =========================
RUN_DIR = os.environ.get("BICEI_RUN_DIR", os.path.join(REPO_DIR, "runs", "bicei_v4"))
SPLIT_DIR = os.path.join(RUN_DIR, "split")
CACHE_DIR = os.path.join(RUN_DIR, "cache")
MODEL_DIR = os.path.join(RUN_DIR, "model")
METRIC_DIR = os.path.join(RUN_DIR, "metrics")
for _d in [RUN_DIR, SPLIT_DIR, CACHE_DIR, MODEL_DIR, METRIC_DIR]:
    os.makedirs(_d, exist_ok=True)

# =========================
# Data / target definition
# =========================
EPS = 1e-6
LOGIT_CLIP = 12.0
MIN_COV_TRAIN = 5
MIN_COV_EVAL = 10
DTYPE = "float32"
CHUNK_ROWS = 256

# =========================
# Neural context contract: exact reproduction of the released checkpoint. Its
# legacy four-field serialized key has two observed source/status combinations;
# sample_type and tissue remain metadata for analysis, not neural-condition ids.
# =========================
CONTEXT_MODE = "manuscript"
COND_FIELDS = ["source", "tumor_or_disease"]
COND_SERIALIZATION_FIELDS = ["source", "sample_type", "tissue", "tumor_or_disease"]
CONDITION_MISSING_TOKEN = "nan"
MANUSCRIPT_CONDITION_VOCAB = [
    "GTEx|nan|nan|normal",
    "TCGA|nan|nan|tumor",
]

# =========================
# Expression feature selection (train only)
# =========================
# The manuscript-specific modeling matrix is an upstream preprocessing product:
# 63,856 harmonized genes -> 30,694 genes expressed (>0) in at least 95% of
# all 19,690 cohort samples. This script then performs the training-only
# variance ranking/whitelist retention that yields the 12,000 model features.
MANUSCRIPT_N_SAMPLES = 19690
MANUSCRIPT_N_EXPR_CANDIDATES = 30694
EXPR_UPSTREAM_MIN_PREVALENCE = 0.95
REQUIRE_MANUSCRIPT_INPUT_PROFILE = os.environ.get(
    "BICEI_REQUIRE_MANUSCRIPT_INPUT_PROFILE", "1"
).strip().lower() not in {"0", "false", "no"}
KEEP_EXPR = 12000
VAR_MIN_E = 0.02

# =========================
# Editing site filtering (train only)
# =========================
KEEP_SITE = 14000
MIN_SITE_NONZERO_FRAC = 0.01
MIN_SITE_VAR_LOGIT = 0.002

# =========================
# Split settings
# =========================
SPLIT_MODE = os.environ.get("BICEI_SPLIT_MODE", "group_project").strip().lower()
SPLIT_SEED = 42
TRAIN_FRAC = 0.8
VAL_FRAC = 0.1

# =========================
# Fresh held-out masked-reconstruction diagnostics.
# These settings make new evaluation runs deterministic; they do not replace
# the archived preprocessing/evaluation outputs used for the manuscript reconstruction analysis.
# =========================
RECON_EVAL_SEED = 42
RECON_EVAL_MASK_E = 0.08
RECON_EVAL_MASK_A = 0.25

# =========================
# DataLoader / hardware
# =========================
DEVICE = "cuda"
BATCH_SIZE = 24
NUM_WORKERS = 4
USE_AMP = True
PIN_MEMORY = True

# =========================
# Model size
# =========================
HIDDEN_VEC = 448
D_MODEL = 128
E_TOKENS = 16
A_TOKENS = 16
N_HEADS = 4
N_XATTN_BLOCKS = 3
DROPOUT = 0.15
COND_EMB_DIM = 64
DECODE_RANK = 160

# =========================
# Optimization
# =========================
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
LOG_EVERY = 50
EARLY_STOP_PATIENCE = 8

# =========================
# Rare-site weighting
# =========================
RARE_SITE_ALPHA = 0.50
RARE_SITE_W_MIN = 1.0
RARE_SITE_W_MAX = 3.0

# =========================
# Final checkpoint policy
# The manuscript's final joint model is the phase 4 checkpoint.
# =========================
FINAL_CKPT_PHASE = "phase4_joint_Alight"

# =========================
# Phase schedule
# =========================
PHASES = [
    {
        "name": "phase1_balanced",
        "epochs": 18,
        "lr": 2e-4,
        "mode": "balanced",
        "mask_e": 0.12,
        "mask_a": 0.12,
        "w_e": 1.00,
        "w_a_logit": 1.00,
        "w_a_ratio": 0.70,
        "w_a_calib": 0.08,
        "w_a_binom": 0.35,
        "score": "balanced",
    },
    {
        "name": "phase2_E_from_A",
        "epochs": 10,
        "lr": 1.5e-4,
        "mode": "e_from_a",
        "mask_e": 1.00,
        "mask_a": 0.05,
        "w_e": 1.25,
        "w_a_logit": 0.12,
        "w_a_ratio": 0.06,
        "w_a_calib": 0.02,
        "w_a_binom": 0.04,
        "score": "e_from_a",
    },
    {
        "name": "phase3_A_from_E",
        "epochs": 30,
        "lr": 1.0e-4,
        "mode": "a_from_e",
        "mask_e": 0.03,
        "mask_a": 1.00,
        "w_e": 0.06,
        "w_a_logit": 1.55,
        "w_a_ratio": 1.00,
        "w_a_calib": 0.20,
        "w_a_binom": 0.55,
        "score": "a_from_e",
    },
    {
        "name": "phase4_joint_Alight",
        "epochs": 4,
        "lr": 5e-5,
        "mode": "joint",
        "mask_e": 0.08,
        "mask_a": 0.25,
        "w_e": 0.45,
        "w_a_logit": 1.20,
        "w_a_ratio": 0.85,
        "w_a_calib": 0.14,
        "w_a_binom": 0.40,
        "score": "joint",
    },
]

# =========================
# Whitelist genes
# =========================
WHITELIST_GENES = sorted(set([
    "ADAR", "ADARB1", "ADARB2",
    "ILF2", "ILF3", "TNPO1", "XPO5", "PIN1", "WWP2",
    "IFIH1", "DDX58", "MAVS", "TLR3", "TBK1", "IRF3", "IRF7",
    "IFNAR1", "IFNAR2", "JAK1", "TYK2", "STAT1", "STAT2",
    "OAS1", "OAS2", "OAS3", "RNASEL", "EIF2AK2", "PRKRA", "ZBP1"
]))
