"""
WXTX Round1 Baseline v1 Configuration.
All hyperparameters and paths are centralized here.
"""
import os

# ── Paths ───────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Round1_Map")
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")

TRAIN_CHANNEL_PATH = os.path.join(DATA_DIR, "Round1_Train_Channel.npy")
TRAIN_POS_PATH = os.path.join(DATA_DIR, "Round1_Train_Pos.npy")
TEST_POS_PATH = os.path.join(DATA_DIR, "Round1_Test_Pos.npy")
MAP_PLY_PATH = os.path.join(DATA_DIR, "Round1_Map.ply")
SETUP_PATH = os.path.join(DATA_DIR, "Round1_Setup.json")

# ── Antenna / Channel Geometry ─────────────────────────────────────
# BS antenna array
M_H = 16   # horizontal elements
M_V = 8    # vertical elements
M_P = 2    # polarizations
M = M_H * M_V * M_P  # 256 total BS antennas

# UE antenna array
N_H = 1    # horizontal elements
N_V = 2    # vertical elements
N_P = 2    # polarizations
N = N_H * N_V * N_P  # 4 total UE antennas

# Subcarriers
S = 192

# BS position (from setup.json)
BS_POS = (50.0, 0.0, 25.0)

# ── PCA / Latent Compression ───────────────────────────────────────
K_LATENT = 128          # latent dimension for channel compression
# When auditing, test: [32, 64, 128, 256, 512]
PCA_AUDIT_K_VALUES = [32, 64, 128, 256, 512]

# ── Input Features ─────────────────────────────────────────────────
FOURIER_LEVELS = 8      # L for Fourier feature encoding
# Geometric features: dx,dy,dz, d_3d, d_xy, sin_phi,cos_phi, sin_theta,cos_theta = 9 dims
GEO_FEAT_DIM = 9
# Total input dim = GEO_FEAT_DIM + 3 * 2 * FOURIER_LEVELS
INPUT_DIM = GEO_FEAT_DIM + 3 * 2 * FOURIER_LEVELS  # 9 + 48 = 57

# ── MLP Architecture ───────────────────────────────────────────────
HIDDEN_DIM = 512
N_LAYERS = 6
ACTIVATION = "silu"     # SiLU / Swish
DROPOUT = 0.0           # set >0 (e.g. 0.05) for regularization
SKIP_LAYER = 3          # skip connection at layer index 3 (0-indexed)

# Output: K_LATENT (PCA real dims, =2×complex_dims) + 1 (log_power)
# PCA encode returns z of shape (P, K_LATENT//2) complex = K_LATENT real values
# Model predicts K_LATENT real values (for z) + 1 (for log_power)
OUTPUT_DIM = K_LATENT + 1

# ── Loss Weights ───────────────────────────────────────────────────
LAMBDA_Z = 0.1      # latent space MSE
LAMBDA_H = 0.2      # channel NMSE
LAMBDA_PAS = 0.35   # power angular spectrum cosine similarity
LAMBDA_PDP = 0.35   # power delay profile cosine similarity

# Lambda-z annealing: linearly decay to 0 over this many epochs
LAMBDA_Z_ANNEAL_EPOCHS = 100

# ── Training ───────────────────────────────────────────────────────
BATCH_SIZE = 16
EPOCHS = 500
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8

# LR schedule
WARMUP_EPOCHS = 10
LR_SCHEDULER = "cosine"     # cosine annealing
MIN_LR = 1e-6

# Early stopping
EARLY_STOP_PATIENCE = 50
EARLY_STOP_MIN_DELTA = 1e-5

# Gradient clipping
GRAD_CLIP_NORM = 1.0

# Validation
VAL_RATIO = 0.15            # spatial validation ratio
SPATIAL_GRID_RES = 5        # grid resolution for spatial split

# ── Data ───────────────────────────────────────────────────────────
NUM_WORKERS = 0             # 0 = main process only (safer for memmap)
EPS = 1e-8                  # numerical stability

# ── Mixed Precision ────────────────────────────────────────────────
USE_AMP = False             # automatic mixed precision; set True on CUDA

# ── Device ─────────────────────────────────────────────────────────
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Logging ────────────────────────────────────────────────────────
LOG_INTERVAL = 10           # log every N batches
SAVE_INTERVAL = 50          # save checkpoint every N epochs
