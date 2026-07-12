"""
Evaluation / inference script for WXTX Round1.

Loads a trained model and PCA, predicts channels for test positions,
and saves the results.
"""
import os
import sys
import argparse
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    CHECKPOINT_DIR, OUTPUT_DIR, DATA_DIR,
    BATCH_SIZE, DEVICE,
)
from data_loader import load_train_data, load_test_positions
from channel_preproc import ChannelPCA
from model import ChannelPredictor
from features import compute_all_features
from utils import ensure_dir


def parse_args():
    parser = argparse.ArgumentParser(description="WXTX Baseline v1 Evaluation")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint (default: checkpoints/best_model.pt)")
    parser.add_argument("--pca", type=str, default=None,
                        help="Path to PCA file (default: checkpoints/pca_K128.pkl)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for predictions (default: outputs/test_predictions.npy)")
    parser.add_argument("--batch_size", type=int, default=32)
    return parser.parse_args()


@torch.no_grad()
def predict_test(model, pca, test_positions, batch_size, device):
    """
    Predict channels for all test positions.

    Args:
        model: ChannelPredictor
        pca: ChannelPCA
        test_positions: (500, 3) float32
        batch_size: int

    Returns:
        H_pred: (500, 256, 4, 192) complex64
    """
    model.eval()
    P = test_positions.shape[0]
    predictions = []

    for start in tqdm(range(0, P, batch_size), desc="Predicting"):
        end = min(start + batch_size, P)
        batch_pos = torch.from_numpy(test_positions[start:end]).float().to(device)

        # Compute features
        feats = compute_all_features(batch_pos)  # (B, INPUT_DIM)

        # Predict latent
        z_pred, log_power_pred = model.predict(feats)

        # Decode to channel
        z_np = z_pred.cpu().numpy()
        lp_np = log_power_pred.cpu().numpy()
        H_batch = pca.decode(z_np, lp_np)  # (B, 256, 4, 192)

        predictions.append(H_batch)

    H_pred = np.concatenate(predictions, axis=0)  # (500, 256, 4, 192)
    return H_pred.astype(np.complex64)


def main():
    args = parse_args()

    # Default paths
    ckpt_path = args.checkpoint or os.path.join(CHECKPOINT_DIR, "best_model.pt")
    pca_path = args.pca or os.path.join(CHECKPOINT_DIR, "pca_K128.pkl")
    output_path = args.output or os.path.join(OUTPUT_DIR, "test_predictions.npy")

    print(f"[Eval] Checkpoint: {ckpt_path}")
    print(f"[Eval] PCA: {pca_path}")
    print(f"[Eval] Output: {output_path}")

    # Load PCA
    print("\nLoading PCA...")
    pca = ChannelPCA()
    pca.load(pca_path)

    # Load model
    print("Loading model...")
    model = ChannelPredictor().to(DEVICE)
    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"  Loaded from epoch {checkpoint.get('epoch', 'unknown')}")

    # Load test positions
    print("\nLoading test positions...")
    test_pos = load_test_positions()
    test_pos = test_pos.astype(np.float32)

    # Predict
    print(f"\nPredicting {test_pos.shape[0]} test samples...")
    H_pred = predict_test(model, pca, test_pos, args.batch_size, DEVICE)

    # Save
    ensure_dir(os.path.dirname(output_path))
    print(f"\nSaving predictions to {output_path}")
    print(f"  Shape: {H_pred.shape}, dtype: {H_pred.dtype}")
    np.save(output_path, H_pred)

    # Quick stats
    power = np.mean(np.abs(H_pred) ** 2)
    print(f"  Mean power: {power:.6f}")
    print("Done!")


if __name__ == "__main__":
    main()
