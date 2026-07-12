"""
Training script for WXTX Round1 Baseline v1.

Trains the Fourier-MLP model to predict PCA-compressed channel latent vectors
from position features, with joint NMSE + PAS + PDP loss.
"""
import os
import sys
import time
import json
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Add parent dir to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR, LOG_DIR,
    K_LATENT, BATCH_SIZE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    ADAM_BETAS, ADAM_EPS, WARMUP_EPOCHS, MIN_LR,
    EARLY_STOP_PATIENCE, EARLY_STOP_MIN_DELTA, GRAD_CLIP_NORM,
    LAMBDA_Z, LAMBDA_H, LAMBDA_PAS, LAMBDA_PDP,
    LAMBDA_Z_ANNEAL_EPOCHS, LOG_INTERVAL, SAVE_INTERVAL,
    VAL_RATIO, NUM_WORKERS, USE_AMP, DEVICE, EPS,
)
from data_loader import load_train_data, create_dataloaders
from channel_preproc import ChannelPCA
from model import ChannelPredictor
from losses import CombinedLoss, nmse_loss, pas_loss, pdp_loss, latent_mse_loss
from utils import set_seed, ensure_dir, get_model_size


def parse_args():
    parser = argparse.ArgumentParser(description="WXTX Baseline v1 Training")
    parser.add_argument("--pca_path", type=str, default=None,
                        help="Path to pre-fitted PCA file")
    parser.add_argument("--pca_only", action="store_true",
                        help="Fit PCA and exit (Phase A)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--k_latent", type=int, default=K_LATENT)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def fit_and_save_pca(H_train, K, save_path):
    """Fit PCA and save to disk."""
    print(f"\n{'='*60}")
    print(f"Phase A: Fitting PCA (K={K})")
    print(f"{'='*60}")
    pca = ChannelPCA(K=K)
    pca.fit(H_train)
    pca.save(save_path)
    return pca


@torch.no_grad()
def validate(model, dataloader, pca, criterion, device):
    """Run validation and return metrics."""
    model.eval()
    total_loss = 0.0
    total_nmse = 0.0
    total_pas = 0.0
    total_pdp = 0.0
    total_lz = 0.0
    n_batches = 0

    for batch in dataloader:
        feats = batch["features"].to(device)
        H_true = batch["H"].to(device)
        z_true = batch["z_target"].to(device)
        log_power_true = batch["log_power_target"].to(device)

        # Predict
        z_pred, log_power_pred = model.predict(feats)

        # Decode to channel (all PyTorch ops — gradients flow)
        H_pred = pca.decode_torch(z_pred, log_power_pred)

        # Compute loss components
        l_z = latent_mse_loss(z_pred, z_true)
        l_nmse = nmse_loss(H_pred, H_true)
        l_pas = pas_loss(H_pred, H_true)
        l_pdp = pdp_loss(H_pred, H_true)

        total = (
            criterion.lambda_z * l_z
            + criterion.lambda_h * l_nmse
            + criterion.lambda_pas * l_pas
            + criterion.lambda_pdp * l_pdp
        )

        total_loss += total.item()
        total_lz += l_z.item()
        total_nmse += l_nmse.item()
        total_pas += l_pas.item()
        total_pdp += l_pdp.item()
        n_batches += 1

    metrics = {
        "loss": total_loss / n_batches,
        "l_z": total_lz / n_batches,
        "nmse": total_nmse / n_batches,
        "pas": total_pas / n_batches,
        "pdp": total_pdp / n_batches,
    }
    return metrics


def train(args):
    set_seed(args.seed)

    # ── Load Data ──────────────────────────────────────────────────
    print("Loading training data...")
    H_full, positions = load_train_data()

    # Convert from float64 to float32 for positions
    positions = positions.astype(np.float32)

    # ── Load or Fit PCA ────────────────────────────────────────────
    pca_path = args.pca_path or os.path.join(CHECKPOINT_DIR, f"pca_K{args.k_latent}.pkl")
    ensure_dir(CHECKPOINT_DIR)

    if os.path.exists(pca_path) and not args.pca_only:
        print(f"Loading pre-fitted PCA from {pca_path}")
        pca = ChannelPCA(K=args.k_latent)
        pca.load(pca_path)
    else:
        pca = fit_and_save_pca(H_full, args.k_latent, pca_path)
        if args.pca_only:
            print("PCA fitting complete. Exiting (--pca_only).")
            return

    # Print PCA reconstruction quality
    print("\n[PCA Audit] Computing reconstruction metrics on training set...")
    # Use a subset for speed
    audit_n = min(500, H_full.shape[0])
    H_audit = np.array(H_full[:audit_n])
    H_recon = pca.reconstruct(H_audit)
    # Compute metrics in torch
    H_audit_t = torch.from_numpy(H_audit.astype(np.complex64))
    H_recon_t = torch.from_numpy(H_recon.astype(np.complex64))
    nmse_val = nmse_loss(H_recon_t, H_audit_t)
    pas_val = 1.0 - pas_loss(H_recon_t, H_audit_t)  # convert back to similarity
    pdp_val = 1.0 - pdp_loss(H_recon_t, H_audit_t)

    import math
    nmse_db = 10.0 * math.log10(max(nmse_val.item(), 1e-12))
    print(f"  PCA Reconstruction (K={args.k_latent}):")
    print(f"    NMSE: {nmse_val.item():.6f} ({nmse_db:.2f} dB)")
    print(f"    PAS CosSim: {pas_val.item():.6f}")
    print(f"    PDP CosSim: {pdp_val.item():.6f}")

    # ── Create DataLoaders ─────────────────────────────────────────
    train_loader, val_loader, train_idx, val_idx = create_dataloaders(
        H_full, positions, pca=pca,
        batch_size=args.batch_size, val_ratio=VAL_RATIO,
    )

    # ── Model ──────────────────────────────────────────────────────
    model = ChannelPredictor().to(DEVICE)
    print(f"\n[Model] ChannelPredictor: {get_model_size(model):,} parameters")
    print(f"[Model] Input dim: {model.input_dim}, Hidden: {model.hidden_dim}, "
          f"K_latent: {model.k_latent}")

    # ── Optimizer & Scheduler ──────────────────────────────────────
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=ADAM_BETAS,
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
    )

    total_steps = len(train_loader) * args.epochs
    warmup_steps = len(train_loader) * WARMUP_EPOCHS

    # Cosine annealing with linear warmup
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(MIN_LR / args.lr, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ── Loss ───────────────────────────────────────────────────────
    criterion = CombinedLoss(
        lambda_z=LAMBDA_Z,
        lambda_h=LAMBDA_H,
        lambda_pas=LAMBDA_PAS,
        lambda_pdp=LAMBDA_PDP,
    )

    # ── Logging ────────────────────────────────────────────────────
    ensure_dir(LOG_DIR)
    writer = SummaryWriter(log_dir=LOG_DIR)

    # ── Training Loop ──────────────────────────────────────────────
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    global_step = 0
    scaler = torch.cuda.amp.GradScaler() if USE_AMP else None

    print(f"\n{'='*60}")
    print(f"Training: {args.epochs} epochs, {len(train_loader)} batches/epoch")
    print(f"Device: {DEVICE}, AMP: {USE_AMP}")
    print(f"{'='*60}\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_lz = 0.0
        epoch_nmse = 0.0
        epoch_pas = 0.0
        epoch_pdp = 0.0
        t0 = time.time()

        # Anneal lambda_z
        if epoch <= LAMBDA_Z_ANNEAL_EPOCHS:
            current_lz = LAMBDA_Z * (1.0 - epoch / LAMBDA_Z_ANNEAL_EPOCHS)
            criterion.set_lambda_z(current_lz)
        else:
            criterion.set_lambda_z(0.0)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:3d}/{args.epochs}", leave=False)
        for batch_idx, batch in enumerate(pbar):
            feats = batch["features"].to(DEVICE)              # (B, INPUT_DIM)
            H_true = batch["H"].to(DEVICE)                    # (B, 256, 4, 192)
            z_true = batch["z_target"].to(DEVICE)             # (B, K)
            log_power_true = batch["log_power_target"].to(DEVICE)  # (B,)

            # Forward
            if USE_AMP:
                with torch.cuda.amp.autocast():
                    z_pred, log_power_pred = model.predict(feats)
                    # Decode: need to go through numpy for PCA inverse
                    H_pred = pca.decode_torch(z_pred, log_power_pred)
                    loss, loss_dict = criterion(H_pred, H_true, z_pred, z_true)
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                z_pred, log_power_pred = model.predict(feats)
                H_pred = pca.decode_torch(z_pred, log_power_pred)
                loss, loss_dict = criterion(H_pred, H_true, z_pred, z_true)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                optimizer.step()

            scheduler.step()

            epoch_loss += loss_dict["total"]
            epoch_lz += loss_dict["l_z"]
            epoch_nmse += loss_dict["l_nmse"]
            epoch_pas += loss_dict["l_pas"]
            epoch_pdp += loss_dict["l_pdp"]

            global_step += 1

            # Update progress bar
            if batch_idx % LOG_INTERVAL == 0:
                pbar.set_postfix({
                    "loss": f"{loss_dict['total']:.4f}",
                    "nmse": f"{loss_dict['l_nmse']:.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                })

            # TensorBoard logging
            if global_step % LOG_INTERVAL == 0:
                writer.add_scalar("train/loss", loss_dict["total"], global_step)
                writer.add_scalar("train/l_z", loss_dict["l_z"], global_step)
                writer.add_scalar("train/nmse", loss_dict["l_nmse"], global_step)
                writer.add_scalar("train/pas", loss_dict["l_pas"], global_step)
                writer.add_scalar("train/pdp", loss_dict["l_pdp"], global_step)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)
                writer.add_scalar("train/lambda_z", criterion.lambda_z, global_step)

        # ── Epoch Summary ──────────────────────────────────────────
        n_batches = len(train_loader)
        avg_loss = epoch_loss / n_batches
        dt = time.time() - t0

        # Validation
        val_metrics = validate(model, val_loader, pca, criterion, DEVICE)

        import math
        val_nmse_db = 10.0 * math.log10(max(val_metrics["nmse"], 1e-12))

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val NMSE: {val_metrics['nmse']:.4f} ({val_nmse_db:.1f} dB) | "
            f"Val PAS: {val_metrics['pas']:.4f} | "
            f"Val PDP: {val_metrics['pdp']:.4f} | "
            f"λz: {criterion.lambda_z:.3f} | "
            f"Time: {dt:.1f}s"
        )

        writer.add_scalar("val/loss", val_metrics["loss"], epoch)
        writer.add_scalar("val/nmse", val_metrics["nmse"], epoch)
        writer.add_scalar("val/pas", val_metrics["pas"], epoch)
        writer.add_scalar("val/pdp", val_metrics["pdp"], epoch)

        # ── Checkpoint ─────────────────────────────────────────────
        if val_metrics["loss"] < best_val_loss - EARLY_STOP_MIN_DELTA:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            patience_counter = 0
            ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "pca_path": pca_path,
                    "config": {
                        "k_latent": args.k_latent,
                        "batch_size": args.batch_size,
                        "lr": args.lr,
                    },
                },
                ckpt_path,
            )
            print(f"  ✓ Saved best checkpoint (epoch {epoch})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping at epoch {epoch} (best: {best_epoch})")
                break

        # Periodic save
        if epoch % SAVE_INTERVAL == 0:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch{epoch}.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                ckpt_path,
            )

    writer.close()
    print(f"\nTraining complete. Best epoch: {best_epoch}, Best val loss: {best_val_loss:.6f}")
    return model, pca


if __name__ == "__main__":
    args = parse_args()
    train(args)
