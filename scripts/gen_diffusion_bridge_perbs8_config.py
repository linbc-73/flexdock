"""Generate configs/docking/diffusion_bridge_perbs8.yaml (FlexDock-aligned batch size).

Identical to configs/docking/diffusion_bridge.yaml (same diffusion-bridge
generation paradigm, same optimizer/scheduler/loss settings, 4 GPUs, 200
epochs, epoch-161 checkpoint snapshot), except the per-GPU batch size is 8
instead of 2. This matches the original FlexDock run
(device12-lr7e-4-decay0.0-bn-ema): 4 GPUs x batch_size 8 gives the same
480 steps/epoch and the same effective batch of 32 samples per update, so
the two runs are aligned in optimisation steps per epoch.
"""

import yaml

SRC = "configs/docking/diffusion_bridge.yaml"
DST = "configs/docking/diffusion_bridge_perbs8.yaml"

RUN_NAME = "diffusion_bridge-4gpu-perbs8"

with open(SRC) as f:
    cfg = yaml.full_load(f)

cfg["run_name"] = RUN_NAME
cfg["logger"]["name"] = RUN_NAME
cfg["trainer"]["devices"] = 4
cfg["trainer"]["max_epochs"] = 200
cfg["data"]["batch_size"] = 8
cfg["callbacks"]["save_epoch_ckpt"] = 161

with open(DST, "w") as f:
    f.write(
        "# Diffusion-bridge generation paradigm (identical to diffusion_bridge.yaml):\n"
        "#   - sidechain torsion angles: VE diffusion (score matching)\n"
        "#   - backbone: FlexDock geometric flow bridge (flexible_backbone=True)\n"
        "# Experiment setup mirrors the original FlexDock run device12-lr7e-4-decay0.0-bn-ema:\n"
        "#   4 GPUs (CUDA_VISIBLE_DEVICES picked at launch), per-GPU batch_size=8,\n"
        "#   200 epochs, snapshot of the epoch-161 checkpoint, wandb enabled.\n"
        "# With batch_size=8 per GPU, one epoch is 15384/(8 x 4) = 480 optimiser steps,\n"
        "# matching FlexDock's step count per epoch; epoch 161 then corresponds to\n"
        "# ~77k optimiser steps, the same total budget the FlexDock run consumed in\n"
        "# its 163 epochs.\n"
        "# Train with:\n"
        "#   python scripts/train/train_config.py configs/docking/diffusion_bridge_perbs8.yaml\n"
    )
    yaml.safe_dump(cfg, f, sort_keys=False)

print(f"Wrote {DST}")
