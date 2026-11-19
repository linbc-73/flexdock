"""Generate configs/docking/diffusion_bridge.yaml from an existing config.

Applies the diffusion-bridge generation paradigm:
- sidechain torsion angles follow a VE diffusion process (score matching)
  instead of the bridge/flow matching, i.e. sidechain_tor_bridge=False
- the backbone is modelled with the FlexDock geometric flow bridge
  (flexible_backbone=True, unchanged from generated_hierarchical_config.yaml)
- the sidechain VE noise schedule is exponential in
  [sidechain_tor_sigma_min, sidechain_tor_sigma_max]

The generated config mirrors the previous 4-GPU "bs8" experiment
(diffusion_pocket-4gpu-bs8): per-GPU batch_size=2 on 4 devices with the
same optimizer/scheduler/loss settings, wandb enabled, 200 epochs, and a
snapshot of the epoch-161 checkpoint.
"""

import copy

import yaml

SRC = "configs/docking/generated_hierarchical_config.yaml"
DST = "configs/docking/diffusion_bridge.yaml"

RUN_NAME = "diffusion_bridge-4gpu-bs8"

with open(SRC) as f:
    cfg = yaml.full_load(f)

for section_name, section in cfg.items():
    if not isinstance(section, dict):
        continue
    if "sidechain_tor_bridge" in section:
        section["sidechain_tor_bridge"] = False
    if "sidechain_tor_sigma" in section:
        section["sidechain_tor_sigma"] = None
    if "sc_tor_bridge_alpha" in section:
        section["sc_tor_bridge_alpha"] = None
    if "restart_dir" in section:
        section["restart_dir"] = None
    if "run_name" in section:
        section["run_name"] = RUN_NAME
    # nested subsections of transforms
    if isinstance(section.get("time_args"), dict):
        section["time_args"]["sc_tor_bridge_alpha"] = None
    if isinstance(section.get("sigma_args"), dict):
        section["sigma_args"]["sidechain_tor_sigma"] = None
        section["sigma_args"]["sidechain_tor_sigma_min"] = 0.0314
        section["sigma_args"]["sidechain_tor_sigma_max"] = 3.14
    if isinstance(section.get("protein"), dict):
        section["protein"]["sidechain_tor_bridge"] = False

# top-level keys used by train_config.py
cfg["run_name"] = RUN_NAME

# the sampler reads its sigma values from a nested `sigma` section
cfg["sampler"]["sigma"] = copy.deepcopy(cfg["sigma"])

# --- experiment setup, mirroring diffusion_pocket-4gpu-bs8 ---
# trainer: 4 GPUs, 200 epochs (no grad clipping, like the previous run)
cfg["trainer"]["devices"] = 4
cfg["trainer"]["max_epochs"] = 200
# per-GPU batch size used by the previous 4-GPU run
cfg["data"]["batch_size"] = 2
# snapshot the checkpoint at epoch 161 (in addition to best/last)
cfg["callbacks"]["save_epoch_ckpt"] = 161
# wandb run name
cfg["logger"]["name"] = RUN_NAME

with open(DST, "w") as f:
    f.write(
        "# Diffusion-bridge generation paradigm:\n"
        "#   - ligand translation/rotation/torsion: VE diffusion (score matching),\n"
        "#     pocket-local (tr_sigma_max = 5) with the prior centred at the pocket\n"
        "#   - sidechain torsion angles: VE diffusion (score matching) instead of the\n"
        "#     bridge/flow matching, selected via sidechain_tor_bridge=False\n"
        "#   - backbone: FlexDock geometric flow bridge (flexible_backbone=True),\n"
        "#     identical to generated_hierarchical_config.yaml\n"
        "# Everything else (model, features, loss weights, data) is identical\n"
        "# to generated_hierarchical_config.yaml.\n"
        "#\n"
        "# Experiment setup mirrors diffusion_pocket-4gpu-bs8: 4 GPUs\n"
        "# (CUDA_VISIBLE_DEVICES=0,1,2,3), per-GPU batch_size=2, 200 epochs,\n"
        "# snapshot of the epoch-161 checkpoint, wandb enabled.\n"
        "# Train with:\n"
        "#   python scripts/train/train_config.py configs/docking/diffusion_bridge.yaml\n"
    )
    yaml.safe_dump(cfg, f, sort_keys=False)

print(f"Wrote {DST}")
