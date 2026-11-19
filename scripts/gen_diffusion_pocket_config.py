"""Generate configs/docking/diffusion_pocket.yaml from an existing config.

Applies the DiffDock-Pocket style generation paradigm:
- sidechain torsion angles follow a VE diffusion process (score matching)
  instead of the bridge/flow matching, i.e. sidechain_tor_bridge=False
- the backbone is kept fixed (flexible_backbone=False)
- the sidechain VE noise schedule is exponential in
  [sidechain_tor_sigma_min, sidechain_tor_sigma_max]
"""

import copy

import yaml

SRC = "configs/docking/generated_hierarchical_config.yaml"
DST = "configs/docking/diffusion_pocket.yaml"

with open(SRC) as f:
    cfg = yaml.full_load(f)

for section_name, section in cfg.items():
    if not isinstance(section, dict):
        continue
    if "flexible_backbone" in section:
        section["flexible_backbone"] = False
    if "sidechain_tor_bridge" in section:
        section["sidechain_tor_bridge"] = False
    if "sidechain_tor_sigma" in section:
        section["sidechain_tor_sigma"] = None
    if "bb_tr_sigma" in section:
        section["bb_tr_sigma"] = None
    if "bb_rot_sigma" in section:
        section["bb_rot_sigma"] = None
    if "sc_tor_bridge_alpha" in section:
        section["sc_tor_bridge_alpha"] = None
    if "restart_dir" in section:
        section["restart_dir"] = None
    if "run_name" in section:
        section["run_name"] = "diffusion_pocket"
    # nested subsections of transforms
    if isinstance(section.get("time_args"), dict):
        section["time_args"]["sc_tor_bridge_alpha"] = None
    if isinstance(section.get("sigma_args"), dict):
        section["sigma_args"]["sidechain_tor_sigma"] = None
        section["sigma_args"]["sidechain_tor_sigma_min"] = 0.0314
        section["sigma_args"]["sidechain_tor_sigma_max"] = 3.14
        section["sigma_args"]["bb_tr_sigma"] = None
        section["sigma_args"]["bb_rot_sigma"] = None
    if isinstance(section.get("protein"), dict):
        section["protein"]["sidechain_tor_bridge"] = False

# top-level keys used by train_config.py
cfg["run_name"] = "diffusion_pocket"

# the sampler reads its sigma values from a nested `sigma` section
cfg["sampler"]["sigma"] = copy.deepcopy(cfg["sigma"])

with open(DST, "w") as f:
    f.write(
        "# DiffDock-Pocket style generation paradigm:\n"
        "#   - ligand translation/rotation/torsion: VE diffusion (score matching),\n"
        "#     pocket-local (tr_sigma_max = 5) with the prior centred at the pocket\n"
        "#   - sidechain torsion angles: VE diffusion (score matching) instead of the\n"
        "#     bridge/flow matching, selected via sidechain_tor_bridge=False\n"
        "#   - backbone kept fixed (flexible_backbone=False)\n"
        "# Everything else (model, features, graphs, loss weights, data) is identical\n"
        "# to generated_hierarchical_config.yaml.\n"
    )
    yaml.safe_dump(cfg, f, sort_keys=False)

print(f"Wrote {DST}")
