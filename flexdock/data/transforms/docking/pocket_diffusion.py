import numpy as np
import torch

from flexdock.data.conformers.modify import modify_conformer_torsion_angles
from flexdock.data.transforms.docking.protein import ProteinTransform
from flexdock.geometry.manifolds import torus


class SidechainDiffusionProteinTransform(ProteinTransform):
    """DiffDock-Pocket style protein transform.

    Replaces the sidechain bridge (flow matching) with a variance-exploding
    diffusion process over the sidechain torsion angles: the rotatable bonds of
    the flexible residues are perturbed with wrapped-normal noise
    N(0, sc_tor_sigma(t)^2) around their (conformer-matched) apo values and the
    model is trained on the corresponding torus scores, mirroring the ligand
    torsion diffusion of `LigandTransform`.

    Backbone handling is inherited from `ProteinTransform` unchanged; in the
    DiffDock-Pocket paradigm the backbone is kept fixed
    (flexible_backbone=False).

    This transform is selected by `construct_transform` when
    `flexible_sidechains=True` and `sidechain_tor_bridge=False`.
    """

    def apply_sidechain_transform(self, data, t_dict, sigma_dict):
        sc_tor_sigma = sigma_dict["sc_tor_sigma"]
        if sc_tor_sigma is None:
            raise ValueError(
                "sc_tor_sigma cannot be None when flexible_sidechains=True. "
                "For sidechain diffusion (sidechain_tor_bridge=False) an "
                "exponential schedule for the sidechain torsions has to be "
                "provided via sidechain_tor_sigma_min/sidechain_tor_sigma_max."
            )

        atom_store = data["atom", "atom_bond", "atom"]
        num_rotatable_bonds = int(atom_store.edge_mask.sum())

        torsion_updates = np.random.normal(
            loc=0.0, scale=sc_tor_sigma, size=num_rotatable_bonds
        )

        data.sidechain_tor_reg_target = (
            torch.from_numpy(-torsion_updates).float()
        )
        data.sidechain_tor_score = (
            torch.from_numpy(torus.score(torsion_updates, sc_tor_sigma)).float()
        )
        data.sidechain_tor_sigma_edge = np.ones(num_rotatable_bonds) * sc_tor_sigma

        data["atom"].pos = modify_conformer_torsion_angles(
            pos=data["atom"].pos,
            edge_index=atom_store.edge_index,
            mask_rotate=atom_store.edge_mask,
            fragment_index=data["atom_bond", "atom"].atom_fragment_index,
            torsion_updates=torch.from_numpy(torsion_updates).float(),
            sidechains=True,
        )

        return data
