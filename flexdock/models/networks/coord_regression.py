"""Pluggable coordinate-regression heads for docking models.

These heads attach to `TensorProductScoreModel` and turn it from a
score/drift-matching model into a direct regression model of the bound
ligand pose, in the spirit of regression-based flexible docking methods
(e.g. FIGRDock, FABFlex). They are built only when explicitly enabled via
the model config (`ligand_coordinate_regression: true`) and are fully
optional: every other training paradigm is unaffected.

The predicted quantity is a per-ligand-atom displacement from the current
(noised) position to the bound position, predicted by an SE(3)-equivariant
linear read-out of the ligand node features, so the head is itself
equivariant and can be supervised with a plain MSE on displacements (see
`FlexDockLoss.compute_coordinate_regression_loss`).
"""

from e3nn.o3 import Linear
import torch
from torch import nn

from flexdock.models.tensor_ops import clamped_norm


class LigandCoordinateRegressionHead(nn.Module):
    """Per-ligand-atom displacement head (equivariant).

    Decodes one 3D displacement vector per ligand atom from the final ligand
    node irreps. The direction comes from an equivariant `o3.Linear`
    (sum of the odd and even vector parts, mirroring the backbone drift
    head), the magnitude from an MLP conditioned on the noise-level
    embedding, so the head stays consistent with the rest of the network.
    """

    def __init__(
        self,
        in_irreps,
        ns: int,
        sigma_embed_dim: int,
        dropout: float = 0.0,
        activation: nn.Module = None,
    ):
        super().__init__()
        self.o3_linear = Linear(
            irreps_in=in_irreps,
            irreps_out="2x1o + 2x1e",
            internal_weights=True,
            shared_weights=True,
        )
        self.disp_final_layer = nn.Sequential(
            nn.Linear(1 + sigma_embed_dim, ns),
            nn.Dropout(dropout),
            activation if activation is not None else nn.SiLU(),
            nn.Linear(ns, 1),
        )

    def forward(self, lig_node_attr, graph_sigma_emb, ligand_batch):
        """
        Args:
            lig_node_attr: final ligand node features [N_lig, dim(irreps)]
            graph_sigma_emb: per-graph noise embedding [B, sigma_embed_dim]
            ligand_batch: graph index of each ligand atom [N_lig]

        Returns:
            Per-atom displacement vectors [N_lig, 3]
        """
        vecs = self.o3_linear(lig_node_attr)
        disp = vecs[:, :3] + vecs[:, 3:6]

        disp_norm = clamped_norm(disp, dim=1, min=1e-6).unsqueeze(1)
        disp = disp / disp_norm * self.disp_final_layer(
            torch.cat([disp_norm, graph_sigma_emb[ligand_batch]], dim=1)
        )
        return disp
