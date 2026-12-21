"""
MSE (Motional Stark Effect) raw measurement mapping for DIII-D

Exposes the EFIT02 MEASUREMENTS nodes that the MSE synthetic diagnostic in ida_lite
(D3D/synt_diags/MSE.py, load_data) reads: the time base, the channel geometry, the
A1GAM..A6GAM coefficients of the MSE relation, and the measured and fit quantities.

No composition is done here: each field returns the raw node as fetched.
"""

from ..core import RequirementStage, Requirement, IDSEntrySpec
from .base import IDSMapper


class MseMapper(IDSMapper):
    """Maps DIII-D MSE measurement nodes (EFIT02 MEASUREMENTS) to raw fields."""

    TREE = 'EFIT02'

    # Raw MEASUREMENTS nodes, in the order MSE.py load_data reads them.
    # A7GAM is not on the tree and is therefore not listed (MSE.py defaults it to 0).
    NODES = [
        'MTIME',
        'RRGAM', 'ZZGAM',
        'A1GAM', 'A2GAM', 'A3GAM', 'A4GAM', 'A5GAM', 'A6GAM',
        'TANGAM', 'CMGAM', 'SIGGAM', 'FWTGAM',
    ]

    CONFIG_PATH = 'mse.yaml'

    def __init__(self, **kwargs):
        super().__init__()
        self.measurements_node = f'\\{self.TREE}::TOP.MEASUREMENTS'
        self._build_specs()

    def _build_specs(self):
        for node in self.NODES:
            internal = f'mse._{node.lower()}'
            public = f'mse.{node.lower()}'

            # Internal dependency: the raw node, fetched from the EFIT02 tree
            self.specs[internal] = IDSEntrySpec(
                stage=RequirementStage.DIRECT,
                static_requirements=[
                    Requirement(f'{self.measurements_node}.{node}', 0, self.TREE),
                ],
                ids_path=internal,
            )

            # User-facing field: the raw node passed through unchanged
            self.specs[public] = IDSEntrySpec(
                stage=RequirementStage.COMPUTED,
                depends_on=[internal],
                compose=self._make_passthrough(node),
                ids_path=public,
            )

    def _make_passthrough(self, node):
        def compose(shot, raw_data):
            return raw_data[Requirement(f'{self.measurements_node}.{node}', shot, self.TREE).as_key()]
        return compose
