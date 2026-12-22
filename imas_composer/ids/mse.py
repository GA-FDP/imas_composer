"""
MSE (Motional Stark Effect) polarimetry mapping for DIII-D

Interim source: the MEASUREMENTS nodes of EFIT02ER, mapped into the IMAS mse IDS. EFIT02ER is
EFIT02 with the radial electric field removed from the measured angle (libmse
``mse_fastEr_correction``, CER toroidal rotation only), so it can be compared with a model that
assumes E = 0. The tree is fixed and independent of the EFIT tree of the equilibrium IDS: the
measurement has its own time base.

What EFIT stores and what is mapped:
- TANGAM [-], SIGGAM [-]: tan(gamma) averaged onto EFIT's slices and its uncertainty, not the raw
  ``\\MSE::TOP.ANALYSIS_01:MSEP`` signal (which has no uncertainty).
- FWTGAM: EFIT's fit weight 1 / SIGGAM, zero on channels and slices EFIT did not use.
- MTIME [ms]: time base of all of the above.
- RRGAM, ZZGAM [m], A1GAM..A6GAM: channel position and coefficients of the MSE relation
  (B. W. Rice et al., Rev. Sci. Instrum. 70, 815 (1999), eq. 2)
      tan(gamma) = (A1 B_Z + A5 E_R) / (A2 B_phi + A3 B_R + A4 B_Z + A6 E_Z + A7 E_R),
  read by EFIT from the MSE calibration file (mrz_*.dat). EFIT stores them per slice; they are
  static and mapped as a single active_spatial_resolution entry. EFIT has no A7 node.

A slice EFIT did not write holds the netCDF fill value 9.97e36 in every MEASUREMENTS node (the last 11
slices of EFIT02ER on shot 203188). It is mapped as NaN, with validity_timed -2, and the static
geometry is taken from the other slices.

Open points (coefficient source, A7, E_r, uncertainty) are tracked in the follow-up issue linked
from GA-FDP/imas_composer#167.
"""

import numpy as np

from ..core import RequirementStage, Requirement, IDSEntrySpec
from .base import IDSMapper


class MseMapper(IDSMapper):
    """Maps the MSE nodes of EFIT02ER MEASUREMENTS to the IMAS mse IDS."""

    TREE = 'EFIT02ER'

    NODES = (
        'MTIME', 'RRGAM', 'ZZGAM',
        'A1GAM', 'A2GAM', 'A3GAM', 'A4GAM', 'A5GAM', 'A6GAM',
        'TANGAM', 'SIGGAM', 'FWTGAM',
    )
    COEFFICIENT_NODES = ('A1GAM', 'A2GAM', 'A3GAM', 'A4GAM', 'A5GAM', 'A6GAM')

    # EFIT stores MTIME in ms
    MTIME_TO_SECONDS = 1e-3
    # A slice EFIT did not write holds the netCDF fill value 9.97e36 in every node; read as NaN
    FILL_THRESHOLD = 1e30
    # Some slices hold a huge fill value in FWTGAM instead of a weight; ida_lite treats everything
    # above this bound as unused, and so does this mapper.
    MAX_VALID_WEIGHT = 1e10
    # validity_timed of the IMAS DD: 0 valid from automated processing, -2 invalid, not to be used
    VALID = 0
    INVALID = -2

    CONFIG_PATH = 'mse.yaml'

    def __init__(self, **kwargs):
        super().__init__()
        self.measurements_node = f'\\{self.TREE}::TOP.MEASUREMENTS'
        self._build_specs()

    def _requirement(self, node: str, shot: int) -> Requirement:
        return Requirement(f'{self.measurements_node}.{node}', shot, self.TREE)

    def _node(self, node: str, shot: int, raw_data: dict) -> np.ndarray:
        """The node as floats, with NaN where EFIT wrote the netCDF fill value."""
        values = np.asarray(raw_data[self._requirement(node, shot).as_key()], dtype=float)
        return np.where(np.abs(values) < self.FILL_THRESHOLD, values, np.nan)

    def _build_specs(self):
        for node in self.NODES:
            internal = f'mse._{node.lower()}'
            self.specs[internal] = IDSEntrySpec(
                stage=RequirementStage.DIRECT,
                static_requirements=[self._requirement(node, 0)],
                ids_path=internal,
            )

        fields = {
            'channel.polarisation_angle.time': (['TANGAM', 'MTIME'], self._compose_time),
            'channel.polarisation_angle.data': (['TANGAM'], self._compose_angle),
            'channel.polarisation_angle.data_error_upper': (
                ['TANGAM', 'SIGGAM'], self._compose_angle_error),
            'channel.polarisation_angle.validity_timed': (['FWTGAM'], self._compose_validity),
            'channel.active_spatial_resolution.time': (
                ['RRGAM', 'MTIME'], self._compose_resolution_time),
            'channel.active_spatial_resolution.centre.r': (['RRGAM'], self._compose_centre_r),
            'channel.active_spatial_resolution.centre.z': (['ZZGAM'], self._compose_centre_z),
            'channel.active_spatial_resolution.geometric_coefficients': (
                self.COEFFICIENT_NODES, self._compose_coefficients),
        }
        for field, (nodes, compose) in fields.items():
            path = f'mse.{field}'
            self.specs[path] = IDSEntrySpec(
                stage=RequirementStage.COMPUTED,
                depends_on=[f'mse._{node.lower()}' for node in nodes],
                compose=compose,
                ids_path=path,
            )

    def _static(self, node: str, shot: int, raw_data: dict) -> np.ndarray:
        """
        A geometry node, (n_times, n_channels) on the tree, as one (n_channels,) row.

        Slices EFIT did not write (all NaN) are skipped. Raises if the other rows differ: a
        time-dependent geometry would need one active_spatial_resolution entry per slice, which
        this mapper does not provide. A channel that is NaN on every slice stays NaN.
        """
        values = self._node(node, shot, raw_data)
        if values.ndim != 2:
            raise ValueError(
                f'{self.measurements_node}.{node} of shot {shot} has shape {values.shape}, '
                'expected (n_times, n_channels).'
            )
        written = values[~np.all(np.isnan(values), axis=1)]
        if written.shape[0] == 0:
            raise ValueError(
                f'{self.measurements_node}.{node} of shot {shot} holds the fill value on every slice.'
            )
        if not np.array_equal(written, np.broadcast_to(written[0], written.shape), equal_nan=True):
            raise ValueError(
                f'{self.measurements_node}.{node} of shot {shot} is not the same on every slice '
                f'(shape {values.shape}); the mse mapper assumes a static geometry.'
            )
        return written[0]

    def _compose_time(self, shot: int, raw_data: dict) -> np.ndarray:
        """(n_channels, n_times) MTIME in s, the same for every channel."""
        time = self._node('MTIME', shot, raw_data) * self.MTIME_TO_SECONDS
        n_channels = self._node('TANGAM', shot, raw_data).shape[1]
        return np.broadcast_to(time, (n_channels, time.size)).copy()

    def _compose_angle(self, shot: int, raw_data: dict) -> np.ndarray:
        """(n_channels, n_times) gamma = arctan(TANGAM) [rad]."""
        return np.arctan(self._node('TANGAM', shot, raw_data)).T

    def _compose_angle_error(self, shot: int, raw_data: dict) -> np.ndarray:
        """(n_channels, n_times) uncertainty of gamma [rad], SIGGAM / (1 + TANGAM^2)."""
        tangent = self._node('TANGAM', shot, raw_data)
        return (self._node('SIGGAM', shot, raw_data) / (1 + tangent**2)).T

    def _compose_validity(self, shot: int, raw_data: dict) -> np.ndarray:
        """(n_channels, n_times) 0 where EFIT fitted the sample, -2 where it did not."""
        weight = self._node('FWTGAM', shot, raw_data)
        used = (weight > 0) & (weight < self.MAX_VALID_WEIGHT)
        return np.where(used, self.VALID, self.INVALID).T

    def _compose_resolution_time(self, shot: int, raw_data: dict) -> np.ndarray:
        """(n_channels, 1) first MTIME [s]: the single entry holds the static geometry."""
        n_channels = self._static('RRGAM', shot, raw_data).size
        first_time = self._node('MTIME', shot, raw_data)[0] * self.MTIME_TO_SECONDS
        return np.full((n_channels, 1), first_time)

    def _compose_centre_r(self, shot: int, raw_data: dict) -> np.ndarray:
        """(n_channels, 1) RRGAM [m]."""
        return self._static('RRGAM', shot, raw_data)[:, None]

    def _compose_centre_z(self, shot: int, raw_data: dict) -> np.ndarray:
        """(n_channels, 1) ZZGAM [m]."""
        return self._static('ZZGAM', shot, raw_data)[:, None]

    def _compose_coefficients(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        (n_channels, 1, 9) A1GAM..A6GAM in the order of the IMAS DD: numerator B_Z, B_R, B_phi,
        E_R; denominator B_Z, B_R, B_phi, E_R, E_Z.

        The numerator has no B_R and B_phi term in eq. 2, hence zero. The denominator E_R
        coefficient A7 is not stored by EFIT and is NaN, so that it cannot be used by mistake.
        """
        a1, a2, a3, a4, a5, a6 = (
            self._static(node, shot, raw_data) for node in self.COEFFICIENT_NODES
        )
        zero = np.zeros_like(a1)
        a7 = np.full_like(a1, np.nan)
        return np.stack([a1, zero, zero, a5, a4, a3, a2, a7, a6], axis=-1)[:, None, :]
