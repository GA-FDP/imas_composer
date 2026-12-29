"""
Charge Exchange IDS Mapping for DIII-D

Maps DIII-D CER (Charge Exchange Recombination) diagnostic data to the
IMAS charge_exchange IDS.

See OMAS: omas/machine_mappings/d3d.py::charge_exchange_data

MDSplus tree: IONS
Subsystems: TANGENTIAL, VERTICAL
Analysis type: CERQUICK (default, configurable)

Channel discovery: getnci("CER.{analysis_type}.{sub}.CHANNEL*:TIME","LENGTH") is
fetched per subsystem; channels with LENGTH > 0 are active and fetched individually.
"""

from typing import Dict, List, Optional, Tuple
import re
import numpy as np
import awkward as ak
from scipy.constants import speed_of_light

from ..core import RequirementStage, Requirement, IDSEntrySpec
from .base import IDSMapper


# Element symbol -> (nuclear charge, mass number) for every species CERFIT can fit.
# D is kept separate from H so that the mass number stays 2.
CER_ELEMENTS = {
    'D': (1, 2.0),
    'He': (2, 4.0),
    'Li': (3, 7.0),
    'B': (5, 11.0),
    'C': (6, 12.0),
    'N': (7, 14.0),
    'O': (8, 16.0),
    'F': (9, 19.0),
    'Ne': (10, 20.0),
    'Al': (13, 27.0),
    'Si': (14, 28.0),
    'Ar': (18, 40.0),
    'Ca': (20, 40.0),
    'Kr': (36, 84.0),
}

ROMAN_DIGITS = {'I': 1, 'V': 5, 'X': 10}

# '<element><charge state in Roman numerals><upper-lower transition>', e.g. 'C VI 8-7'.
# Spaces are optional and the transition levels may carry orbital letters ('C IV 6h-7i').
LINEID_PATTERN = re.compile('([A-Z][a-z]*) *([A-Z]*) *([0-9]*[a-z]*-[0-9]*[a-z]*)')


def _roman_to_int(roman: str) -> int:
    total = 0
    highest = 0
    for char in reversed(roman):
        value = ROMAN_DIGITS[char]
        total += value if value >= highest else -value
        highest = max(highest, value)
    return total


def _parse_lineid(lineid, sub: str, ch: int) -> Dict:
    """Parse a CER LINEID string into the IMAS ion identity fields.

    Charge exchange measures the ion in the charge state it held *before* capturing the
    beam electron, so the Roman numeral of the observed line is the ion charge: 'C VI 8-7'
    is emitted by C5+ but reports the C6+ population, giving z_ion = 6. z_n stays the
    nuclear charge of the element, so it is 6 for every carbon line including 'C IV'
    (z_ion = 4). Do not collapse the two.

    Raises:
        ValueError: LINEID is missing, or the element/charge state is not recognised.
    """
    if lineid is None:
        raise ValueError(f'{sub} channel {ch:02d}: LINEID is missing')
    if isinstance(lineid, np.ndarray):
        lineid = lineid.item()
    if isinstance(lineid, bytes):
        lineid = lineid.decode()
    match = LINEID_PATTERN.search(lineid)
    element = match.group(1) if match else ''
    roman = match.group(2) if match else ''
    if element not in CER_ELEMENTS or not roman or not set(roman) <= set(ROMAN_DIGITS):
        raise ValueError(f'{sub} channel {ch:02d}: cannot parse LINEID {lineid!r}')
    z_n, a = CER_ELEMENTS[element]
    z_ion = _roman_to_int(roman)
    symbol = 'H' if element == 'D' else element
    return {'label': f'{round(a)}{symbol}{z_ion}',
            'a': a,
            'z_ion': float(z_ion),
            'z_n': float(z_n)}


class ChargeExchangeMapper(IDSMapper):
    """Maps DIII-D CER data to IMAS charge_exchange IDS."""

    DOCS_PATH = "charge_exchange.yaml"
    CONFIG_PATH = "charge_exchange.yaml"

    def __init__(self, analysis_type: str = 'CERAUTO', **kwargs):
        """
        Initialize charge exchange mapper.

        Args:
            analysis_type: CER analysis quality level ('CERAUTO', 'CERQUICK', 'CERFIT')
        """
        self.analysis_type = analysis_type
        super().__init__()
        # Load subsystem config from YAML
        self.SUBSYSTEMS = self._load_config().get('subsystems', ['TANGENTIAL', 'VERTICAL'])
        self._build_specs()

    # -------------------------------------------------------------------------
    # MDSplus path helpers
    # -------------------------------------------------------------------------

    def _cer_path(self, sub: str, ch: int, node: str) -> str:
        """Full MDSplus path for a CER channel node."""
        return f'\\IONS::TOP.CER.{self.analysis_type}.{sub}.CHANNEL{ch:02d}.{node}'

    def _cer_time_path(self, sub: str, ch: int, node: str) -> str:
        """MDSplus dim_of expression for CER channel node time (returns milliseconds)."""
        return f'dim_of({self._cer_path(sub, ch, node)}, 0)'

    def _lineid_path(self, sub: str, ch: int) -> str:
        """MDSplus path for a channel's spectral line identification, e.g. 'C VI 8-7'.

        Lives in the CALIBRATION subtree, which is analysis-type independent.
        """
        return self._calibration_path(sub, ch, 'LINEID')

    def _calibration_path(self, sub: str, ch: int, leaf: str) -> str:
        """MDSplus path of one CALIBRATION leaf of a channel; independent of the analysis type."""
        return f'\\IONS::TOP.CER.CALIBRATION.{sub}.CHANNEL{ch:02d}:{leaf}'

    def _zeff_path(self) -> str:
        """MDSplus path for bulk ZEFF data — flattened array covering all channels."""
        return f'\\IONS::TOP.IMPDENS.{self.analysis_type}.ZEFF'
    
    def _zeff_time_path(self) -> str:
        """MDSplus dim_of for ZEFF time axis (milliseconds)."""
        return f'dim_of({self._zeff_path()}, 0)'

    def _concen_path(self) -> str:
        """MDSplus path for bulk CONCEN (ion fraction) data — flattened array covering all channels."""
        return f'\\IONS::TOP.IMPDENS.{self.analysis_type}.CONCEN'

    def _concen_time_path(self) -> str:
        """MDSplus dim_of for CONCEN time axis (milliseconds)."""
        return f'dim_of({self._concen_path()}, 0)'

    def _concen_err_path(self) -> str:
        """MDSplus path for bulk CONCEN_ERR (ion fraction uncertainty) — flattened array covering all channels."""
        return f'\\IONS::TOP.IMPDENS.{self.analysis_type}.ERR_CONCEN'

    def _impdens_path(self) -> str:
        """MDSplus path for bulk IMPDENS (ion density) data — flattened array covering all channels."""
        return f'\\IONS::TOP.IMPDENS.{self.analysis_type}.IMPDENS'

    def _impdens_time_path(self) -> str:
        """MDSplus dim_of for IMPDENS time axis (milliseconds)."""
        return f'dim_of({self._impdens_path()}, 0)'

    def _impdens_err_path(self) -> str:
        """MDSplus path for bulk ERR_IMPDENS (ion density uncertainty) — flattened array covering all channels."""
        return f'\\IONS::TOP.IMPDENS.{self.analysis_type}.ERR_IMPDENS'

    def _impdens_indices_path(self) -> str:
        """MDSplus path for INDECIES — maps bulk array columns to CER channel numbers."""
        return f'\\IONS::TOP.IMPDENS.{self.analysis_type}.INDECIES'

    def _get_active_path(self, sub: str) -> str:
        """MDSplus path returning TIME node LENGTH for each channel in a subsystem."""
        return f'getnci("CER.{self.analysis_type}.{sub}.CHANNEL*:TIME","LENGTH")'

    # -------------------------------------------------------------------------
    # Requirement building
    # -------------------------------------------------------------------------

    def _make_derive_fn(self, path_fn, channel_getter=None):
        """Create a derive_requirements function for a per-channel path function.

        Called by the resolver after the getnci active-channel data is available.
        Returns Requirements only for channels where LENGTH > 0.

        Args:
            path_fn: callable(sub, ch) -> mds_path string
            channel_getter: callable(shot, raw_data) -> List[Tuple[str, int]],
                defaults to _get_active_channels
        """
        if channel_getter is None:
            channel_getter = self._get_active_channels
        def derive(shot: int, raw_data: dict) -> List[Requirement]:
            return [Requirement(path_fn(sub, ch), shot, 'IONS')
                    for sub, ch in channel_getter(shot, raw_data)]
        return derive

    def _build_specs(self):
        """Build all IDS entry specifications."""

        # ---- Phase 1 DIRECT specs: getnci TIME LENGTH arrays ----
        # Fetched first; LENGTH > 0 identifies which channels have data.
        _active_deps = [
            "charge_exchange._tangential_active",
            "charge_exchange._vertical_active",
        ]

        # ---- Phase 2 DERIVED specs: per-channel CER data for active channels only ----
        self.specs["charge_exchange._position_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'TIME')),
            ids_path="charge_exchange._position_time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._position_r"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'R')),
            ids_path="charge_exchange._position_r",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._position_z"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'Z')),
            ids_path="charge_exchange._position_z",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._position_phi"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'VIEW_PHI')),
            ids_path="charge_exchange._position_phi",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._t_i_data"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'TEMP')),
            ids_path="charge_exchange._t_i_data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._t_i_error"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'TEMP_ERR')),
            ids_path="charge_exchange._t_i_error",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._t_i_error_statistical"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'TEMP_ERR_PS')),
            ids_path="charge_exchange._t_i_error_statistical",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._t_i_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_time_path(s, c, 'TEMP')),
            ids_path="charge_exchange._t_i_time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._rotation_data"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'ROT')),
            ids_path="charge_exchange._rotation_data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._rotation_error"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'ROT_ERR')),
            ids_path="charge_exchange._rotation_error",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._rotation_error_statistical"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'ROT_ERR_PS')),
            ids_path="charge_exchange._rotation_error_statistical",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._rotation_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_time_path(s, c, 'ROT')),
            ids_path="charge_exchange._rotation_time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._velocity_tor_data"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'ROTC'),
                                                     self._get_tangential_channels),
            ids_path="charge_exchange._velocity_tor_data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._velocity_tor_error"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'ROT_ERR'),
                                                     self._get_tangential_channels),
            ids_path="charge_exchange._velocity_tor_error",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._velocity_tor_error_statistical"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'ROT_ERR_PS'),
                                                     self._get_tangential_channels),
            ids_path="charge_exchange._velocity_tor_error_statistical",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._velocity_tor_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_time_path(s, c, 'ROTC'),
                                                     self._get_tangential_channels),
            ids_path="charge_exchange._velocity_tor_time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._lens_r"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._calibration_path(s, c, 'LENS_R')),
            ids_path="charge_exchange._lens_r",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._lens_z"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._calibration_path(s, c, 'LENS_Z')),
            ids_path="charge_exchange._lens_z",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._lens_phi"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._calibration_path(s, c, 'LENS_PHI')),
            ids_path="charge_exchange._lens_phi",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._wavelength"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._calibration_path(s, c, 'WAVELENGTH')),
            ids_path="charge_exchange._wavelength",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._lineid"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(self._lineid_path),
            ids_path="charge_exchange._lineid",
            docs_file=self.DOCS_PATH
        )

        # Bulk IMPDENS data: ZEFF and CONCEN (ion fraction) are flattened arrays
        # covering all channels. INDECIES maps array columns to CER channel numbers.
        # ARRAY_ORDER from CALIBRATION describes the subsystem/channel ordering.

        self.specs["charge_exchange._zeff"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(self._zeff_path(), 0, 'IONS')],
            ids_path="charge_exchange._zeff",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._zeff_time"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(self._zeff_time_path(), 0, 'IONS')],
            ids_path="charge_exchange._zeff_time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._concen"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(self._concen_path(), 0, 'IONS')],
            ids_path="charge_exchange._concen",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._concen_time"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(self._concen_time_path(), 0, 'IONS')],
            ids_path="charge_exchange._concen_time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._concen_err"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(self._concen_err_path(), 0, 'IONS')],
            ids_path="charge_exchange._concen_err",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._impdens"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(self._impdens_path(), 0, 'IONS')],
            ids_path="charge_exchange._impdens",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._impdens_time"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(self._impdens_time_path(), 0, 'IONS')],
            ids_path="charge_exchange._impdens_time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._impdens_err"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(self._impdens_err_path(), 0, 'IONS')],
            ids_path="charge_exchange._impdens_err",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._impdens_indices"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(self._impdens_indices_path(), 0, 'IONS')],
            ids_path="charge_exchange._impdens_indices",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._array_order"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement('\\IONS::TOP.CER.CALIBRATION.ARRAY_ORDER', 0, 'IONS')],
            ids_path="charge_exchange._array_order",
            docs_file=self.DOCS_PATH
        )

        # get_active_channels DIRECT specs: TIME node LENGTH array, one entry per channel node.
        # LENGTH > 0 means the channel has data for this analysis type.
        # These drive _get_active_channels and must appear in depends_on of every channel spec.
        self.specs["charge_exchange._tangential_active"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(self._get_active_path('TANGENTIAL'), 0, 'IONS')],
            ids_path="charge_exchange._tangential_active",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._vertical_active"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(self._get_active_path('VERTICAL'), 0, 'IONS')],
            ids_path="charge_exchange._vertical_active",
            docs_file=self.DOCS_PATH
        )

        # ---- Public COMPUTED specs ----
        self.specs["charge_exchange.channel.identifier"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps,
            compose=self._compose_identifier,
            ids_path="charge_exchange.channel.identifier",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.name"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps,
            compose=self._compose_name,
            ids_path="charge_exchange.channel.name",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.position.r.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["charge_exchange._position_r"],
            compose=self._compose_position_r_data,
            ids_path="charge_exchange.channel.position.r.data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.position.r.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["charge_exchange._position_time"],
            compose=self._compose_position_time,
            ids_path="charge_exchange.channel.position.r.time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.position.z.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["charge_exchange._position_z"],
            compose=self._compose_position_z_data,
            ids_path="charge_exchange.channel.position.z.data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.position.z.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["charge_exchange._position_time"],
            compose=self._compose_position_time,
            ids_path="charge_exchange.channel.position.z.time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.position.phi.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["charge_exchange._position_phi"],
            compose=self._compose_position_phi_data,
            ids_path="charge_exchange.channel.position.phi.data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.position.phi.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["charge_exchange._position_time"],
            compose=self._compose_position_time,
            ids_path="charge_exchange.channel.position.phi.time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.aperture.centre.r"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._lens_r"],
            compose=self._compose_aperture_centre_r,
            ids_path="charge_exchange.channel.aperture.centre.r",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.aperture.centre.z"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._lens_z"],
            compose=self._compose_aperture_centre_z,
            ids_path="charge_exchange.channel.aperture.centre.z",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.aperture.centre.phi"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._lens_phi"],
            compose=self._compose_aperture_centre_phi,
            ids_path="charge_exchange.channel.aperture.centre.phi",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.spectrum.processed_line.wavelength_central"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._wavelength"],
            compose=self._compose_processed_line_wavelength_central,
            ids_path="charge_exchange.channel.spectrum.processed_line.wavelength_central",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.spectrum.processed_line.shift.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._rotation_data",
                                       "charge_exchange._wavelength"],
            compose=self._compose_processed_line_shift_data,
            ids_path="charge_exchange.channel.spectrum.processed_line.shift.data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.spectrum.processed_line.shift.error"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._rotation_error",
                                       "charge_exchange._rotation_error_statistical",
                                       "charge_exchange._wavelength"],
            compose=self._compose_processed_line_shift_error,
            ids_path="charge_exchange.channel.spectrum.processed_line.shift.error",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.spectrum.processed_line.shift.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._rotation_error",
                                       "charge_exchange._wavelength"],
            compose=self._compose_processed_line_shift_data_error_upper,
            ids_path="charge_exchange.channel.spectrum.processed_line.shift.data_error_upper",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.spectrum.processed_line.shift.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._rotation_time"],
            compose=self._compose_processed_line_shift_time,
            ids_path="charge_exchange.channel.spectrum.processed_line.shift.time",
            docs_file=self.DOCS_PATH
        )

        _impdens_deps = [
            "charge_exchange._impdens_indices",
            "charge_exchange._array_order",
        ]

        self.specs["charge_exchange.channel.zeff.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._zeff"] + _impdens_deps,
            compose=self._compose_zeff_data,
            ids_path="charge_exchange.channel.zeff.data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.zeff.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._zeff_time"] + _impdens_deps,
            compose=self._compose_zeff_time,
            ids_path="charge_exchange.channel.zeff.time",
            docs_file=self.DOCS_PATH
        )

        # Ion identity, parsed per channel from the CALIBRATION LINEID string.
        _lineid_deps = _active_deps + ["charge_exchange._lineid"]

        self.specs["charge_exchange.channel.ion.label"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_lineid_deps,
            compose=self._compose_ion_label,
            ids_path="charge_exchange.channel.ion.label",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.a"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_lineid_deps,
            compose=self._compose_ion_a,
            ids_path="charge_exchange.channel.ion.a",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.z_ion"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_lineid_deps,
            compose=self._compose_ion_z_ion,
            ids_path="charge_exchange.channel.ion.z_ion",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.z_n"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_lineid_deps,
            compose=self._compose_ion_z_n,
            ids_path="charge_exchange.channel.ion.z_n",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.n_i_over_n_e.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._concen"] + _impdens_deps,
            compose=self._compose_n_i_over_n_e_data,
            ids_path="charge_exchange.channel.ion.n_i_over_n_e.data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.n_i_over_n_e.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._concen_time"] + _impdens_deps,
            compose=self._compose_n_i_over_n_e_time,
            ids_path="charge_exchange.channel.ion.n_i_over_n_e.time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.n_i_over_n_e.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._concen_err"] + _impdens_deps,
            compose=self._compose_n_i_over_n_e_error,
            ids_path="charge_exchange.channel.ion.n_i_over_n_e.data_error_upper",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.n_i.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._impdens"] + _impdens_deps,
            compose=self._compose_n_i_data,
            ids_path="charge_exchange.channel.ion.n_i.data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.n_i.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._impdens_time"] + _impdens_deps,
            compose=self._compose_n_i_time,
            ids_path="charge_exchange.channel.ion.n_i.time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.n_i.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._impdens_err"] + _impdens_deps,
            compose=self._compose_n_i_error,
            ids_path="charge_exchange.channel.ion.n_i.data_error_upper",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.t_i.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["charge_exchange._t_i_data"],
            compose=self._compose_t_i_data,
            ids_path="charge_exchange.channel.ion.t_i.data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.t_i.error"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["charge_exchange._t_i_error", "charge_exchange._t_i_error_statistical"],
            compose=self._compose_t_i_error,
            ids_path="charge_exchange.channel.ion.t_i.error",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.t_i.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["charge_exchange._t_i_error", "charge_exchange._t_i_error_statistical"],
            compose=self._compose_t_i_data_error_upper,
            ids_path="charge_exchange.channel.ion.t_i.data_error_upper",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.t_i.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["charge_exchange._t_i_time"],
            compose=self._compose_t_i_time,
            ids_path="charge_exchange.channel.ion.t_i.time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.velocity_tor.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._velocity_tor_data"],
            compose=self._compose_velocity_tor_data,
            ids_path="charge_exchange.channel.ion.velocity_tor.data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.velocity_tor.error"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._velocity_tor_data",
                                       "charge_exchange._velocity_tor_error",
                                       "charge_exchange._velocity_tor_error_statistical"],
            compose=self._compose_velocity_tor_error,
            ids_path="charge_exchange.channel.ion.velocity_tor.error",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.velocity_tor.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._velocity_tor_data",
                                       "charge_exchange._velocity_tor_error"],
            compose=self._compose_velocity_tor_data_error_upper,
            ids_path="charge_exchange.channel.ion.velocity_tor.data_error_upper",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.velocity_tor.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._velocity_tor_time"],
            compose=self._compose_velocity_tor_time,
            ids_path="charge_exchange.channel.ion.velocity_tor.time",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._tangential_installed"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[
                Requirement(
                    'getnci("CER.CALIBRATION.TANGENTIAL.CHANNEL*:BEAMGEOMETRY","LENGTH")',
                    0, 'IONS'
                )
            ],
            ids_path="charge_exchange._tangential_installed",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._vertical_installed"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[
                Requirement(
                    'getnci("CER.CALIBRATION.VERTICAL.CHANNEL*:BEAMGEOMETRY","LENGTH")',
                    0, 'IONS'
                )
            ],
            ids_path="charge_exchange._vertical_installed",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.code.parameters.total_installed_channels"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[
                "charge_exchange._tangential_installed",
                "charge_exchange._vertical_installed",
            ],
            compose=self._compose_total_installed_channels,
            ids_path="charge_exchange.code.parameters.total_installed_channels",
            docs_file=self.DOCS_PATH
        )

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    def _get_active_by_node(self, shot: int, raw_data: dict, path_fn) -> List[Tuple[str, int]]:
        """Return (sub, ch) pairs for channels where getnci LENGTH > 0.

        Uses getnci LENGTH arrays: index i corresponds to channel i+1.

        Args:
            path_fn: callable(sub) -> getnci mds_path string
        """
        active = []
        for sub in self.SUBSYSTEMS:
            lengths = self._lookup(raw_data, shot, path_fn(sub))
            if lengths is None:
                continue
            for i, length in enumerate(np.atleast_1d(lengths)):
                if length > 0:
                    active.append((sub, i + 1))
        return active

    def _get_active_channels(self, shot: int, raw_data: dict) -> List[Tuple[str, int]]:
        """Return (sub, ch) pairs for channels that have TIME data."""
        return self._get_active_by_node(shot, raw_data, self._get_active_path)

    def _get_tangential_channels(self, shot: int, raw_data: dict) -> List[Tuple[str, int]]:
        """Return the active TANGENTIAL channels; ROTC is empty for the VERTICAL ones."""
        return [(sub, ch) for sub, ch in self._get_active_channels(shot, raw_data) if sub == 'TANGENTIAL']

    def _get_calibration_values(self, shot: int, raw_data: dict, leaf: str) -> np.ndarray:
        """Return one scalar CALIBRATION leaf for each active channel.

        Raises:
            ValueError: an active channel has no such leaf.
        """
        result = []
        for sub, ch in self._get_active_channels(shot, raw_data):
            val = self._lookup(raw_data, shot, self._calibration_path(sub, ch, leaf))
            if val is None:
                raise ValueError(f'{sub} channel {ch:02d}: {leaf} is missing')
            result.append(np.asarray(val).item())
        return np.array(result)

    def _get_rotation(self, shot: int, raw_data: dict, node: str) -> List[np.ndarray]:
        """Return a rotation node (km/s in the tree) in m/s for each active channel, empty where it is missing."""
        result = []
        for sub, ch in self._get_active_channels(shot, raw_data):
            val = self._lookup(raw_data, shot, self._cer_path(sub, ch, node))
            result.append(np.atleast_1d(val).astype(float) * 1000.0 if val is not None else np.array([]))
        return result

    def _get_rotation_time(self, shot: int, raw_data: dict, node: str) -> List[np.ndarray]:
        """Return the time base of a rotation node in seconds for each active channel, empty where it is missing."""
        result = []
        for sub, ch in self._get_active_channels(shot, raw_data):
            val = self._lookup(raw_data, shot, self._cer_time_path(sub, ch, node))
            result.append(np.atleast_1d(val).astype(float) / 1000.0 if val is not None else np.array([]))
        return result

    def _get_rotation_total_error(self, shot: int, raw_data: dict) -> List[np.ndarray]:
        """Return the total uncertainty of ROT (ROT_ERR) in m/s for each active channel, inf where not positive."""
        result = self._get_rotation(shot, raw_data, 'ROT_ERR')
        for total in result:
            total[total <= 0] = np.inf
        return result

    def _get_rotation_error(self, shot: int, raw_data: dict) -> List[np.ndarray]:
        """Return the uncertainty of ROT in m/s for each active channel, shape (2, n_time).

        Element 0: statistical uncertainty (ROT_ERR_PS); on newer shots the tree value also holds
                   the small uncertainty of the wavelength fiducial
        Element 1: systematic uncertainty, sqrt(ROT_ERR**2 - ROT_ERR_PS**2), since ROT_ERR is the total

        A non-positive statistical or total uncertainty is unphysical and masked to inf. A zero
        systematic part is valid: some shots store ROT_ERR equal to ROT_ERR_PS.

        Raises:
            ValueError: a channel has ROT_ERR but no ROT_ERR_PS (older shots), or ROT_ERR is the smaller one.
        """
        result = []
        for (sub, ch), stat, total in zip(self._get_active_channels(shot, raw_data),
                                          self._get_rotation(shot, raw_data, 'ROT_ERR_PS'),
                                          self._get_rotation_total_error(shot, raw_data)):
            if len(stat) != len(total) or np.any(total < stat):
                raise ValueError(f'{sub} channel {ch:02d}: ROT_ERR_PS is missing or larger than ROT_ERR')
            sys = np.sqrt(total**2 - np.maximum(stat, 0.0)**2)
            stat[stat <= 0] = np.inf
            result.append(np.stack([stat, sys]))
        return result

    def _to_line_shift(self, shot: int, raw_data: dict, rotation: List[np.ndarray]) -> List[np.ndarray]:
        """Convert ROT or its errors in m/s to a wavelength shift in m for each active channel.

        The CER analysis obtains them from the fitted line position with the non-relativistic
        Doppler formula; this undoes that conversion.
        """
        wavelength = self._get_calibration_values(shot, raw_data, 'WAVELENGTH') * 1.e-10
        return [rot * (lam / speed_of_light) for rot, lam in zip(rotation, wavelength)]

    def _match_rotc(self, shot: int, raw_data: dict, errors: List[np.ndarray]) -> List[np.ndarray]:
        """Return the errors of ROT for the channels with ROTC, and empty ones for the channels without.

        Raises:
            ValueError: a channel has ROTC but no errors of the same length.
        """
        result = []
        for (sub, ch), rotc, error in zip(self._get_active_channels(shot, raw_data),
                                          self._get_rotation(shot, raw_data, 'ROTC'), errors):
            if len(rotc) and error.shape[-1] != len(rotc):
                raise ValueError(f'{sub} channel {ch:02d}: {len(rotc)} ROTC but {error.shape[-1]} ROT_ERR samples')
            result.append(error[..., :len(rotc)])
        return result

    def _get_array_order(self, shot: int, raw_data: dict) -> List[str]:
        """Return the names of CER systems/channels in the order stored."""
        array_order = self._lookup(raw_data, shot, '\\IONS::TOP.CER.CALIBRATION.ARRAY_ORDER')
        return [a.decode().strip() for a in array_order]

    def _get_ion_species(self, shot: int, raw_data: dict) -> List[Dict]:
        """Return the ion identity parsed from LINEID for each active channel."""
        return [_parse_lineid(self._lookup(raw_data, shot, self._lineid_path(sub, ch)), sub, ch)
                for sub, ch in self._get_active_channels(shot, raw_data)]

    def _lookup(self, raw_data: dict, shot: int, mds_path: str) -> Optional[np.ndarray]:
        """Look up a value in raw_data by MDS path.

        Returns None if the key is missing or the value is an Exception.
        """
        key = Requirement(mds_path, shot, 'IONS').as_key()
        val = raw_data.get(key)
        if val is None or isinstance(val, Exception):
            return None
        return val

    # -------------------------------------------------------------------------
    # Compose functions
    # -------------------------------------------------------------------------

    def _compose_identifier(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose channel identifiers: '{sub[0]}{ch:02d}' (e.g., 'T01', 'V05').

        Matches OMAS: ch['identifier'] = '{}{:02d}'.format(sub[0], channel)
        """
        active = self._get_active_channels(shot, raw_data)
        return np.array([f'{sub[0]}{ch:02d}' for sub, ch in active])

    def _compose_name(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose channel names: 'impCER_{sub}{ch:02d}' (e.g., 'impCER_TANGENTIAL01').

        Matches OMAS: ch['name'] = 'impCER_{}{:02d}'.format(sub, channel)
        """
        active = self._get_active_channels(shot, raw_data)
        return np.array([f'impCER_{sub}{ch:02d}' for sub, ch in active])

    def _compose_ion_label(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose ion labels per channel, e.g. '12C6' for a channel fitting 'C VI 8-7'."""
        return np.array([s['label'] for s in self._get_ion_species(shot, raw_data)])[:, None]

    def _compose_ion_a(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose ion mass per channel (amu)."""
        return np.array([s['a'] for s in self._get_ion_species(shot, raw_data)])[:, None]

    def _compose_ion_z_ion(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose measured ion charge per channel (the LINEID Roman numeral)."""
        return np.array([s['z_ion'] for s in self._get_ion_species(shot, raw_data)])[:, None]

    def _compose_ion_z_n(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose nuclear charge per channel — the element, not the charge state."""
        return np.array([s['z_n'] for s in self._get_ion_species(shot, raw_data)])[:, None]

    def _compose_position_time(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose position time arrays (TIME / 1000, in seconds).

        Used for position.r.time, position.z.time, position.phi.time.
        Matches OMAS: chpos['time'] = postime  (postime = data[TIME] / 1000.0)
        """
        active = self._get_active_channels(shot, raw_data)
        result = []
        for sub, ch in active:
            val = self._lookup(raw_data, shot, self._cer_path(sub, ch, 'TIME'))
            result.append(np.atleast_1d(val) / 1000.0)
        return ak.Array(result)

    def _compose_position_r_data(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose position R values (scalar per channel, in meters).

        Matches OMAS: chpos['data'] = posdat  (posdat = data[R], scalar)
        """
        active = self._get_active_channels(shot, raw_data)
        result = []
        for sub, ch in active:
            val = self._lookup(raw_data, shot, self._cer_path(sub, ch, 'R'))
            result.append([] if val is None else np.atleast_1d(val))
        return ak.Array(result)

    def _compose_position_z_data(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose position Z values (scalar per channel, in meters).

        Matches OMAS: chpos['data'] = posdat  (posdat = data[Z], scalar)
        """
        active = self._get_active_channels(shot, raw_data)
        result = []
        for sub, ch in active:
            val = self._lookup(raw_data, shot, self._cer_path(sub, ch, 'Z'))
            result.append([] if val is None else np.atleast_1d(val))
        return ak.Array(result)

    def _compose_position_phi_data(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose position phi values (scalar per channel, in radians, COCOS 11).

        Matches OMAS: chpos['data'] = posdat * -np.pi / 180.0
        (VIEW_PHI in degrees → radians with sign convention)
        """
        active = self._get_active_channels(shot, raw_data)
        result = []
        for sub, ch in active:
            val = self._lookup(raw_data, shot, self._cer_path(sub, ch, 'VIEW_PHI'))
            result.append(np.atleast_1d(val) * -np.pi / 180.0)
        return ak.Array(result)

    def _compose_aperture_centre_r(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose the lens major radius per channel (in meters)."""
        return self._get_calibration_values(shot, raw_data, 'LENS_R')

    def _compose_aperture_centre_z(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose the lens height per channel (in meters)."""
        return self._get_calibration_values(shot, raw_data, 'LENS_Z')

    def _compose_aperture_centre_phi(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose the lens toroidal angle per channel (in radians, COCOS 11).

        LENS_PHI is in degrees with the sign of VIEW_PHI, so it is converted as position.phi is.
        """
        return self._get_calibration_values(shot, raw_data, 'LENS_PHI') * -np.pi / 180.0

    def _compose_processed_line_wavelength_central(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose the unshifted wavelength of the fitted line per channel (Angstrom in the tree, in meters)."""
        return self._get_calibration_values(shot, raw_data, 'WAVELENGTH')[:, None, None] * 1.e-10

    def _compose_processed_line_shift_data(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose the shift of the fitted line from wavelength_central per channel (in m), from ROT.

        Positive for a red shift, i.e. for motion from aperture.centre towards position. It is the
        measured shift without corrections: besides the ion velocity along the line of sight it
        contains the apparent velocity from the energy dependence of the charge exchange cross-section.
        """
        rotation = self._get_rotation(shot, raw_data, 'ROT')
        return ak.Array(self._to_line_shift(shot, raw_data, rotation))[:, None, None, ...]

    def _compose_processed_line_shift_error(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose line shift errors per channel (in m), shape (2, n_time) per channel.

        Elements are [statistical, systematic], see _get_rotation_error.
        """
        error = self._get_rotation_error(shot, raw_data)
        return ak.Array(self._to_line_shift(shot, raw_data, error))[:, None, None, ...]

    def _compose_processed_line_shift_data_error_upper(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose the total line shift uncertainty per channel (ROT_ERR, in m)."""
        error = self._get_rotation_total_error(shot, raw_data)
        return ak.Array(self._to_line_shift(shot, raw_data, error))[:, None, None, ...]

    def _compose_processed_line_shift_time(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose line shift time arrays per channel (in seconds)."""
        return ak.Array(self._get_rotation_time(shot, raw_data, 'ROT'))[:, None, None, ...]

    def _compose_t_i_data(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose ion temperature time series per channel (in eV).

        Matches OMAS: ch['ion.:.t_i.data'] = unumpy.uarray(TEMP, TEMP_ERR) → .n (nominal)
        """
        active = self._get_active_channels(shot, raw_data)
        result = []
        for sub, ch in active:
            val = self._lookup(raw_data, shot, self._cer_path(sub, ch, 'TEMP'))
            result.append(np.atleast_1d(val) if val is not None else np.array([]))
        return ak.Array(result)[:, None, ...]

    def _t_i_error_components(self, shot: int, raw_data: dict) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return the unmasked (statistical, systematic) TEMP error arrays per active channel.

        Copies so that masking by the callers cannot write back into the fetched raw data.
        """
        active = self._get_active_channels(shot, raw_data)
        result = []
        for sub, ch in active:
            stat = self._lookup(raw_data, shot, self._cer_path(sub, ch, 'TEMP_ERR_PS'))
            sys = self._lookup(raw_data, shot, self._cer_path(sub, ch, 'TEMP_ERR'))
            stat_arr = np.atleast_1d(stat).copy() if stat is not None else np.array([])
            sys_arr = np.atleast_1d(sys).copy() if sys is not None else np.array([])
            result.append((stat_arr, sys_arr))
        return result

    def _compose_t_i_error(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose ion temperature errors per channel (in eV), shape (2, n_time) per channel.

        Element 0: statistical uncertainty (TEMP_ERR_PS)
        Element 1: systematic uncertainty (TEMP_ERR)

        A non-positive uncertainty is unphysical and would divide by zero downstream, so
        each component is masked to inf on its own to carry no weight.
        """
        result = []
        for stat_arr, sys_arr in self._t_i_error_components(shot, raw_data):
            stat_arr[stat_arr <= 0] = np.inf
            sys_arr[sys_arr <= 0] = np.inf
            result.append(np.stack([stat_arr, sys_arr]))
        return ak.Array(result)[:, None,...]

    def _compose_t_i_data_error_upper(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose total ion temperature uncertainty per channel (sum of statistical and systematic, in eV).

        Masks the sum rather than reusing the per-component masking of t_i.error: a
        vanishing statistical uncertainty is tolerable as long as the systematic one is
        finite, and only a non-positive total leaves the measurement unusable.
        """
        result = []
        for stat_arr, sys_arr in self._t_i_error_components(shot, raw_data):
            total = stat_arr + sys_arr
            total[total <= 0] = np.inf
            result.append(total)
        return ak.Array(result)[:, None,...]

    def _compose_t_i_time(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose ion temperature time arrays per channel (in seconds).

        Matches OMAS: ch['ion.:.t_i.time'] = dim_of(TEMP, 0)/1000
        """
        active = self._get_active_channels(shot, raw_data)
        result = []
        for sub, ch in active:
            val = self._lookup(raw_data, shot, self._cer_time_path(sub, ch, 'TEMP'))
            result.append(np.atleast_1d(val).astype(float) / 1000.0 if val is not None else np.array([]))
        return ak.Array(result)[:, None,...]

    def _compose_velocity_tor_data(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose the toroidal ion velocity per channel (ROTC, in m/s).

        ROTC is the corrected toroidal velocity from the CER analysis, not ROT (the velocity along the
        line of sight) divided by the toroidal component of the line of sight. Empty for the vertical
        channels and for the tangential ones without ROTC.
        """
        return ak.Array(self._get_rotation(shot, raw_data, 'ROTC'))[:, None, ...]

    def _compose_velocity_tor_error(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose toroidal ion velocity errors per channel (in m/s), shape (2, n_time) per channel.

        Elements are [statistical, systematic], see _get_rotation_error. The tree has no uncertainty
        for ROTC, so this is the one of ROT. It is not projected on the toroidal direction, which
        would raise it by a few percent, and does not cover the corrections in ROTC.
        """
        return ak.Array(self._match_rotc(shot, raw_data, self._get_rotation_error(shot, raw_data)))[:, None, ...]

    def _compose_velocity_tor_data_error_upper(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose the total toroidal ion velocity uncertainty per channel (ROT_ERR, in m/s).

        This is the uncertainty of ROT, as in velocity_tor.error.
        """
        return ak.Array(self._match_rotc(shot, raw_data, self._get_rotation_total_error(shot, raw_data)))[:, None, ...]

    def _compose_velocity_tor_time(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose toroidal ion velocity time arrays per channel (in seconds)."""
        return ak.Array(self._get_rotation_time(shot, raw_data, 'ROTC'))[:, None, ...]

    def _compose_n_i_over_n_e_data(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose ion fraction time series per channel (dimensionless, 0-1).

        Data source: CONCEN bulk flattened array (all channels), indexed via INDECIES and ARRAY_ORDER.
        Matches OMAS: ch['ion.:.n_i_over_n_e.data'] = CONCEN * 0.01  (percent → fraction)
        """
        active = self._get_active_channels(shot, raw_data)
        concen = self._lookup(raw_data, shot, self._concen_path())
        indices = self._lookup(raw_data, shot, self._impdens_indices_path())
        array_order = self._get_array_order(shot, raw_data)
        result = []
        for sub, ch in active:
            ich = array_order.index(f'{sub[0:4]}{ch}')
            ind = slice(indices[ich],indices[ich+1])
            val = np.atleast_1d(concen[ind])
            result.append(val * 1.e-2 if len(val) > 0 else np.array([])) # remove %
        return ak.Array(result)[:, None,...]

    def _compose_n_i_over_n_e_time(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose ion fraction time arrays per channel (in seconds).

        Data source: dim_of(CONCEN) time axis, indexed via INDECIES and ARRAY_ORDER.
        Matches OMAS: ch['ion.:.n_i_over_n_e.time'] = dim_of(CONCEN, 0)/1000
        """
        active = self._get_active_channels(shot, raw_data)
        concen_time = self._lookup(raw_data, shot, self._concen_time_path())
        indices = self._lookup(raw_data, shot, self._impdens_indices_path())
        array_order = self._get_array_order(shot, raw_data)
        result = []
        for sub, ch in active:
            ich = array_order.index(f'{sub[0:4]}{ch}')
            ind = slice(indices[ich],indices[ich+1])
            val = np.atleast_1d(concen_time[ind]).astype(float) / 1000.0
            result.append(val if len(val) > 0 else np.array([]))
        return ak.Array(result)[:, None,...]

    def _compose_n_i_over_n_e_error(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose ion fraction upper uncertainty per channel (dimensionless, 0-1).

        Data source: ERR_CONCEN bulk flattened array, indexed via INDECIES and ARRAY_ORDER.
        """
        active = self._get_active_channels(shot, raw_data)
        concen_err = self._lookup(raw_data, shot, self._concen_err_path())
        indices = self._lookup(raw_data, shot, self._impdens_indices_path())
        array_order = self._get_array_order(shot, raw_data)
        result = []
        for sub, ch in active:
            ich = array_order.index(f'{sub[0:4]}{ch}')
            ind = slice(indices[ich],indices[ich+1])
            val = np.atleast_1d(concen_err[ind])
            result.append(val * 1.e-2  if len(val) > 0 else np.array([]))
        return ak.Array(result)[:, None,...]

    def _compose_n_i_data(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose ion density time series per channel.

        Data source: IMPDENS bulk flattened array (all channels), indexed via INDECIES and ARRAY_ORDER.
        """
        active = self._get_active_channels(shot, raw_data)
        impdens = self._lookup(raw_data, shot, self._impdens_path())
        indices = self._lookup(raw_data, shot, self._impdens_indices_path())
        array_order = self._get_array_order(shot, raw_data)
        result = []
        for sub, ch in active:
            ich = array_order.index(f'{sub[0:4]}{ch}')
            ind = slice(indices[ich], indices[ich+1])
            val = np.atleast_1d(impdens[ind])
            val[val <= 0] = np.inf
            result.append(val if len(val) > 0 else np.array([]))
        return ak.Array(result)[:, None,...]

    def _compose_n_i_time(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose ion density time arrays per channel (in seconds).

        Data source: dim_of(IMPDENS) time axis, indexed via INDECIES and ARRAY_ORDER.
        """
        active = self._get_active_channels(shot, raw_data)
        impdens_time = self._lookup(raw_data, shot, self._impdens_time_path())
        indices = self._lookup(raw_data, shot, self._impdens_indices_path())
        array_order = self._get_array_order(shot, raw_data)
        result = []
        for sub, ch in active:
            ich = array_order.index(f'{sub[0:4]}{ch}')
            ind = slice(indices[ich], indices[ich+1])
            val = np.atleast_1d(impdens_time[ind]).astype(float) / 1000.0
            result.append(val if len(val) > 0 else np.array([]))
        return ak.Array(result)[:, None,...]

    def _compose_n_i_error(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose ion density upper uncertainty per channel.

        Data source: ERR_IMPDENS bulk flattened array, indexed via INDECIES and ARRAY_ORDER.
        """
        active = self._get_active_channels(shot, raw_data)
        impdens_err = self._lookup(raw_data, shot, self._impdens_err_path())
        indices = self._lookup(raw_data, shot, self._impdens_indices_path())
        array_order = self._get_array_order(shot, raw_data)
        result = []
        for sub, ch in active:
            ich = array_order.index(f'{sub[0:4]}{ch}')
            ind = slice(indices[ich], indices[ich+1])
            val = np.atleast_1d(impdens_err[ind])
            result.append(val if len(val) > 0 else np.array([]))
        return ak.Array(result)[:, None,...]

    def _compose_zeff_data(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose effective charge time series per channel (dimensionless).

        Data source: ZEFF bulk flattened array (all channels), indexed via INDECIES and ARRAY_ORDER.
        Matches OMAS: ch['zeff.data'] = ZEFF
        """
        active = self._get_active_channels(shot, raw_data)
        zeff = self._lookup(raw_data, shot, self._zeff_path())
        indices = self._lookup(raw_data, shot, self._impdens_indices_path())
        array_order = self._get_array_order(shot, raw_data)
        result = []
        for sub, ch in active:
            ich = array_order.index(f'{sub[0:4]}{ch}')
            ind = slice(indices[ich], indices[ich+1])
            val = np.atleast_1d(zeff[ind])
            result.append(val if len(val) > 0 else np.array([]))
        return ak.Array(result)

    def _compose_zeff_time(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose effective charge time arrays per channel (in seconds).

        Data source: dim_of(ZEFF) time axis, indexed via INDECIES and ARRAY_ORDER.
        Matches OMAS: ch['zeff.time'] = dim_of(ZEFF, 0)/1000
        """
        active = self._get_active_channels(shot, raw_data)
        zeff_time = self._lookup(raw_data, shot, self._zeff_time_path())
        indices = self._lookup(raw_data, shot, self._impdens_indices_path())
        array_order = self._get_array_order(shot, raw_data)
        result = []
        for sub, ch in active:
            ich = array_order.index(f'{sub[0:4]}{ch}')
            ind = slice(indices[ich],indices[ich+1])
            val = np.atleast_1d(zeff_time[ind]).astype(float) / 1000.0
            result.append(val if len(val) > 0 else np.array([]))
        return ak.Array(result)

    def _compose_total_installed_channels(self, shot: int, raw_data: dict) -> int:
        """Count total installed CER channels from CALIBRATION tree.

        Uses getnci to count BEAMGEOMETRY nodes that have data across TANGENTIAL and VERTICAL
        subsystems. The CALIBRATION tree is analysis-type independent.

        getnci returns one LENGTH value per matching channel node, so
        len() of the result equals the number of installed channels.
        """
        tang_path = 'getnci("CER.CALIBRATION.TANGENTIAL.CHANNEL*:BEAMGEOMETRY","LENGTH")'
        vert_path = 'getnci("CER.CALIBRATION.VERTICAL.CHANNEL*:BEAMGEOMETRY","LENGTH")'
        tang_data = self._lookup(raw_data, shot, tang_path)
        vert_data = self._lookup(raw_data, shot, vert_path)
        tang_count = int(sum(tang_data > 0)) if tang_data is not None else 0
        vert_count = int(sum(vert_data > 0)) if vert_data is not None else 0
        return tang_count + vert_count

    def get_specs(self) -> Dict[str, IDSEntrySpec]:
        return self.specs
