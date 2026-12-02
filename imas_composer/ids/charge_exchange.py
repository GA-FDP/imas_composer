"""
Charge Exchange IDS Mapping for DIII-D

Maps DIII-D CER (Charge Exchange Recombination) diagnostic data to the
IMAS charge_exchange IDS.

See OMAS: omas/machine_mappings/d3d.py::charge_exchange_data

MDSplus tree: IONS
Subsystems: TANGENTIAL, VERTICAL
Analysis type: CERAUTO by default; CERFIT or CERQUICK through the cer_analysis_type
argument of ImasComposer and simple_load.

Channel discovery: getnci("CER.{cer_analysis_type}.{sub}.CHANNEL*:TIME","LENGTH") is
fetched per subsystem; channels with LENGTH > 0 are active and fetched individually.
"""

from typing import Dict, List, Optional, Tuple
import re
import numpy as np
import awkward as ak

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

# CER analysis flavours, as the subtrees of \\IONS::TOP.CER are named.
#
# CERAUTO is the default because it is the only one that is filled for nearly every shot.
# CERFIT holds the dedicated fits, which exist only where someone ran one -- it is empty on
# most shots, and selecting it then yields no channels at all rather than an error. CERQUICK
# is the on-line analysis. The flavour also decides which channels are active: at shot
# 150000 CERAUTO has T01-T24 while CERQUICK is missing T15.
CER_ANALYSIS_TYPES = ('CERAUTO', 'CERFIT', 'CERQUICK')
DEFAULT_CER_ANALYSIS_TYPE = 'CERAUTO'

# CALIBRATION leaves loaded per channel, under the names the tree gives them. Loaded only where
# the tree holds data, so a missing one -- DISPERSION, WAVELENGTH, FIDUCUAL, FIDUCIAL_ERR or
# RDSPERR on some shots -- leaves the channel valid. LINEID is loaded by the _lineid spec.
CALIBRATION_LEAVES = (
    'BEAMGEOMETRY', 'DISPERSION', 'FIDUCIAL_ERR', 'FIDUCUAL', 'LENS_PHI', 'LENS_R', 'LENS_Z',
    'PLASMA_PHI', 'PLASMA_R', 'PLASMA_Z', 'RDSPERR', 'WAVELENGTH',
)

# Internal names of the tree leaves the tree spells badly. The tree keeps its names; the
# composer and everything built on it use these.
CALIBRATION_INTERNAL_NAMES = {'FIDUCUAL': 'FIDUCIAL', 'RDSPERR': 'DISPERSION_ERR'}


def calibration_name(leaf: str) -> str:
    """Internal name of a CALIBRATION leaf, e.g. 'RDSPERR' -> 'DISPERSION_ERR'.

    Parameters
    ----------
    leaf : str
        The leaf name as the tree stores it, e.g. 'FIDUCUAL'.

    Returns
    -------
    str
        The name used inside the composer, e.g. 'FIDUCIAL'; the leaf itself if it is not renamed.
    """
    return CALIBRATION_INTERNAL_NAMES.get(leaf, leaf)

# Beam names used when the tree carries no BEAM_ORDER: the order the BEAMGEOMETRY columns
# are read against, as agreed for CER. Names carry no T suffix and no leading zeros.
DEFAULT_BEAM_ORDER = ('30L', '30R', '330L', '330R')

# A tangential 30 or 210 chord is hfs when its innermost radius -- the closest its sight line
# comes to the torus axis, in the midplane -- is below this (m). The value is fixed: it is
# channel 17's innermost radius on shot 205000 (1.692 m) less 5 cm. On the shots sampled it sits
# in the gap between the ida_lite hfs chords (at most 1.623 m) and every other chord (at least
# 1.648 m), so it reproduces ida_lite's hfs groups; see tests/test_charge_exchange_subsystem.py.
HFS_INNERMOST_RADIUS = 1.64
# Beam angles whose chords have an hfs group.
HFS_BEAM_ANGLES = ('30', '210')

# A channel's lens is the CER_LENS_VIEWS entry nearest to its LENS_PHI, provided it lies within this many
# degrees. Chords behind one lens differ in the last bit of LENS_PHI, and the calibration moves them by a
# degree or so; the lenses in the table are at least 2.8 degrees apart, so the nearest entry is unambiguous.
LENS_PHI_TOLERANCE_DEG = 10.0

# (MDSplus subsystem letter, lens toroidal angle in degrees) -> (beam angle, view).
#
# Read off the tree once, over shots 136000-206000. Chords behind one lens share the collection optics and
# therefore a calibration, so the lens is the grouping for per-subsystem calibration factors. The beam a
# chord views comes from BEAMGEOMETRY; the beam angle here is only the fallback for a chord without it.
#
# View letters follow the rules agreed for CER:
#   tangential, 330 beam from the single 330 optics head   -> 'e' (edge)
#   tangential, other beams                                 -> 'c' (core) or 'm' (mid-radius),
#                                                              by the lens angle alone
#   vertical                                                -> 'c' (core) or 'e' (edge),
#                                                              by the lens position
CER_LENS_VIEWS = {
    ('T', 318.1): ('30', 'c'),
    ('T', 343.5): ('30', 'm'),
    ('T', 346.3): ('330', 'e'),
    ('T', 160.8): ('210', 'c'),
    ('T', 163.7): ('210', 'c'),   # the 210 lens, re-installed three degrees away
    ('V', 314.8): ('330', 'c'),
    ('V', 331.3): ('330', 'e'),
}


def _lens_entry(letter: str, lens_phi: float) -> Tuple[str, str]:
    """Beam angle and view of the CER lens nearest to a channel's LENS_PHI.

    Parameters
    ----------
    letter : str
        'T' for the tangential system, 'V' for the vertical one.
    lens_phi : float
        LENS_PHI of the channel, in degrees.

    Returns
    -------
    tuple of str
        (beam angle, view) from CER_LENS_VIEWS, e.g. ('330', 'e').

    Raises
    ------
    ValueError
        If no lens of that system lies within LENS_PHI_TOLERANCE_DEG. A channel behind an unknown
        lens is not guessed at: the lens table must be extended first.
    """
    distance, key = min((abs(phi - lens_phi), key) for key in CER_LENS_VIEWS
                        for phi in [key[1]] if key[0] == letter)
    if distance > LENS_PHI_TOLERANCE_DEG:
        raise ValueError(
            f'LENS_PHI {lens_phi:.2f} deg of a {letter} channel is {distance:.2f} deg from the nearest known '
            f'lens {key[1]} deg; add the lens to CER_LENS_VIEWS before using it.'
        )
    return CER_LENS_VIEWS[key]



def _as_text(value) -> str:
    """A tree string as text; bytes are decoded, anything else is converted."""
    return value.decode() if isinstance(value, bytes) else str(value)


def canonical_beam(name) -> Optional[str]:
    """Beam name without the T suffix or leading zeros, e.g. '030L', '30LT' -> '30L'.

    Parameters
    ----------
    name : bytes, str or None
        A beam name as the tree stores it: BEAM_ORDER entries ('30LT'), BEAMID samples ('030L')
        or empty.

    Returns
    -------
    str or None
        The canonical name, e.g. '30L', '330R', '210B'; None if the name is empty or not a beam.
    """
    if name is None:
        return None
    text = _as_text(name).strip()
    if text.endswith('T'):
        text = text[:-1]
    side = text[-1:] if text[-1:] in ('L', 'R', 'B') else ''
    digits = text[:len(text) - len(side)]
    if not digits.isdigit():
        return None
    return f'{int(digits)}{side}'


def beam_angle_of(beam: Optional[str]) -> Optional[str]:
    """Toroidal angle of a canonical beam name, e.g. '30L' -> '30'; None for None."""
    if beam is None:
        return None
    return beam.rstrip('LRB')


def viewed_beam(beamgeometry, beam_order, plasma_r) -> Tuple[Optional[str], Optional[float]]:
    """Beam a chord views, and the radius at which it crosses it, from BEAMGEOMETRY.

    Parameters
    ----------
    beamgeometry : array-like or None
        Geometric factor of each beam, one entry per BEAM_ORDER column.
    beam_order : sequence of str
        Canonical beam names, in the order of the BEAMGEOMETRY columns.
    plasma_r : array-like or None
        Radius at which the chord crosses each beam, in metres, in the same column order.

    Returns
    -------
    tuple
        (canonical beam name or None, radius in metres or None). The name is None when the
        column has no entry in beam_order; the radius is None when the chord has no positive
        geometric factor, since then it is not calibrated against any beam for this shot.
    """
    if beamgeometry is None or plasma_r is None:
        return None, None
    beamgeometry = np.atleast_1d(beamgeometry)
    plasma_r = np.atleast_1d(plasma_r)
    if not np.any(beamgeometry > 0):
        return None, None
    column = int(np.argmax(beamgeometry))
    if column >= plasma_r.size:
        return None, None
    name = beam_order[column] if column < len(beam_order) else None
    return name, float(plasma_r[column])


def innermost_radius(lens_r: float, lens_phi: float, plasma_r: float, plasma_phi: float) -> Optional[float]:
    """Innermost radius of a CER sight line: its closest approach to the torus axis.

    The sight line runs from the lens through the point where it crosses the beam, and is
    taken in the midplane. The closest approach is the perpendicular from the axis to that line.

    Parameters
    ----------
    lens_r, lens_phi : float
        Major radius (m) and toroidal angle (deg) of the lens.
    plasma_r, plasma_phi : float
        Major radius (m) and toroidal angle (deg) of the point on the beam.

    Returns
    -------
    float or None
        The innermost radius in metres, or None if the closest approach lies behind the lens, so
        that the sight line does not reach it.
    """
    def cartesian(r, phi_deg):
        phi = np.deg2rad(phi_deg)
        return np.array([r * np.cos(phi), r * np.sin(phi)])

    lens = cartesian(lens_r, lens_phi)
    direction = cartesian(plasma_r, plasma_phi) - lens
    length_squared = np.dot(direction, direction)
    if length_squared == 0:
        return None
    t = -np.dot(lens, direction) / length_squared
    if t < 0:
        return None
    return float(np.linalg.norm(lens + t * direction))


def _cer_subsystem(sub: str, lens_phi: Optional[float], beam_angle: Optional[str],
                   innermost: Optional[float] = None) -> str:
    """Subsystem of one CER channel, e.g. 'T30c', 'T30hfs', 'T330e', 'V330c'.

    Parameters
    ----------
    sub : str
        MDSplus subsystem of the channel, 'TANGENTIAL' or 'VERTICAL'.
    lens_phi : float
        LENS_PHI of the channel in degrees. Always present in the tree.
    beam_angle : str
        Angle of the beam the channel views, e.g. '30', from BEAMGEOMETRY.
    innermost : float or None
        Innermost radius of the chord's sight line in metres, for tangential chords; see
        innermost_radius. None when the sight line does not reach the axis.

    Returns
    -------
    str
        '{T,V}{beam angle}{view}', with view one of c, m, e or hfs.

    Raises
    ------
    ValueError
        If LENS_PHI is missing, or lies beyond LENS_PHI_TOLERANCE_DEG of a known lens.

    Notes
    -----
    hfs: a tangential chord of the 30 or 210 beam whose innermost radius is below
    HFS_INNERMOST_RADIUS. The 330 optics head and the vertical system have no hfs group.
    """
    letter = sub[0]
    if lens_phi is None:
        raise ValueError(f'{sub} channel has no LENS_PHI; every CER channel has one.')
    _, view = _lens_entry(letter, float(lens_phi))
    if (letter == 'T' and view != 'e' and beam_angle in HFS_BEAM_ANGLES
            and innermost is not None and innermost < HFS_INNERMOST_RADIUS):
        view = 'hfs'
    return f'{letter}{beam_angle}{view}'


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

    def __init__(self, cer_analysis_type: str = DEFAULT_CER_ANALYSIS_TYPE, **kwargs):
        """Initialize the charge exchange mapper.

        Parameters
        ----------
        cer_analysis_type : str
            CER analysis flavour to read, one of CER_ANALYSIS_TYPES. Defaults to CERAUTO.

        Raises
        ------
        ValueError
            If the flavour is not one of CER_ANALYSIS_TYPES. It is interpolated straight
            into every MDSplus path, so an unknown one would otherwise surface as a tree
            error per channel, far from the argument that caused it.
        """
        if cer_analysis_type not in CER_ANALYSIS_TYPES:
            raise ValueError(
                f'cer_analysis_type={cer_analysis_type!r} is not a CER analysis flavour; '
                f'expected one of {CER_ANALYSIS_TYPES}.'
            )
        self.analysis_type = cer_analysis_type
        super().__init__()
        # Load subsystem config from YAML
        self.SUBSYSTEMS = self._load_config().get('subsystems', ['TANGENTIAL', 'VERTICAL'])
        self._build_specs()

    # -------------------------------------------------------------------------
    # MDSplus path helpers
    # -------------------------------------------------------------------------

    def _handle_ROTC(self, sub:str, node: str):
        new_node = node
        if node == "ROTC" and sub == "VERTICAL":
            new_node = "ROT"
        return new_node

    def _cer_path(self, sub: str, ch: int, node: str) -> str:
        """Full MDSplus path for a CER channel node."""
        new_node = self._handle_ROTC(sub, node)
        return f'\\IONS::TOP.CER.{self.analysis_type}.{sub}.CHANNEL{ch:02d}.{new_node}'

    def _cer_time_path(self, sub: str, ch: int, node: str) -> str:
        """MDSplus dim_of expression for CER channel node time (returns seconds)."""
        new_node = self._handle_ROTC(sub, node)
        return f'dim_of({self._cer_path(sub, ch, new_node)}, 0)/1000'

    def _calibration_path(self, sub: str, ch: int, node: str) -> str:
        """MDSplus path of one node of a channel in the CALIBRATION subtree.

        CALIBRATION holds the static description of the chord -- its optics, its sight line
        and the line it is tuned to -- and is independent of the analysis type.
        """
        return f'\\IONS::TOP.CER.CALIBRATION.{sub}.CHANNEL{ch:02d}:{node}'

    def _lineid_path(self, sub: str, ch: int) -> str:
        """MDSplus path for a channel's spectral line identification, e.g. 'C VI 8-7'."""
        return self._calibration_path(sub, ch, 'LINEID')

    def _lens_phi_path(self, sub: str, ch: int) -> str:
        """MDSplus path for the toroidal angle of a channel's lens, in degrees."""
        return self._calibration_path(sub, ch, 'LENS_PHI')

    def _calibration_nodes_path(self, sub: str, attribute: str) -> str:
        """getnci over every CALIBRATION leaf of one subsystem, for all its channels.

        attribute 'LENGTH' gives the number of samples per leaf and 'fullpath' its name. Both
        come back in one order, so they are read together and the channel and leaf are taken
        from the name rather than from the position.
        """
        return f'getnci("CER.CALIBRATION.{sub}.CHANNEL*:*","{attribute}")'

    def _beam_order_path(self) -> str:
        """MDSplus path for BEAM_ORDER: the beam each BEAMGEOMETRY column refers to."""
        return '\\IONS::TOP.CER.CALIBRATION.BEAM_ORDER'

    def _beam_order_length_path(self) -> str:
        """getnci LENGTH of BEAM_ORDER; zero where the tree holds no BEAM_ORDER data."""
        return 'getnci("CER.CALIBRATION.BEAM_ORDER","LENGTH")'

    def _beamid_path(self, sub: str, ch: int) -> str:
        """MDSplus path for the beam time trace of a channel, e.g. '030L' per sample.

        Lives in the analysis subtree, so it follows the analysis type. Not present on every
        shot; see _beamid_nodes_path.
        """
        return f'\\IONS::TOP.CER.{self.analysis_type}.{sub}.CHANNEL{ch:02d}:BEAMID'

    def _beamid_nodes_path(self, sub: str, attribute: str) -> str:
        """getnci over the BEAMID nodes of one subsystem.

        attribute 'LENGTH' gives the number of samples per node; 'fullpath' gives its name.
        Both come back in the same node order, so they are read together and the channel
        number is taken from the name rather than from the position.
        """
        return f'getnci("CER.{self.analysis_type}.{sub}.CHANNEL*:BEAMID","{attribute}")'

    def _zeff_path(self) -> str:
        """MDSplus path for bulk ZEFF data — flattened array covering all channels."""
        return f'\\IONS::TOP.IMPDENS.{self.analysis_type}.ZEFF'
    
    def _zeff_time_path(self) -> str:
        """MDSplus dim_of for ZEFF time axis (seconds)."""
        return f'dim_of({self._zeff_path()}, 0)/1000'

    def _concen_path(self) -> str:
        """MDSplus path for bulk CONCEN (ion fraction) data — flattened array covering all channels."""
        return f'\\IONS::TOP.IMPDENS.{self.analysis_type}.CONCEN'

    def _concen_time_path(self) -> str:
        """MDSplus dim_of for CONCEN time axis (seconds)."""
        return f'dim_of({self._concen_path()}, 0)/1000'

    def _concen_err_path(self) -> str:
        """MDSplus path for bulk CONCEN_ERR (ion fraction uncertainty) — flattened array covering all channels."""
        return f'\\IONS::TOP.IMPDENS.{self.analysis_type}.ERR_CONCEN'

    def _impdens_path(self) -> str:
        """MDSplus path for bulk IMPDENS (ion density) data — flattened array covering all channels."""
        return f'\\IONS::TOP.IMPDENS.{self.analysis_type}.IMPDENS'

    def _impdens_time_path(self) -> str:
        """MDSplus dim_of for IMPDENS time axis (seconds)."""
        return f'dim_of({self._impdens_path()}, 0)/1000'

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

        self.specs["charge_exchange._velocity_data"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'ROTC'), self._get_active_channels),
            ids_path="charge_exchange._velocity_data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._velocity_error"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'ROT_ERR'), self._get_active_channels),
            ids_path="charge_exchange._velocity_error",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._velocity_error_statistical"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_path(s, c, 'ROT_ERR_PS'), self._get_active_channels),
            ids_path="charge_exchange._velocity_error_statistical",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._velocity_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(lambda s, c: self._cer_time_path(s, c, 'ROTC'), 
                                                     self._get_active_channels),
            ids_path="charge_exchange._velocity_time",
            docs_file=self.DOCS_PATH
        )
        self.specs["charge_exchange._lineid"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps,
            derive_requirements=self._make_derive_fn(self._lineid_path),
            ids_path="charge_exchange._lineid",
            docs_file=self.DOCS_PATH
        )

        # Toroidal angle of the lens of every chord, which channel.description is grouped
        # by; see _cer_subsystem.
        # CALIBRATION leaves of the active channels, plus the reference channel of the hfs rule.
        # Read from the getnci LENGTH and fullpath arrays, so a leaf the tree lacks for a channel
        # is simply not requested; the channel stays valid.
        _calibration_name_deps = []
        for sub in self.SUBSYSTEMS:
            for attribute in ('LENGTH', 'fullpath'):
                name = f"charge_exchange._calibration_nodes_{sub[0]}_{attribute.lower()}"
                self.specs[name] = IDSEntrySpec(
                    stage=RequirementStage.DIRECT,
                    static_requirements=[Requirement(self._calibration_nodes_path(sub, attribute), 0, 'IONS')],
                    ids_path=name,
                    docs_file=self.DOCS_PATH
                )
                _calibration_name_deps.append(name)

        self.specs["charge_exchange._calibration"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps + _calibration_name_deps,
            derive_requirements=self._derive_calibration_requirements,
            ids_path="charge_exchange._calibration",
            docs_file=self.DOCS_PATH
        )

        # BEAM_ORDER: present on most shots, not all. Requested only where the tree holds it.
        self.specs["charge_exchange._beam_order_length"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(self._beam_order_length_path(), 0, 'IONS')],
            ids_path="charge_exchange._beam_order_length",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange._beam_order"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=["charge_exchange._beam_order_length"],
            derive_requirements=self._derive_beam_order_requirements,
            ids_path="charge_exchange._beam_order",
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

        # BEAMID per channel: the beam the chord views, as a time trace. Which channels carry
        # it is found first, from the getnci LENGTH and fullpath arrays (see _beamid_nodes_path),
        # so a shot without BEAMID is not a failed fetch.
        _beamid_name_deps = []
        for sub in self.SUBSYSTEMS:
            letter = sub[0]
            for attribute in ('LENGTH', 'fullpath'):
                name = f"charge_exchange._beamid_nodes_{letter}_{attribute.lower()}"
                self.specs[name] = IDSEntrySpec(
                    stage=RequirementStage.DIRECT,
                    static_requirements=[Requirement(self._beamid_nodes_path(sub, attribute), 0, 'IONS')],
                    ids_path=name,
                    docs_file=self.DOCS_PATH
                )
                _beamid_name_deps.append(name)

        self.specs["charge_exchange._beamid"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=_active_deps + _beamid_name_deps,
            derive_requirements=self._derive_beamid_requirements,
            ids_path="charge_exchange._beamid",
            docs_file=self.DOCS_PATH
        )

        # ---- Calibration and beam fields: static per channel, or per channel and beam ----
        _calibration_deps = _active_deps + ["charge_exchange._calibration", "charge_exchange._beam_order",
                                            "charge_exchange._beam_order_length"]
        self.specs["charge_exchange.beam_order"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_calibration_deps,
            compose=self._compose_beam_order,
            ids_path="charge_exchange.beam_order",
            docs_file=self.DOCS_PATH
        )
        for leaf, path in (('LENS_R', 'r'), ('LENS_Z', 'z'), ('LENS_PHI', 'phi')):
            self.specs[f"charge_exchange.channel.lens.{path}"] = IDSEntrySpec(
                stage=RequirementStage.COMPUTED,
                depends_on=_calibration_deps,
                compose=lambda shot, raw, leaf=leaf: self._compose_calibration_scalar(shot, raw, leaf),
                ids_path=f"charge_exchange.channel.lens.{path}",
                docs_file=self.DOCS_PATH
            )
        for leaf, path in (('BEAMGEOMETRY', 'beam_geometry'), ('PLASMA_R', 'beam_intersection.r'),
                           ('PLASMA_Z', 'beam_intersection.z'), ('PLASMA_PHI', 'beam_intersection.phi')):
            self.specs[f"charge_exchange.channel.{path}"] = IDSEntrySpec(
                stage=RequirementStage.COMPUTED,
                depends_on=_calibration_deps,
                compose=lambda shot, raw, leaf=leaf: self._compose_calibration_per_beam(shot, raw, leaf),
                ids_path=f"charge_exchange.channel.{path}",
                docs_file=self.DOCS_PATH
            )
        for internal, path in (('FIDUCIAL', 'fiducial'), ('FIDUCIAL_ERR', 'fiducial_error'),
                               ('DISPERSION', 'dispersion'), ('DISPERSION_ERR', 'dispersion_error')):
            self.specs[f"charge_exchange.channel.calibration.{path}"] = IDSEntrySpec(
                stage=RequirementStage.COMPUTED,
                depends_on=_calibration_deps,
                compose=lambda shot, raw, internal=internal: self._compose_calibration_named(shot, raw, internal),
                ids_path=f"charge_exchange.channel.calibration.{path}",
                docs_file=self.DOCS_PATH
            )

        # BEAMID as beam names (strings, so that nothing averages over them), with TIME as its time.
        # The BEAMID-absent fallback reads BEAMGEOMETRY and LENS_PHI, so these specs must wait for the calibration.
        _beamid_deps = _active_deps + [
            "charge_exchange._beamid", "charge_exchange._calibration",
            "charge_exchange._beam_order", "charge_exchange._beam_order_length",
        ]
        self.specs["charge_exchange.channel.beamid.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_beamid_deps,
            compose=self._compose_beamid_data,
            ids_path="charge_exchange.channel.beamid.data",
            docs_file=self.DOCS_PATH
        )
        self.specs["charge_exchange.channel.beamid.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_beamid_deps,
            compose=self._compose_beamid_time,
            ids_path="charge_exchange.channel.beamid.time",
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

        _lens_deps = _active_deps + [
            "charge_exchange._calibration", "charge_exchange._beamid", "charge_exchange._beam_order",
        ]

        self.specs["charge_exchange.channel.description"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_lens_deps,
            compose=self._compose_description,
            ids_path="charge_exchange.channel.description",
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

        self.specs["charge_exchange.channel.ion.velocity.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._velocity_data"],
            compose=self._compose_velocity_data,
            ids_path="charge_exchange.channel.ion.velocity.data",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.velocity.error"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._velocity_data", 
                                       "charge_exchange._velocity_error", 
                                       "charge_exchange._velocity_error_statistical"],
            compose=self._compose_velocity_error,
            ids_path="charge_exchange.channel.ion.velocity.error",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.velocity.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._velocity_data", 
                                       "charge_exchange._velocity_error", 
                                       "charge_exchange._velocity_error_statistical"],
            compose=self._compose_velocity_data_error_upper,
            ids_path="charge_exchange.channel.ion.velocity.data_error_upper",
            docs_file=self.DOCS_PATH
        )

        self.specs["charge_exchange.channel.ion.velocity.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=_active_deps + ["charge_exchange._velocity_time"],
            compose=self._compose_velocity_time,
            ids_path="charge_exchange.channel.ion.velocity.time",
            docs_file=self.DOCS_PATH
        )

        # Total installed channels: count nodes with data in the CALIBRATION tree (analysis-type independent)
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

    def _time_seconds_path(self, sub: str, ch: int) -> str:
        """TIME of a channel in seconds. BEAMID shares this time base where the lengths agree."""
        return f'{self._cer_path(sub, ch, "TIME")}/1000'

    def _derive_beamid_requirements(self, shot: int, raw_data: dict) -> List[Requirement]:
        """TIME of every active channel, and the BEAMID samples of those that have a BEAMID node.

        TIME is requested for every active channel, because a channel without a BEAMID node still
        gets beam names on its TIME base (see _beamid_aligned). A channel is active only if its TIME
        exists, so the request cannot fail.
        """
        active = self._get_active_channels(shot, raw_data)
        requirements = [Requirement(self._time_seconds_path(sub, ch), shot, 'IONS') for sub, ch in active]
        for sub in self.SUBSYSTEMS:
            lengths = self._lookup(raw_data, shot, self._beamid_nodes_path(sub, 'LENGTH'))
            names = self._lookup(raw_data, shot, self._beamid_nodes_path(sub, 'fullpath'))
            if lengths is None or names is None:
                continue
            for name, length in zip(np.atleast_1d(names), np.atleast_1d(lengths)):
                match = re.search(r'CHANNEL(\d+)', _as_text(name))
                if match is None or length <= 0:
                    continue
                requirements.append(Requirement(self._beamid_path(sub, int(match.group(1))), shot, 'IONS'))
        return requirements

    def _derive_calibration_requirements(self, shot: int, raw_data: dict) -> List[Requirement]:
        """CALIBRATION leaves that hold data, for the active channels and the reference channel."""
        wanted = set(self._get_active_channels(shot, raw_data))
        requirements = []
        for sub in self.SUBSYSTEMS:
            lengths = self._lookup(raw_data, shot, self._calibration_nodes_path(sub, 'LENGTH'))
            names = self._lookup(raw_data, shot, self._calibration_nodes_path(sub, 'fullpath'))
            if lengths is None or names is None:
                continue
            for name, length in zip(np.atleast_1d(names), np.atleast_1d(lengths)):
                match = re.search(r'CHANNEL(\d+):(\w+)', _as_text(name))
                if match is None or length <= 0:
                    continue
                ch, leaf = int(match.group(1)), match.group(2)
                if leaf not in CALIBRATION_LEAVES or (sub, ch) not in wanted:
                    continue
                requirements.append(Requirement(self._calibration_path(sub, ch, leaf), shot, 'IONS'))
        return requirements

    def _derive_beam_order_requirements(self, shot: int, raw_data: dict) -> List[Requirement]:
        """BEAM_ORDER, only where the tree holds it."""
        length = self._lookup(raw_data, shot, self._beam_order_length_path())
        if length is None or np.atleast_1d(length)[0] <= 0:
            return []
        return [Requirement(self._beam_order_path(), shot, 'IONS')]

    def _get_beam_order(self, shot: int, raw_data: dict) -> List[Optional[str]]:
        """Canonical beam names in BEAMGEOMETRY column order; DEFAULT_BEAM_ORDER if not in the tree."""
        values = self._lookup(raw_data, shot, self._beam_order_path())
        if values is None:
            return list(DEFAULT_BEAM_ORDER)
        return [canonical_beam(value) for value in np.atleast_1d(values)]

    def get_calibration(self, shot: int, raw_data: dict, sub: str, ch: int) -> Dict[str, np.ndarray]:
        """Every CALIBRATION leaf the tree holds for one channel, keyed by internal name.

        Parameters
        ----------
        shot : int
            Shot number.
        raw_data : dict
            Fetched MDSplus data, as the composer holds it after resolve.
        sub : str
            MDSplus subsystem, 'TANGENTIAL' or 'VERTICAL'.
        ch : int
            1-based channel number.

        Returns
        -------
        dict
            Internal leaf name (see calibration_name) -> array, for the leaves the tree holds
            for this channel. A leaf the tree lacks is absent from the dict, not an error.
        """
        values = {}
        for leaf in CALIBRATION_LEAVES:
            value = self._lookup(raw_data, shot, self._calibration_path(sub, ch, leaf))
            if value is not None:
                values[calibration_name(leaf)] = np.atleast_1d(value)
        return values

    def _get_calibration_scalar(self, shot: int, raw_data: dict, sub: str, ch: int, leaf: str) -> Optional[float]:
        """First value of one CALIBRATION leaf of a channel, or None if the tree lacks it."""
        value = self._lookup(raw_data, shot, self._calibration_path(sub, ch, leaf))
        if value is None:
            return None
        return float(np.atleast_1d(value)[0])

    def _get_viewed_beam(self, shot: int, raw_data: dict, sub: str, ch: int) -> Tuple[Optional[str], Optional[float]]:
        """Beam a channel views and its radius on it, from BEAMGEOMETRY and PLASMA_R."""
        beamgeometry = self._lookup(raw_data, shot, self._calibration_path(sub, ch, 'BEAMGEOMETRY'))
        plasma_r = self._lookup(raw_data, shot, self._calibration_path(sub, ch, 'PLASMA_R'))
        return viewed_beam(beamgeometry, self._get_beam_order(shot, raw_data), plasma_r)

    def _get_beam_angle(self, shot: int, raw_data: dict, sub: str, ch: int) -> str:
        """Angle of the beam a channel views: the BEAMGEOMETRY column with the largest factor.

        A chord with no positive geometric factor (two chords on 150000, for example) takes the beam
        angle of its lens instead, from CER_LENS_VIEWS.

        Raises
        ------
        ValueError
            If the lens is missing or not a known lens; see _lens_entry.
        """
        beam, _ = self._get_viewed_beam(shot, raw_data, sub, ch)
        if beam is not None:
            return beam_angle_of(beam)
        lens_phi = self._get_calibration_scalar(shot, raw_data, sub, ch, 'LENS_PHI')
        if lens_phi is None:
            raise ValueError(f'{sub[0]}{ch:02d} has neither a positive BEAMGEOMETRY nor a LENS_PHI.')
        angle, _ = _lens_entry(sub[0], lens_phi)
        return angle

    def _get_innermost_radius(self, shot: int, raw_data: dict, sub: str, ch: int) -> Optional[float]:
        """Innermost radius of a channel's sight line, on the beam it views; see innermost_radius."""
        beamgeometry = self._lookup(raw_data, shot, self._calibration_path(sub, ch, 'BEAMGEOMETRY'))
        plasma_r = self._lookup(raw_data, shot, self._calibration_path(sub, ch, 'PLASMA_R'))
        plasma_phi = self._lookup(raw_data, shot, self._calibration_path(sub, ch, 'PLASMA_PHI'))
        lens_r = self._get_calibration_scalar(shot, raw_data, sub, ch, 'LENS_R')
        lens_phi = self._get_calibration_scalar(shot, raw_data, sub, ch, 'LENS_PHI')
        if beamgeometry is None or plasma_r is None or plasma_phi is None or lens_r is None or lens_phi is None:
            return None
        beamgeometry = np.atleast_1d(beamgeometry)
        if not np.any(beamgeometry > 0):
            return None
        column = int(np.argmax(beamgeometry))
        plasma_r, plasma_phi = np.atleast_1d(plasma_r), np.atleast_1d(plasma_phi)
        if column >= min(plasma_r.size, plasma_phi.size):
            return None
        return innermost_radius(lens_r, lens_phi, float(plasma_r[column]), float(plasma_phi[column]))

    def _compose_description(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose the subsystem of every active channel, e.g. 'T30c', 'T30hfs', 'V330e'.

        Each name is '{T,V}{beam angle}{view}'. The beam angle comes from BEAMID, else from
        BEAMGEOMETRY, else from the lens; the view comes from the lens, and the hfs group of the
        tangential 30 and 210 beams from the innermost radius against HFS_INNERMOST_RADIUS.
        """
        names = []
        for sub, ch in self._get_active_channels(shot, raw_data):
            # The sight-line radius is only defined for tangential chords: a vertical sight line is not
            # in the midplane, so projecting it there gives no radius.
            innermost = self._get_innermost_radius(shot, raw_data, sub, ch) if sub == 'TANGENTIAL' else None
            names.append(_cer_subsystem(
                sub,
                self._get_calibration_scalar(shot, raw_data, sub, ch, 'LENS_PHI'),
                self._get_beam_angle(shot, raw_data, sub, ch),
                innermost,
            ))
        return np.array(names)

    def _compose_beam_order(self, shot: int, raw_data: dict) -> np.ndarray:
        """BEAM_ORDER as canonical beam names, e.g. '30L'. The indices of BEAMID refer to it."""
        return np.array([name or '' for name in self._get_beam_order(shot, raw_data)])

    def _compose_calibration_scalar(self, shot: int, raw_data: dict, leaf: str) -> np.ndarray:
        """One scalar CALIBRATION leaf per active channel, NaN where the tree lacks it."""
        return np.array([
            np.nan if self._get_calibration_scalar(shot, raw_data, sub, ch, leaf) is None
            else self._get_calibration_scalar(shot, raw_data, sub, ch, leaf)
            for sub, ch in self._get_active_channels(shot, raw_data)
        ], dtype=float)

    def _compose_calibration_per_beam(self, shot: int, raw_data: dict, leaf: str) -> np.ndarray:
        """One CALIBRATION leaf per active channel and beam, shape (channel, beam), NaN if absent.

        Raises
        ------
        ValueError
            If a channel's leaf has a different number of beams from BEAM_ORDER: the column would
            otherwise name the wrong beam.
        """
        n_beam = len(self._get_beam_order(shot, raw_data))
        rows = []
        for sub, ch in self._get_active_channels(shot, raw_data):
            value = self._lookup(raw_data, shot, self._calibration_path(sub, ch, leaf))
            if value is None:
                rows.append(np.full(n_beam, np.nan))
                continue
            row = np.atleast_1d(value).astype(float)
            if row.size != n_beam:
                raise ValueError(
                    f'{leaf} of {sub[0]}{ch:02d} has {row.size} beams but BEAM_ORDER has {n_beam}; '
                    f'the columns would not name the same beams.'
                )
            rows.append(row)
        return np.array(rows, dtype=float).reshape(-1, n_beam)

    def _compose_calibration_named(self, shot: int, raw_data: dict, internal: str) -> np.ndarray:
        """One scalar calibration value per active channel, by internal name; NaN where absent."""
        values = []
        for sub, ch in self._get_active_channels(shot, raw_data):
            value = self._calibration_values(shot, raw_data, sub, ch).get(internal)
            values.append(np.nan if value is None else float(np.atleast_1d(value)[0]))
        return np.array(values, dtype=float)

    def _calibration_values(self, shot: int, raw_data: dict, sub: str, ch: int) -> Dict[str, np.ndarray]:
        """Calibration leaves of one channel by internal name; see get_calibration."""
        return self.get_calibration(shot, raw_data, sub, ch)

    def _beamid_aligned(self, shot: int, raw_data: dict, sub: str, ch: int):
        """Beam names and TIME for one channel, aligned sample by sample.

        With BEAMID recorded: BEAMID holds one entry per TIME sample, and '' where no beam was recorded. Its
        non-empty entries are exactly the TIME samples -- checked on every active channel of the shots sampled --
        so the blank entries are dropped and the rest paired with TIME. If the counts differ, the channel gets
        two empty lists: pairing them would misalign the beam with the time.

        Without BEAMID (no node, or no sample recorded): the channel is taken to have been measured by
        both sources of its beam, '{angle}B', one name per TIME sample, with the beam angle from
        _get_beam_angle.

        Raises
        ------
        ValueError
            If a non-empty BEAMID sample does not name a beam, so that it cannot be kept as one.
        """
        time = self._lookup(raw_data, shot, self._time_seconds_path(sub, ch))
        if time is None:
            return [], []
        time = np.atleast_1d(time)
        samples = self._lookup(raw_data, shot, self._beamid_path(sub, ch))
        texts = [] if samples is None else [_as_text(sample).strip() for sample in np.atleast_1d(samples)]
        recorded = [text for text in texts if text]
        if not recorded:
            angle = self._get_beam_angle(shot, raw_data, sub, ch)
            return [f'{angle}B'] * time.size, time
        if len(recorded) != time.size:
            return [], []
        # Canonicalise each distinct sample once, then map the samples back to them.
        distinct, inverse = np.unique(np.array(recorded), return_inverse=True)
        canonical = []
        for text in distinct:
            name = canonical_beam(text)
            if name is None:
                raise ValueError(f'BEAMID of {sub[0]}{ch:02d} has sample {text!r}, not a beam')
            canonical.append(name)
        return [canonical[index] for index in inverse], time

    def _compose_beamid_data(self, shot: int, raw_data: dict) -> ak.Array:
        """BEAMID per active channel as beam names, e.g. '30L', '330B', or '' for no beam."""
        return ak.Array([self._beamid_aligned(shot, raw_data, sub, ch)[0]
                         for sub, ch in self._get_active_channels(shot, raw_data)])

    def _compose_beamid_time(self, shot: int, raw_data: dict) -> ak.Array:
        """TIME of each BEAMID sample per active channel, in seconds; empty where not aligned."""
        return ak.Array([list(self._beamid_aligned(shot, raw_data, sub, ch)[1])
                         for sub, ch in self._get_active_channels(shot, raw_data)])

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
            result.append(np.atleast_1d(val) if val is not None else np.array([]))
        return ak.Array(result)[:, None,...]

    def _compose_velocity_data(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose velocity time series per channel (in m/s).

        TANGENTIAL uses ROTC node; VERTICAL uses ROT node (because ROTC is missing).

        This is not part of the IMAS schema, which only has velocity_tor and velocity_pol.
        The direction will depend on the beam orientation and should be extracted accordingly.
        """
        active = self._get_active_channels(shot, raw_data)
        result = []
        for sub, ch in active:
            val = self._lookup(raw_data, shot, self._cer_path(sub, ch, 'ROTC'))
            if val is not None:
                result.append(np.atleast_1d(val) * 1000.0)  # km/s → m/s
            else:
                result.append([])
        return ak.Array(result)[:, None,...]


    def _compose_velocity_error(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose velocity errors per channel (in m/s), shape (2, n_time) per channel.

        Element 0: statistical uncertainty (ROT_ERR_PS)
        Element 1: systematic uncertainty (ROT_ERR)

        This is not part of the IMAS schema, which only has velocity_tor and velocity_pol.
        The direction will depend on the beam orientation and should be extracted accordingly.
        """
        active = self._get_active_channels(shot, raw_data)
        active_velocity = self._get_active_channels(shot, raw_data)
        result = []
        for sub, ch in active:
            val = self._lookup(raw_data, shot, self._cer_path(sub, ch, 'ROTC'))
            stat = self._lookup(raw_data, shot, self._cer_path(sub, ch, 'ROT_ERR_PS'))
            sys = self._lookup(raw_data, shot, self._cer_path(sub, ch, 'ROT_ERR'))
            if val is not None:
                stat_arr = np.atleast_1d(stat) * 1000.0 if stat is not None else np.array([])
                sys_arr = np.atleast_1d(sys) * 1000.0 if sys is not None else np.array([])
                result.append(np.stack([stat_arr, sys_arr]))
            else:
                result.append(np.stack([[], []]))
        return ak.Array(result)[:, None,...]

    def _compose_velocity_data_error_upper(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose total velocity uncertainty per channel (sum of statistical and systematic, in m/s)."""
        return ak.sum(self._compose_velocity_error(shot, raw_data), axis=-2)

    def _compose_velocity_time(self, shot: int, raw_data: dict) -> ak.Array:
        """Compose velocity time arrays per channel (in seconds).

        This is not part of the IMAS schema, which only has velocity_tor and velocity_pol.
        The direction will depend on the beam orientation and should be extracted accordingly.
        """
        active = self._get_active_channels(shot, raw_data)
        result = []
        for sub, ch in active:
            val = self._lookup(raw_data, shot, self._cer_time_path(sub, ch, 'ROTC'))
            result.append(np.atleast_1d(val) if val is not None else np.array([]))
        return ak.Array(result)[:, None,...]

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
            val = np.atleast_1d(concen_time[ind])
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
            val = np.atleast_1d(impdens_time[ind])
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
            val = np.atleast_1d(zeff_time[ind])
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
