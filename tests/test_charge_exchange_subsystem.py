"""
Tests for the CER channel subsystem (charge_exchange.channel.description) and the CALIBRATION
leaves it is built from.

A subsystem is '{T,V}{beam angle}{view}'. The offline tests feed synthetic CALIBRATION, BEAMID
and BEAM_ORDER data through the resolve-compose loop; they need no MDSplus and no OMAS. The
tests marked requires_mdsplus check the rules against the tree on real shots.
"""
import numpy as np
import pytest

from imas_composer import ImasComposer
from imas_composer.ids.charge_exchange import (
    CALIBRATION_INTERNAL_NAMES,
    CALIBRATION_LEAVES,
    CER_LENS_VIEWS,
    DEFAULT_BEAM_ORDER,
    HFS_INNERMOST_RADIUS,
    LENS_PHI_DECIMALS,
    UNKNOWN_GEOMETRY_SUBSYSTEM,
    beam_angle_from_beamid,
    beam_angle_of,
    calibration_name,
    canonical_beam,
    innermost_radius,
    viewed_beam,
    _cer_subsystem,
)

N_CHANNELS = 56
N_BEAMS = 8
MODERN_SHOT = 200000
BEAM_ORDER_TREE = ['30LT', '30RT', '330LT', '330RT', '150LT', '150RT', '210LT', '210RT']
SUB_LETTER = {'TANGENTIAL': 'T', 'VERTICAL': 'V'}


# -----------------------------------------------------------------------------
# Naming
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('key,expected', sorted(CER_LENS_VIEWS.items()))
def test_lens_names_its_beam_and_view_without_other_information(key, expected):
    """With no BEAMID, no BEAMGEOMETRY and no sight line, the lens alone names the subsystem."""
    letter, phi = key
    sub = 'TANGENTIAL' if letter == 'T' else 'VERTICAL'
    angle, view = expected

    assert _cer_subsystem(sub, phi) == f'{letter}{angle}{view}'


@pytest.mark.parametrize('noise', [-0.04, -0.01, 0.0, 0.01, 0.04])
def test_float_noise_in_lens_angle_does_not_split_a_lens(noise):
    """LENS_PHI is stored per channel, so chords behind one lens differ in the last bit."""
    assert _cer_subsystem('TANGENTIAL', 318.1 + noise) == 'T30c'


def test_lens_angles_are_separated_by_more_than_the_rounding():
    rounding = 10.0 ** -LENS_PHI_DECIMALS
    for letter in 'TV':
        angles = sorted(phi for (l, phi) in CER_LENS_VIEWS if l == letter)

        assert np.all(np.diff(angles) > rounding), f'{letter} lenses {angles} are too close'


@pytest.mark.parametrize('sub,phi,expected', [
    ('TANGENTIAL', 318.1, 'T30c'),
    ('TANGENTIAL', 343.5, 'T30m'),
    ('TANGENTIAL', 346.3, 'T330e'),
    ('TANGENTIAL', 163.7, 'T210c'),
    ('VERTICAL', 314.8, 'V330c'),
    ('VERTICAL', 331.3, 'V330e'),
])
def test_views_follow_the_agreed_rules(sub, phi, expected):
    assert _cer_subsystem(sub, phi) == expected


def test_beamid_angle_overrides_the_lens_angle():
    assert _cer_subsystem('TANGENTIAL', 318.1, beam_angle='330') == 'T330c'


def test_unknown_lens_gets_its_own_group():
    found = _cer_subsystem('TANGENTIAL', 99.4)

    assert found == 'Tlens099'
    assert _cer_subsystem('TANGENTIAL', 99.42) == found
    assert _cer_subsystem('VERTICAL', 99.4) != found


def test_missing_lens_angle_is_not_an_error():
    assert _cer_subsystem('TANGENTIAL', None) == UNKNOWN_GEOMETRY_SUBSYSTEM.format(sub='T')
    assert _cer_subsystem('VERTICAL', None) == UNKNOWN_GEOMETRY_SUBSYSTEM.format(sub='V')


# -----------------------------------------------------------------------------
# The hfs rule: innermost radius of the sight line, against a fixed radius
# -----------------------------------------------------------------------------

def test_inboard_chord_of_the_30_beam_is_hfs():
    assert _cer_subsystem('TANGENTIAL', 318.1, '30', innermost=1.62) == 'T30hfs'


def test_chord_outboard_of_the_threshold_is_not_hfs():
    assert _cer_subsystem('TANGENTIAL', 318.1, '30', innermost=1.68) == 'T30c'


def test_hfs_overrides_the_mid_radius_view():
    assert _cer_subsystem('TANGENTIAL', 343.5, '30', innermost=1.60) == 'T30hfs'


def test_210_beam_has_an_hfs_group_too():
    assert _cer_subsystem('TANGENTIAL', 163.7, '210', innermost=1.35) == 'T210hfs'


def test_hfs_needs_an_innermost_radius():
    """A chord whose sight line the tree does not describe is not called hfs."""
    assert _cer_subsystem('TANGENTIAL', 318.1, '30', innermost=None) == 'T30c'


def test_the_threshold_is_fixed_and_inside_the_gap_on_the_shots_sampled():
    """1.64 m sits between the ida_lite hfs chords (at most 1.623 m) and the rest (at least 1.648 m)."""
    assert HFS_INNERMOST_RADIUS == pytest.approx(1.64)


def test_innermost_radius_of_a_sight_line_with_a_known_closest_approach():
    """A sight line built to pass 1.70 m from the axis gives 1.70 m."""
    geometry = _sightline(1.70, lens_r=2.735)

    assert innermost_radius(2.735, geometry['lens_phi'], geometry['plasma_r'], geometry['plasma_phi']) == (
        pytest.approx(1.70))


def test_innermost_radius_is_none_when_the_closest_approach_is_behind_the_lens():
    """The closest approach lies on the far side of the lens: the sight line does not reach it."""
    # Lens at R = 2.735 m, beam point further out on the same ray: the axis is behind the lens.
    assert innermost_radius(2.735, 0.0, 3.0, 0.0) is None


@pytest.mark.parametrize('angle,sub,phi', [
    ('330', 'TANGENTIAL', 346.3),
    ('330', 'VERTICAL', 314.8),
    ('330', 'VERTICAL', 331.3),
])
def test_no_hfs_for_330_or_vertical(angle, sub, phi):
    """The 330 optics head and the vertical system have no hfs group, whatever the radius."""
    name = _cer_subsystem(sub, phi, angle, innermost=1.20)

    assert 'hfs' not in name


def test_edge_view_is_kept_for_the_330_optics_head():
    assert _cer_subsystem('TANGENTIAL', 346.3, '30', innermost=1.20) == 'T30e'


@pytest.mark.parametrize('angle,sub,phi', [
    ('330', 'TANGENTIAL', 346.3),
    ('330', 'VERTICAL', 314.8),
    ('330', 'VERTICAL', 331.3),
])
def test_no_hfs_for_330_or_vertical(angle, sub, phi):
    """The 330 optics head and the vertical system have no hfs group, whatever the radius."""
    name = _cer_subsystem(sub, phi, angle, innermost=1.20)

    assert 'hfs' not in name


def test_edge_view_is_kept_for_the_330_optics_head():
    assert _cer_subsystem('TANGENTIAL', 346.3, '30', innermost=1.20) == 'T30e'


# -----------------------------------------------------------------------------
# Beam names
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('name,expected', [
    (b'030L', '30L'),
    ('30LT', '30L'),
    ('330RT', '330R'),
    ('210B', '210B'),
    (b'', None),
    ('', None),
    ('garbage', None),
    (None, None),
])
def test_canonical_beam_drops_the_T_and_the_leading_zeros(name, expected):
    assert canonical_beam(name) == expected


def test_beam_angle_of():
    assert beam_angle_of('330R') == '330'
    assert beam_angle_of('30L') == '30'
    assert beam_angle_of(None) is None


@pytest.mark.parametrize('samples,expected', [
    ([b'030L', b'030R', b''], '30'),
    ([b'330B'], '330'),
    (['210L', '210R', '210L'], '210'),
    ([b'030L'] * 5 + [b'030R'] * 3, '30'),
    ([b''], None),
    ([], None),
])
def test_beam_angle_from_beamid(samples, expected):
    assert beam_angle_from_beamid(samples) == expected


def test_viewed_beam_is_the_largest_geometric_factor():
    geometry = [0, 0, 0.4, 0, 0, 0, 0, 0]
    radii = [1.0, 1.0, 1.85, 1.0, 1.0, 1.0, 1.0, 1.0]

    assert viewed_beam(geometry, ['30L', '30R', '330L'], radii) == ('330L', 1.85)


def test_viewed_beam_with_no_positive_factor_is_not_named():
    assert viewed_beam([0.0] * 8, ['30L'], [1.0] * 8) == (None, None)


def test_viewed_beam_past_the_order_keeps_the_radius():
    geometry = [0, 0, 0, 0, 0, 0, 1.0, 0]
    radii = [1.0] * 6 + [1.7, 1.0]

    assert viewed_beam(geometry, ['30L', '30R'], radii) == (None, 1.7)


# -----------------------------------------------------------------------------
# Through the resolve-compose loop, on a synthetic tree
# -----------------------------------------------------------------------------

def _sightline(innermost: float, lens_r: float = 2.735) -> dict:
    """A sight line from a lens at toroidal angle 0 whose closest approach to the axis is innermost.

    The line is tangent to the circle of radius innermost; the beam point lies on it, on the far
    side of the tangent point. Returns the lens and beam-point angles and radii, in the frame of
    the lens at angle 0; a chord at another toroidal angle is the same line rotated about the axis.
    """
    alpha = np.arccos(innermost / lens_r)
    tangent = innermost * np.array([np.cos(alpha), np.sin(alpha)])
    lens = np.array([lens_r, 0.0])
    point = lens + 2.0 * (tangent - lens)
    return {'lens_phi': 0.0,
            'plasma_r': float(np.linalg.norm(point)),
            'plasma_phi': float(np.rad2deg(np.arctan2(point[1], point[0])))}


def _chan(lens_phi, column=0, radius=1.8, beamid=None, leaves=None, time_length=None, innermost=None):
    """Synthetic CALIBRATION description of one channel.

    Parameters
    ----------
    lens_phi : float
        LENS_PHI in degrees.
    column : int
        BEAMGEOMETRY column of the beam the chord views (its largest factor).
    radius : float
        PLASMA_R at that column, in metres.
    beamid : list of bytes or None
        BEAMID samples, or None for no BEAMID node.
    leaves : dict or None
        Extra CALIBRATION leaves, name -> value. None for the default set only.
    """
    geometry = np.zeros(N_BEAMS)
    geometry[column] = 1.0
    plasma_r = np.full(N_BEAMS, 2.0)
    plasma_r[column] = radius
    plasma_phi = np.full(N_BEAMS, lens_phi, dtype=float)
    lens_extra = {}
    if innermost is not None:
        # The sight line through the lens with this closest approach, rotated to the lens's angle.
        sight = _sightline(innermost)
        plasma_r[column] = sight['plasma_r']
        plasma_phi[column] = lens_phi + sight['plasma_phi']
        lens_extra = {'LENS_R': np.array([2.735])}
    description = {
        'LENS_PHI': np.array([lens_phi], dtype=np.float32),
        'BEAMGEOMETRY': geometry,
        'PLASMA_R': plasma_r,
        'PLASMA_PHI': plasma_phi,
    }
    description.update(lens_extra)
    description.update(leaves or {})
    return {'lens_phi': lens_phi, 'beamid': beamid, 'description': description,
            'time_length': time_length}


def _synthetic_tree(shot: int, channels: dict, beam_order=None) -> dict:
    """MDSplus-shaped data for one shot, keyed as the composer requests it.

    Parameters
    ----------
    channels : dict
        MDSplus subsystem -> {1-based channel: _chan(...)}. Exactly these channels are active.
    beam_order : list of str or None
        BEAM_ORDER as stored, or None for a shot whose tree holds none.
    """
    data = {}
    for sub, members in channels.items():
        time_lengths = np.zeros(N_CHANNELS, dtype=int)
        leaf_names, leaf_lengths = [], []
        beamid_names, beamid_lengths = [], []
        for ch, spec in sorted(members.items()):
            time_lengths[ch - 1] = 1000
            for leaf, value in spec['description'].items():
                name = f'\\IONS::TOP.CER.CALIBRATION.{sub}.CHANNEL{ch:02d}:{leaf}'
                leaf_names.append(name.encode())
                leaf_lengths.append(np.atleast_1d(value).size)
                data[(name, shot, 'IONS')] = np.atleast_1d(value)
            if spec['beamid'] is None:
                continue
            name = f'\\IONS::TOP.CER.CERAUTO.{sub}.CHANNEL{ch:02d}:BEAMID'
            beamid_names.append(name.encode())
            beamid_lengths.append(len(spec['beamid']))
            data[(name, shot, 'IONS')] = np.array(spec['beamid'], dtype=object)
            # TIME of the channel in ms; the composer asks for it in seconds. Same length as BEAMID.
            # BEAMID has one entry per TIME sample, blank where no beam was recorded.
            length = spec['time_length'] or sum(1 for name in spec['beamid'] if name)
            time_ms = np.linspace(300.0, 4200.0, length)
            data[(f'\\IONS::TOP.CER.CERAUTO.{sub}.CHANNEL{ch:02d}.TIME/1000', shot, 'IONS')] = time_ms / 1000.0
        data[(f'getnci("CER.CERAUTO.{sub}.CHANNEL*:TIME","LENGTH")', shot, 'IONS')] = time_lengths
        data[(f'getnci("CER.CALIBRATION.{sub}.CHANNEL*:*","LENGTH")', shot, 'IONS')] = np.array(leaf_lengths, int)
        data[(f'getnci("CER.CALIBRATION.{sub}.CHANNEL*:*","fullpath")', shot, 'IONS')] = np.array(
            leaf_names, dtype=object)
        data[(f'getnci("CER.CERAUTO.{sub}.CHANNEL*:BEAMID","LENGTH")', shot, 'IONS')] = np.array(
            beamid_lengths, int)
        data[(f'getnci("CER.CERAUTO.{sub}.CHANNEL*:BEAMID","fullpath")', shot, 'IONS')] = np.array(
            beamid_names, dtype=object)
    if beam_order is None:
        data[('getnci("CER.CALIBRATION.BEAM_ORDER","LENGTH")', shot, 'IONS')] = np.array([0])
    else:
        data[('getnci("CER.CALIBRATION.BEAM_ORDER","LENGTH")', shot, 'IONS')] = np.array([len(beam_order)])
        data[('\\IONS::TOP.CER.CALIBRATION.BEAM_ORDER', shot, 'IONS')] = np.array(
            [name.encode() for name in beam_order], dtype=object)
    return data


SUBSYSTEM_PATHS = ['charge_exchange.channel.identifier', 'charge_exchange.channel.description']


def _resolve(shot: int, channels: dict, beam_order=None, paths=None):
    """Resolve paths against a synthetic tree; return (composer, raw_data, paths)."""
    composer = ImasComposer()
    paths = list(paths or SUBSYSTEM_PATHS)
    tree = _synthetic_tree(shot, channels, beam_order)

    raw_data = {}
    for _ in range(10):
        status, requirements = composer.resolve(paths, shot, raw_data)
        if all(status.values()):
            break
        for requirement in requirements:
            raw_data[requirement.as_key()] = tree[requirement.as_key()]
    else:
        pytest.fail(f'Could not resolve {paths} for shot {shot}')
    return composer, raw_data, paths


def _resolve_and_compose(shot: int, channels: dict, beam_order=None, paths=None) -> dict:
    composer, raw_data, paths = _resolve(shot, channels, beam_order, paths)
    return composer.compose(paths, shot, raw_data)


def _names(composed) -> list:
    return composed['charge_exchange.channel.description'].tolist()


def test_description_uses_beamid_and_the_innermost_radius():
    """The hfs group comes from each chord's innermost radius against the fixed threshold."""
    channels = {
        'TANGENTIAL': {
            1: _chan(318.1, column=0, innermost=1.60, beamid=[b'030L', b'30R']),   # hfs
            10: _chan(346.3, column=2, innermost=2.20, beamid=[b'330L']),           # edge
            17: _chan(318.1, column=0, innermost=1.70, beamid=[b'030L']),           # core
            26: _chan(163.7, column=6, innermost=1.80, beamid=[b'210L']),           # core 210
            50: _chan(318.1, column=0, innermost=1.50, beamid=[b'030L']),           # hfs
        },
        'VERTICAL': {
            3: _chan(314.8, column=2, innermost=1.90, beamid=[b'330R']),
            30: _chan(331.3, column=2, innermost=2.25, beamid=None),
        },
    }

    composed = _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE)

    assert composed['charge_exchange.channel.identifier'].tolist() == [
        'T01', 'T10', 'T17', 'T26', 'T50', 'V03', 'V30',
    ]
    assert _names(composed) == [
        'T30hfs', 'T330e', 'T30c', 'T210c', 'T30hfs', 'V330c', 'V330e',
    ]


def test_beam_order_default_names_the_columns_when_the_tree_has_none():
    """No BEAM_ORDER: BEAMGEOMETRY is read against ['30L', '30R', '330L', '330R']."""
    channels = {'TANGENTIAL': {4: _chan(343.5, column=1, radius=2.0), 9: _chan(346.3, column=2, radius=2.2)},
                'VERTICAL': {}}

    composed = _resolve_and_compose(MODERN_SHOT, channels, beam_order=None)

    assert _names(composed) == ['T30m', 'T330e']
    assert DEFAULT_BEAM_ORDER == ('30L', '30R', '330L', '330R')


def test_beamgeometry_names_the_beam_when_beamid_is_absent():
    """BEAMGEOMETRY, not the lens, gives the beam angle when the tree has no BEAMID."""
    channels = {'TANGENTIAL': {1: _chan(318.1, column=2, radius=2.2)}, 'VERTICAL': {}}

    composed = _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE)

    assert _names(composed) == ['T330c']


def test_lens_names_the_beam_when_the_tree_has_no_beam_data():
    """No BEAMID and no BEAMGEOMETRY: the lens angle names the beam and there is no hfs."""
    channels = {'TANGENTIAL': {
        1: dict(_chan(318.1), description={'LENS_PHI': np.array([318.1], dtype=np.float32)}),
        17: dict(_chan(318.1), description={'LENS_PHI': np.array([318.1], dtype=np.float32)}),
    }, 'VERTICAL': {}}

    composed = _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE)

    assert _names(composed) == ['T30c', 'T30c']


def test_missing_optional_leaves_leave_the_channel_valid():
    """DISPERSION, WAVELENGTH, FIDUCUAL, FIDUCIAL_ERR and RDSPERR may be absent."""
    channels = {'TANGENTIAL': {
        1: _chan(318.1, radius=2.0, beamid=[b'030L']),
        17: _chan(318.1, radius=1.70, beamid=[b'030L'], leaves={'WAVELENGTH': np.array([5290.5])}),
    }, 'VERTICAL': {}}

    composed = _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE)

    assert composed['charge_exchange.channel.identifier'].tolist() == ['T01', 'T17']
    assert _names(composed) == ['T30c', 'T30c']


def test_beam_order_with_t_suffixes_is_read_canonically():
    """The tree's '30LT' is named '30L' on output, and a 330 beam is then never a 30 beam."""
    channels = {'TANGENTIAL': {9: _chan(346.3, column=2, radius=2.2)}, 'VERTICAL': {}}

    composed = _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE)

    assert _names(composed) == ['T330e']


# -----------------------------------------------------------------------------
# Verification against the tree on real shots
# -----------------------------------------------------------------------------

VERIFICATION_SHOTS = [205000, 200000, 185000, 175000, 160000, 150000, 140000]


def _tree_beam_order(connection):
    return [canonical_beam(name) for name in
            np.atleast_1d(connection.get('\\IONS::TOP.CER.CALIBRATION.BEAM_ORDER').data())]


@pytest.mark.requires_mdsplus
@pytest.mark.parametrize('shot', VERIFICATION_SHOTS)
def test_beam_order_is_stored_with_t_suffixes_and_reads_canonically(shot):
    """The tree stores '30LT'; the canonical form drops the T and is never empty where present."""
    import MDSplus

    connection = MDSplus.Connection('atlas.gat.com')
    connection.openTree('IONS', shot)
    try:
        raw = [name.decode().strip() for name in
               connection.get('\\IONS::TOP.CER.CALIBRATION.BEAM_ORDER').data()]
    except MDSplus.MdsException:
        pytest.skip(f'shot {shot} carries no BEAM_ORDER')

    canonical = [canonical_beam(name) for name in raw]
    assert all(name is not None for name in canonical), f'{raw} has a non-beam entry'
    assert all(not name.endswith('T') for name in canonical)


@pytest.mark.requires_mdsplus
@pytest.mark.parametrize('shot', VERIFICATION_SHOTS)
def test_beamid_angle_agrees_with_the_beamgeometry_angle(shot):
    """Where the tree names a beam both ways, the two beams have the same angle."""
    import MDSplus

    connection = MDSplus.Connection('atlas.gat.com')
    connection.openTree('IONS', shot)
    try:
        order = _tree_beam_order(connection)
    except MDSplus.MdsException:
        order = list(DEFAULT_BEAM_ORDER)

    checked, disagreements = 0, []
    for sub in ('TANGENTIAL', 'VERTICAL'):
        for ch in range(1, N_CHANNELS + 1):
            base = f'\\IONS::TOP.CER.CALIBRATION.{sub}.CHANNEL{ch:02d}'
            try:
                samples = np.atleast_1d(connection.get(
                    f'\\IONS::TOP.CER.CERAUTO.{sub}.CHANNEL{ch:02d}:BEAMID').data())
                geometry = np.atleast_1d(connection.get(base + ':BEAMGEOMETRY').data())
                plasma_r = np.atleast_1d(connection.get(base + ':PLASMA_R').data())
            except MDSplus.MdsException:
                continue
            by_id = beam_angle_from_beamid(samples)
            beam, _ = viewed_beam(geometry, order, plasma_r)
            if by_id is None or beam is None:
                continue
            checked += 1
            if by_id != beam_angle_of(beam):
                disagreements.append(f'{SUB_LETTER[sub]}{ch:02d} BEAMID {by_id} BEAMGEOMETRY {beam}')

    if not checked:
        pytest.skip(f'shot {shot} carries no chord with both BEAMID and BEAMGEOMETRY')
    assert not disagreements, f'shot {shot}: {disagreements}'


def _ida_lite_hfs(shot: int) -> set:
    """Channels ida_lite calls hfs on a shot: CXRS.py load_D3D_CXRS_data, sys_channels."""
    hfs = set()
    if shot > 143000:
        hfs |= set(range(33, 37))            # T30hfs
        if shot <= 177400:
            hfs |= set(range(37, 41))        # T210hfs, removed with the 210 system
    if shot > 178344:
        hfs |= set(range(49, 57))            # T30hfs extension
    return hfs


@pytest.mark.requires_mdsplus
@pytest.mark.parametrize('shot', VERIFICATION_SHOTS)
def test_hfs_chords_match_ida_lite_on_real_shots(shot):
    """Every active 30 and 210 chord is hfs here exactly when ida_lite calls it hfs."""
    from imas_composer.fetchers import simple_load

    paths = ['charge_exchange.channel.identifier', 'charge_exchange.channel.description']
    try:
        out = simple_load(paths, shot)
    except RuntimeError as error:
        pytest.skip(f'shot {shot}: {str(error)[:100]}')
    expected = _ida_lite_hfs(shot)
    checked, mismatches = 0, []
    for identifier, name in zip(out['charge_exchange.channel.identifier'],
                                out['charge_exchange.channel.description']):
        if not identifier.startswith('T') or not name.startswith(('T30', 'T210')):
            continue
        channel = int(identifier[1:])
        checked += 1
        if name.endswith('hfs') != (channel in expected):
            mismatches.append(f'{identifier} named {name}, ida_lite hfs={channel in expected}')

    assert checked, f'shot {shot} has no 30 or 210 chord'
    assert not mismatches, f'shot {shot}: {mismatches}'
# -----------------------------------------------------------------------------
# Calibration leaf names
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('leaf,internal', [
    ('FIDUCUAL', 'FIDUCIAL'),
    ('RDSPERR', 'DISPERSION_ERR'),
    ('FIDUCIAL_ERR', 'FIDUCIAL_ERR'),
    ('LENS_PHI', 'LENS_PHI'),
    ('WAVELENGTH', 'WAVELENGTH'),
])
def test_calibration_leaves_have_their_internal_names(leaf, internal):
    assert calibration_name(leaf) == internal


def test_no_misspelt_name_survives_inside_the_composer():
    """The tree's FIDUCUAL and RDSPERR are not used anywhere inside the composer's names."""
    internal = {calibration_name(leaf) for leaf in CALIBRATION_LEAVES}

    assert 'FIDUCUAL' not in internal and 'RDSPERR' not in internal
    assert set(CALIBRATION_INTERNAL_NAMES.values()) <= internal


def test_get_calibration_returns_internal_names_and_skips_missing_leaves():
    """The accessor keys by internal name; a leaf the tree lacks is absent, not an error."""
    channels = {'TANGENTIAL': {
        1: _chan(318.1, radius=2.0, beamid=[b'030L'], leaves={
            'FIDUCUAL': np.array([121.5]),
            'RDSPERR': np.array([0.02]),
        }),
        17: _chan(318.1, radius=1.70, beamid=[b'030L']),
    }, 'VERTICAL': {}}
    composer, raw_data, _ = _resolve(MODERN_SHOT, channels, BEAM_ORDER_TREE)

    values = composer._mappers['charge_exchange'].get_calibration(MODERN_SHOT, raw_data, 'TANGENTIAL', 1)

    assert set(values) == {'LENS_PHI', 'BEAMGEOMETRY', 'PLASMA_R', 'PLASMA_PHI', 'FIDUCIAL', 'DISPERSION_ERR'}
    np.testing.assert_allclose(values['FIDUCIAL'], [121.5])
    np.testing.assert_allclose(values['DISPERSION_ERR'], [0.02])
    assert 'FIDUCUAL' not in values and 'RDSPERR' not in values


# -----------------------------------------------------------------------------
# The tree itself
# -----------------------------------------------------------------------------

@pytest.mark.requires_mdsplus
def test_every_loaded_leaf_exists_in_the_tree():
    """Each name we request from the tree is a node the tree has, under its tree spelling."""
    import MDSplus

    connection = MDSplus.Connection('atlas.gat.com')
    connection.openTree('IONS', MODERN_SHOT)
    names = np.atleast_1d(connection.get(
        'getnci("CER.CALIBRATION.TANGENTIAL.CHANNEL*:*","fullpath")').data())
    leaves = {str(name.decode() if isinstance(name, bytes) else name).split(':')[-1].strip()
              for name in names}

    missing = set(CALIBRATION_LEAVES) - leaves
    assert not missing, f'the tree has no leaf named {sorted(missing)}'


# -----------------------------------------------------------------------------
# Beam index, lens, per-beam calibration and BEAMID as integers
# -----------------------------------------------------------------------------

def test_beamid_keeps_only_the_recorded_samples_as_beam_names():
    """Blank BEAMID entries are not samples; the rest are canonical strings, '330B' for both."""
    channels = {'TANGENTIAL': {
        1: _chan(318.1, radius=1.8, beamid=[b'030L', b'030R', b'', b'330B']),
        9: _chan(346.3, radius=2.2, beamid=None),
    }, 'VERTICAL': {}}

    composed = _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE,
                                    paths=['charge_exchange.channel.beamid.data'])
    data = composed['charge_exchange.channel.beamid.data']

    assert [list(row) for row in data] == [['30L', '30R', '330B'], []]
    assert all(isinstance(name, str) for row in data for name in row)


def test_beamid_and_time_of_different_lengths_are_both_left_out():
    """A count of recorded beam samples that differs from TIME is not paired with it."""
    channels = {'TANGENTIAL': {
        1: _chan(318.1, radius=1.8, beamid=[b'030L', b'030R', b'330B'], time_length=2),
    }, 'VERTICAL': {}}
    composed = _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE,
                                    paths=['charge_exchange.channel.beamid.data',
                                           'charge_exchange.channel.beamid.time'])

    assert [list(row) for row in composed['charge_exchange.channel.beamid.data']] == [[]]
    assert [list(row) for row in composed['charge_exchange.channel.beamid.time']] == [[]]


def test_beamid_time_is_set_on_the_same_length_as_beamid():
    """TIME in seconds, one value per BEAMID sample, when the two have the same length."""
    channels = {'TANGENTIAL': {1: _chan(318.1, radius=1.8, beamid=[b'030L', b'030R', b'330B'])},
                'VERTICAL': {}}
    composed = _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE,
                                    paths=['charge_exchange.channel.beamid.data',
                                           'charge_exchange.channel.beamid.time'])
    data = composed['charge_exchange.channel.beamid.data']
    time = composed['charge_exchange.channel.beamid.time']

    assert len(data[0]) == len(time[0]) == 3


def test_lens_is_nan_for_a_channel_whose_tree_lacks_it():
    channels = {'TANGENTIAL': {
        1: _chan(318.1, radius=1.8, beamid=[b'030L'], leaves={'LENS_R': np.array([2.735])}),
        9: _chan(346.3, radius=2.2, beamid=None),
    }, 'VERTICAL': {}}

    composed = _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE,
                                    paths=['charge_exchange.channel.lens.r'])
    lens_r = np.asarray(composed['charge_exchange.channel.lens.r'], dtype=float)

    assert lens_r[0] == pytest.approx(2.735)
    assert np.isnan(lens_r[1])


def test_beam_geometry_is_per_channel_and_beam_order_wide():
    channels = {'TANGENTIAL': {1: _chan(318.1, column=2, radius=2.0, beamid=None)}, 'VERTICAL': {}}

    composed = _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE,
                                    paths=['charge_exchange.channel.beam_geometry'])
    geometry = np.asarray(composed['charge_exchange.channel.beam_geometry'], dtype=float)

    assert geometry.shape == (1, 8)
    assert geometry[0, 2] == pytest.approx(1.0)


def test_beam_geometry_with_a_different_beam_count_is_an_error():
    """A leaf not as wide as BEAM_ORDER would put its values under the wrong beams."""
    channels = {'TANGENTIAL': {1: dict(_chan(318.1, beamid=None),
                                       description={'LENS_PHI': np.array([318.1], dtype=np.float32),
                                                    'BEAMGEOMETRY': np.ones(4), 'PLASMA_R': np.ones(4)})},
                'VERTICAL': {}}

    with pytest.raises(ValueError, match='BEAM_ORDER has 8'):
        _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE,
                             paths=['charge_exchange.channel.beam_geometry'])


def test_calibration_scalars_follow_their_internal_names():
    channels = {'TANGENTIAL': {1: _chan(318.1, radius=1.8, beamid=None, leaves={
        'FIDUCUAL': np.array([121.5]), 'FIDUCIAL_ERR': np.array([0.01]),
        'DISPERSION': np.array([0.245]), 'RDSPERR': np.array([0.002]),
    })}, 'VERTICAL': {}}

    composed = _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE,
                                    paths=['charge_exchange.channel.calibration.fiducial',
                                           'charge_exchange.channel.calibration.dispersion_error'])

    assert float(composed['charge_exchange.channel.calibration.fiducial'][0]) == pytest.approx(121.5)
    assert float(composed['charge_exchange.channel.calibration.dispersion_error'][0]) == pytest.approx(0.002)


def test_beam_order_is_written_canonically():
    channels = {'TANGENTIAL': {1: _chan(318.1, radius=1.8, beamid=None)}, 'VERTICAL': {}}

    composed = _resolve_and_compose(MODERN_SHOT, channels, BEAM_ORDER_TREE,
                                    paths=['charge_exchange.beam_order'])

    assert composed['charge_exchange.beam_order'].tolist() == [
        '30L', '30R', '330L', '330R', '150L', '150R', '210L', '210R']


@pytest.mark.requires_mdsplus
@pytest.mark.parametrize('shot', VERIFICATION_SHOTS)
def test_recorded_beamid_samples_match_the_length_of_time(shot):
    """On every active channel with beam samples, the non-empty BEAMID count is the TIME length."""
    import MDSplus

    connection = MDSplus.Connection('atlas.gat.com')
    connection.openTree('IONS', shot)
    checked, mismatches = 0, []
    for sub in ('TANGENTIAL', 'VERTICAL'):
        for ch in range(1, N_CHANNELS + 1):
            base = f'\\IONS::TOP.CER.CERAUTO.{sub}.CHANNEL{ch:02d}'
            try:
                n_time = int(np.atleast_1d(connection.get(f'size({base}.TIME)').data())[0])
                samples = np.atleast_1d(connection.get(f'{base}:BEAMID').data())
            except MDSplus.MdsException:
                continue
            recorded = sum(1 for x in samples if (x.decode() if isinstance(x, bytes) else str(x)).strip())
            if recorded == 0:
                continue
            checked += 1
            if recorded != n_time:
                mismatches.append(f'{SUB_LETTER[sub]}{ch:02d} recorded {recorded} TIME {n_time}')

    assert checked, f'shot {shot} has no channel with beam samples'
    assert not mismatches, f'shot {shot}: {mismatches}'


@pytest.mark.requires_mdsplus
@pytest.mark.parametrize('shot', VERIFICATION_SHOTS)
def test_new_fields_have_consistent_shapes_on_real_shots(shot):
    """Per-beam fields have one column per BEAM_ORDER entry; BEAMID indices stay in range."""
    from imas_composer.fetchers import simple_load

    paths = ['charge_exchange.beam_order', 'charge_exchange.channel.identifier',
             'charge_exchange.channel.beam_geometry', 'charge_exchange.channel.beam_intersection.r',
             'charge_exchange.channel.beamid.data', 'charge_exchange.channel.lens.phi']
    try:
        out = simple_load(paths, shot)
    except RuntimeError as error:
        pytest.skip(f'shot {shot}: {str(error)[:100]}')
    n_beam = len(out['charge_exchange.beam_order'])
    n_channel = len(out['charge_exchange.channel.identifier'])

    geometry = np.asarray(out['charge_exchange.channel.beam_geometry'], dtype=float)
    intersection = np.asarray(out['charge_exchange.channel.beam_intersection.r'], dtype=float)
    assert geometry.shape == (n_channel, n_beam)
    assert intersection.shape == (n_channel, n_beam)

    for row in out['charge_exchange.channel.beamid.data']:
        assert all(isinstance(name, str) for name in row)
        assert all(name in ('', *out['charge_exchange.beam_order'])
                   or name.endswith('B') for name in row), row
