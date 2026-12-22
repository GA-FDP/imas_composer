"""
Tests for the CER fields IDA groups and weights channels by: channel.name (the subsystem),
channel.spectrum.processed_line.{label, radiance} and channel.ion.n_i.error.

A subsystem is '{T,V}{beam angle}{view}'. The offline tests feed synthetic MDSplus data through
the resolve-compose loop, with expected values written out by hand; they need no MDSplus and no
OMAS. The tests marked requires_mdsplus check the rules and the units against the tree on real shots.
"""
import numpy as np
import pytest

from imas_composer import ImasComposer
from imas_composer.core import Requirement
from imas_composer.fetchers import fetch_requirements, simple_load
from imas_composer.ids.charge_exchange import (
    CER_LENS_VIEWS,
    SUBSYSTEM_LEAVES,
    _cer_subsystem,
    _lens_entry,
    canonical_beam,
)

N_CHANNELS = 56
N_BEAMS = 8
SHOT = 200000
BEAM_ORDER_TREE = ['30LT', '30RT', '330LT', '330RT', '150LT', '150RT', '210LT', '210RT']
VERIFICATION_SHOTS = [205000, 200000, 185000, 175000, 160000, 150000, 140000]
NAME_PATH = 'charge_exchange.channel.name'
N_I_ERROR_PATH = 'charge_exchange.channel.ion.n_i.error'
N_I_DATA_PATH = 'charge_exchange.channel.ion.n_i.data'
IMPDENS_PATH = '\\IONS::TOP.IMPDENS.CERAUTO.IMPDENS'


# -----------------------------------------------------------------------------
# Subsystem naming rules
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('key', sorted(CER_LENS_VIEWS))
def test_lens_names_its_beam_and_view(key):
    """Each tabled lens gives the beam and view in the table, and is its own nearest entry."""
    letter, phi = key
    sub = 'TANGENTIAL' if letter == 'T' else 'VERTICAL'
    angle, view = CER_LENS_VIEWS[key]

    assert _lens_entry(letter, phi) == CER_LENS_VIEWS[key]
    assert _cer_subsystem(sub, phi, angle) == f'{letter}{angle}{view}'


@pytest.mark.parametrize('noise', [-2.0, -0.04, 0.0, 0.04, 2.0])
def test_a_few_degrees_of_calibration_do_not_move_a_chord_to_another_lens(noise):
    assert _cer_subsystem('TANGENTIAL', 318.1 + noise, '30') == 'T30c'


@pytest.mark.parametrize('lens_phi,match', [(99.4, 'add the lens to CER_LENS_VIEWS'), (None, 'no LENS_PHI')])
def test_unknown_or_missing_lens_is_an_error(lens_phi, match):
    with pytest.raises(ValueError, match=match):
        _cer_subsystem('TANGENTIAL', lens_phi, '30')


@pytest.mark.parametrize('sub,lens_phi,angle,beam_radius,expected', [
    ('TANGENTIAL', 318.1, '330', None, 'T330c'),     # the beam comes from BEAMGEOMETRY, not the lens
    ('TANGENTIAL', 318.1, '30', 1.62, 'T30hfs'),
    ('TANGENTIAL', 318.1, '30', 1.68, 'T30c'),
    ('TANGENTIAL', 318.1, '30', None, 'T30c'),       # no PLASMA_R at the viewed beam: not hfs
    ('TANGENTIAL', 343.5, '30', 1.60, 'T30hfs'),     # hfs overrides the mid-radius view
    ('TANGENTIAL', 163.7, '210', 1.35, 'T210hfs'),
    ('TANGENTIAL', 346.3, '30', 1.20, 'T30e'),       # the 330 optics head keeps its edge view
    ('TANGENTIAL', 346.3, '330', 1.20, 'T330e'),
    ('VERTICAL', 314.8, '330', 1.20, 'V330c'),
    ('VERTICAL', 331.3, '330', 1.20, 'V330e'),
])
def test_subsystem_rules(sub, lens_phi, angle, beam_radius, expected):
    assert _cer_subsystem(sub, lens_phi, angle, beam_radius=beam_radius) == expected


@pytest.mark.parametrize('name,expected', [
    (b'030L', '30L'), ('30LT', '30L'), ('330RT', '330R'), ('210B', '210B'),
    (b'', None), ('', None), ('garbage', None), (None, None),
])
def test_canonical_beam_drops_the_T_and_the_leading_zeros(name, expected):
    assert canonical_beam(name) == expected


# -----------------------------------------------------------------------------
# Synthetic tree
# -----------------------------------------------------------------------------

def _chan(lens_phi, column=0, radius=1.8, leaves=None, lineid=b'C VI 8-7',
          density=(2.0e17, 3.0e17), density_err=(1.0e16, 2.0e16), radiance=(4.0e16, 5.0e16)):
    """Synthetic description of one active channel.

    column is the BEAMGEOMETRY column of the beam the chord views, radius PLASMA_R there (m).
    leaves replaces the default CALIBRATION leaves LENS_PHI, BEAMGEOMETRY, PLASMA_R and WAVELENGTH.
    """
    geometry = np.zeros(N_BEAMS)
    geometry[column] = 1.0
    plasma_r = np.full(N_BEAMS, 2.0)
    plasma_r[column] = radius
    calibration = {
        'LENS_PHI': np.array([lens_phi], dtype=np.float32),
        'BEAMGEOMETRY': geometry,
        'PLASMA_R': plasma_r,
        'WAVELENGTH': np.array([5290.5]),   # held by the tree, never needed by these fields
    }
    return {'calibration': calibration if leaves is None else leaves, 'lineid': lineid,
            'density': np.array(density), 'density_err': np.array(density_err),
            'radiance': np.array(radiance)}


def _synthetic_tree(shot: int, channels: dict, beam_order=None) -> dict:
    """MDSplus-shaped data for one shot, keyed as the composer requests it.

    channels: MDSplus subsystem -> {1-based channel: _chan(...)}; exactly these channels are active.
    beam_order: BEAM_ORDER as stored, or None for a shot whose tree holds none.
    """
    data = {}
    array_order, indices, impdens, impdens_err = [], [0], [], []
    for sub, members in channels.items():
        time_lengths = np.zeros(N_CHANNELS, dtype=int)
        leaf_names, leaf_lengths = [], []
        for ch, spec in sorted(members.items()):
            time_lengths[ch - 1] = 1000
            for leaf, value in spec['calibration'].items():
                name = f'\\IONS::TOP.CER.CALIBRATION.{sub}.CHANNEL{ch:02d}:{leaf}'
                leaf_names.append(name.encode())
                leaf_lengths.append(np.atleast_1d(value).size)
                data[(name, shot, 'IONS')] = np.atleast_1d(value)
            data[(f'\\IONS::TOP.CER.CALIBRATION.{sub}.CHANNEL{ch:02d}:LINEID', shot, 'IONS')] = spec['lineid']
            intensity = f'\\IONS::TOP.CER.CERAUTO.{sub}.CHANNEL{ch:02d}.INTENSITY'
            data[(intensity, shot, 'IONS')] = spec['radiance']
            # the tree stores the time in float32 ms
            data[(f'dim_of({intensity}, 0)', shot, 'IONS')] = np.linspace(
                1000.0, 2000.0, spec['radiance'].size, dtype=np.float32
            )
            array_order.append(f'{sub[0:4]}{ch}'.encode())
            indices.append(indices[-1] + spec['density'].size)
            impdens.append(spec['density'])
            impdens_err.append(spec['density_err'])
        data[(f'getnci("CER.CERAUTO.{sub}.CHANNEL*:TIME","LENGTH")', shot, 'IONS')] = time_lengths
        data[(f'getnci("CER.CALIBRATION.{sub}.CHANNEL*:*","LENGTH")', shot, 'IONS')] = np.array(leaf_lengths, int)
        data[(f'getnci("CER.CALIBRATION.{sub}.CHANNEL*:*","fullpath")', shot, 'IONS')] = np.array(
            leaf_names, dtype=object)
    data[('\\IONS::TOP.CER.CALIBRATION.ARRAY_ORDER', shot, 'IONS')] = np.array(array_order, dtype=object)
    data[('\\IONS::TOP.IMPDENS.CERAUTO.INDECIES', shot, 'IONS')] = np.array(indices)
    data[(IMPDENS_PATH, shot, 'IONS')] = np.concatenate(impdens)
    data[('\\IONS::TOP.IMPDENS.CERAUTO.ERR_IMPDENS', shot, 'IONS')] = np.concatenate(impdens_err)
    data[('getnci("CER.CALIBRATION.BEAM_ORDER","LENGTH")', shot, 'IONS')] = np.array(
        [0 if beam_order is None else len(beam_order)])
    if beam_order is not None:
        data[('\\IONS::TOP.CER.CALIBRATION.BEAM_ORDER', shot, 'IONS')] = np.array(
            [name.encode() for name in beam_order], dtype=object)
    return data


def _resolve_and_compose(paths, channels, beam_order=None, shot=SHOT):
    """Resolve and compose paths against a synthetic tree.

    Returns the composed fields, the requested keys and the raw data. A requirement missing from the
    synthetic tree raises KeyError, like a missing node would.
    """
    composer = ImasComposer()
    tree = _synthetic_tree(shot, channels, beam_order)
    raw_data, requested = {}, set()
    for _ in range(10):
        status, requirements = composer.resolve(paths, shot, raw_data)
        if all(status.values()):
            break
        for requirement in requirements:
            requested.add(requirement.as_key())
            raw_data[requirement.as_key()] = tree[requirement.as_key()]
    else:
        pytest.fail(f'Could not resolve {paths} for shot {shot}')
    return composer.compose(paths, shot, raw_data), requested, raw_data


def _names(channels, beam_order=BEAM_ORDER_TREE) -> list:
    composed, _, _ = _resolve_and_compose([NAME_PATH], channels, beam_order)
    return composed[NAME_PATH].tolist()


# -----------------------------------------------------------------------------
# channel.name: the subsystem
# -----------------------------------------------------------------------------

def test_name_uses_the_radius_at_the_viewed_beam():
    channels = {
        'TANGENTIAL': {
            1: _chan(318.1, column=0, radius=1.60),    # hfs
            10: _chan(346.3, column=2, radius=2.20),   # edge
            17: _chan(318.1, column=0, radius=1.70),   # core
            26: _chan(163.7, column=6, radius=1.80),   # core 210
            50: _chan(318.1, column=0, radius=1.50),   # hfs
        },
        'VERTICAL': {
            3: _chan(314.8, column=2, radius=1.90),
            30: _chan(331.3, column=2, radius=2.25),
        },
    }

    assert _names(channels) == ['T30hfs', 'T330e', 'T30c', 'T210c', 'T30hfs', 'V330c', 'V330e']


@pytest.mark.parametrize('beam_order,column,expected', [
    (BEAM_ORDER_TREE, 2, 'T330c'),   # the tree's '330LT', read canonically
    (None, 2, 'T330c'),              # no BEAM_ORDER: ['30L', '30R', '330L', '330R']
    (BEAM_ORDER_TREE, 6, 'T210c'),
])
def test_beamgeometry_names_the_beam_even_when_the_lens_says_otherwise(beam_order, column, expected):
    """The 318.1 deg lens views the 30 beam; a chord behind it whose BEAMGEOMETRY says otherwise follows BEAMGEOMETRY."""
    channels = {'TANGENTIAL': {1: _chan(318.1, column=column, radius=2.2)}, 'VERTICAL': {}}

    assert _names(channels, beam_order) == [expected]


def test_a_chord_without_beamgeometry_takes_its_lens_angle():
    channels = {'TANGENTIAL': {1: _chan(346.3, leaves={'LENS_PHI': np.array([346.3], dtype=np.float32)})},
                'VERTICAL': {}}

    assert _names(channels) == ['T330e']


def test_unknown_lens_is_an_error_not_no_data():
    """No requested leaf is NoData, so the error is raised instead of being reported as NoData."""
    channels = {'TANGENTIAL': {1: _chan(99.4)}, 'VERTICAL': {}}

    with pytest.raises(ValueError, match='add the lens to CER_LENS_VIEWS'):
        _names(channels)


def test_name_requests_only_the_subsystem_leaves_of_active_channels():
    channels = {'TANGENTIAL': {1: _chan(318.1), 17: _chan(318.1, radius=1.7)}, 'VERTICAL': {3: _chan(314.8)}}

    _, requested, _ = _resolve_and_compose([NAME_PATH], channels, BEAM_ORDER_TREE)
    leaves = {path.split(':')[-1] for path, _, _ in requested if path.startswith('\\IONS::TOP.CER.CALIBRATION.')
              and 'CHANNEL' in path}

    assert leaves == set(SUBSYSTEM_LEAVES)
    assert not any('INTENSITY' in path or 'IMPDENS' in path or 'LINEID' in path for path, _, _ in requested)


# -----------------------------------------------------------------------------
# channel.spectrum.processed_line: the line LINEID names and its radiance
# -----------------------------------------------------------------------------

def test_processed_line_label_and_radiance():
    channels = {'TANGENTIAL': {1: _chan(318.1, lineid=b'C VI 8-7', radiance=(4.0e16, 5.0e16, 6.0e16))},
                'VERTICAL': {3: _chan(314.8, lineid=b'He II 4-3', radiance=(1.0e16, 2.0e16))}}
    paths = ['charge_exchange.channel.spectrum.processed_line.label',
             'charge_exchange.channel.spectrum.processed_line.radiance.data',
             'charge_exchange.channel.spectrum.processed_line.radiance.time']

    composed, _, _ = _resolve_and_compose(paths, channels)

    assert composed[paths[0]].tolist() == [[['C VI (8-7)']], [['He II (4-3)']]]
    assert composed[paths[1]].tolist() == [[[[4.0e16, 5.0e16, 6.0e16]]], [[[1.0e16, 2.0e16]]]]
    assert composed[paths[2]].tolist() == [[[[1.0, 1.5, 2.0]]], [[[1.0, 2.0]]]]


# -----------------------------------------------------------------------------
# channel.ion.n_i.error: [statistical, systematic]
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('shot,channel,relative', [
    (200000, 4, 0.25),    # behind the damaged mirror
    (200000, 1, 0.05),
    (199605, 4, 0.05),    # the shot ranges are exclusive
    (203000, 25, 0.05),   # between the two damaged ranges
    (205000, 25, 0.25),
])
def test_n_i_error_adds_the_damaged_mirror_term(shot, channel, relative):
    channels = {'TANGENTIAL': {channel: _chan(318.1, density=(2.0e17, 3.0e17), density_err=(1.0e16, 2.0e16))},
                'VERTICAL': {}}

    composed, _, _ = _resolve_and_compose([N_I_ERROR_PATH], channels, shot=shot)

    statistical, systematic = composed[N_I_ERROR_PATH].tolist()[0][0]
    assert statistical == [1.0e16, 2.0e16]
    assert systematic == pytest.approx([2.0e17 * relative, 3.0e17 * relative])


def test_non_positive_n_i_error_components_are_masked_to_inf():
    """As for t_i.error, each component is masked on its own: no weight rather than a division by zero."""
    channels = {'TANGENTIAL': {1: _chan(318.1, density=(0.0, 3.0e17), density_err=(1.0e16, 0.0))},
                'VERTICAL': {}}

    composed, _, _ = _resolve_and_compose([N_I_ERROR_PATH], channels)

    statistical, systematic = composed[N_I_ERROR_PATH].tolist()[0][0]
    assert statistical == [1.0e16, np.inf]
    assert systematic == [np.inf, pytest.approx(1.5e16)]


@pytest.mark.parametrize('paths', [[N_I_DATA_PATH, N_I_ERROR_PATH], [N_I_ERROR_PATH, N_I_DATA_PATH]])
def test_n_i_error_does_not_depend_on_compose_order(paths):
    """n_i.data masks non-positive densities to inf; it must not do so in the IMPDENS that n_i.error reads."""
    channels = {'TANGENTIAL': {1: _chan(318.1, density=(-1.0e16, 3.0e17))}, 'VERTICAL': {}}

    composed, _, raw_data = _resolve_and_compose(paths, channels)

    assert composed[N_I_ERROR_PATH].tolist()[0][0][1] == [np.inf, pytest.approx(1.5e16)]
    assert raw_data[(IMPDENS_PATH, SHOT, 'IONS')].tolist() == [-1.0e16, 3.0e17]


# -----------------------------------------------------------------------------
# Against the tree on real shots
# -----------------------------------------------------------------------------

def _fetch(shot: int, paths: list) -> list:
    """Fetch TDI expressions from the IONS tree of a shot through the composer's fetch backend."""
    requirements = [Requirement(path, shot, 'IONS') for path in paths]
    fetched = fetch_requirements(requirements)
    return [fetched[requirement.as_key()] for requirement in requirements]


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
    out = simple_load(['charge_exchange.channel.identifier', NAME_PATH], shot)
    expected = _ida_lite_hfs(shot)
    checked, mismatches = 0, []
    for identifier, name in zip(out['charge_exchange.channel.identifier'], out[NAME_PATH]):
        if not identifier.startswith('T') or not name.startswith(('T30', 'T210')):
            continue
        checked += 1
        if name.endswith('hfs') != (int(identifier[1:]) in expected):
            mismatches.append(f'{identifier} named {name}, ida_lite hfs={int(identifier[1:]) in expected}')

    assert checked, f'shot {shot} has no 30 or 210 chord'
    assert not mismatches, f'shot {shot}: {mismatches}'


@pytest.mark.requires_mdsplus
def test_every_subsystem_leaf_exists_in_the_tree():
    """Each leaf the subsystem reads is a node the tree has."""
    names, = _fetch(SHOT, ['getnci("CER.CALIBRATION.TANGENTIAL.CHANNEL*:*","fullpath")'])
    leaves = {(name.decode() if isinstance(name, bytes) else str(name)).split(':')[-1].strip()
              for name in np.atleast_1d(names)}

    assert set(SUBSYSTEM_LEAVES) <= leaves


@pytest.mark.requires_mdsplus
@pytest.mark.parametrize('shot', [202161, 185000])
def test_radiance_is_stored_as_a_radiance_on_the_t_i_time_base(shot):
    """INTENSITY is in ph/s/m^2/sr, the units of processed_line.radiance, and shares TEMP's time base."""
    base = '\\IONS::TOP.CER.CERAUTO.TANGENTIAL.CHANNEL01'
    units, radiance_time, temp_time = _fetch(shot, [f'units_of({base}.INTENSITY)',
                                                    f'dim_of({base}.INTENSITY, 0)', f'dim_of({base}.TEMP, 0)'])

    assert (units.decode() if isinstance(units, bytes) else str(units)).strip() == 'ph/s/m**2/sr'
    np.testing.assert_array_equal(radiance_time, temp_time)
