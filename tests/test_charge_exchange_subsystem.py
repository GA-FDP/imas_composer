"""
Tests for the CER channel subsystem (charge_exchange.channel.description).

A channel's subsystem is the lens it looks through, named in CER_LENS_SUBSYSTEMS. The
offline tests below feed synthetic LENS_PHI values through the resolve-compose loop and
need no MDSplus and no OMAS. The verification at the bottom is marked requires_mdsplus: it
re-derives the beam and the radial coverage of every lens from CALIBRATION BEAMGEOMETRY,
BEAM_ORDER and PLASMA_R -- which the mapper never reads -- and checks the table against
them.
"""
import re

import numpy as np
import pytest

from imas_composer import ImasComposer
from imas_composer.ids.charge_exchange import (
    CER_LENS_SUBSYSTEMS,
    LENS_PHI_DECIMALS,
    UNKNOWN_GEOMETRY_SUBSYSTEM,
    _cer_subsystem,
)

# Highest channel number the synthetic trees below describe.
N_CHANNELS = 56

# Two shots far enough apart that the ida_lite table this replaced grouped them differently.
OLD_SHOT = 150000
MODERN_SHOT = 200000

# Lens toroidal angles in degrees, by the name they carry. The inverse of the table.
TANGENTIAL_LENSES = {name: phi for (sub, phi), name in CER_LENS_SUBSYSTEMS.items() if sub == 'T'}
VERTICAL_LENSES = {name: phi for (sub, phi), name in CER_LENS_SUBSYSTEMS.items() if sub == 'V'}

# A toroidal angle no lens has ever been installed at.
UNKNOWN_LENS_PHI = 99.4


# -----------------------------------------------------------------------------
# The table and the naming
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('key,name', sorted(CER_LENS_SUBSYSTEMS.items()))
def test_lens_angle_names_its_subsystem(key, name):
    """Every tabled lens names the subsystem the table gives it."""
    sub = {'T': 'TANGENTIAL', 'V': 'VERTICAL'}[key[0]]

    assert _cer_subsystem(sub, key[1]) == name


@pytest.mark.parametrize('key,name', sorted(CER_LENS_SUBSYSTEMS.items()))
@pytest.mark.parametrize('noise', [-0.04, -0.01, 0.0, 0.01, 0.04])
def test_float_noise_in_the_lens_angle_does_not_split_a_lens(key, name, noise):
    """LENS_PHI is stored per channel, so chords behind one lens differ in the last bit."""
    sub = {'T': 'TANGENTIAL', 'V': 'VERTICAL'}[key[0]]

    assert _cer_subsystem(sub, key[1] + noise) == name


def test_installed_lenses_are_separated_by_more_than_the_rounding():
    """Rounding LENS_PHI may absorb float noise, but must never merge two lenses."""
    rounding = 10.0 ** -LENS_PHI_DECIMALS
    for lenses in (TANGENTIAL_LENSES, VERTICAL_LENSES):
        angles = sorted(lenses.values())
        separations = np.diff(angles)

        assert np.all(separations > rounding), f'lenses {angles} are closer than {rounding} deg'


@pytest.mark.parametrize('name', sorted(set(CER_LENS_SUBSYSTEMS.values())))
def test_subsystem_names_are_well_formed(name):
    """'{T,V}{beam angle}{view}', so that a name can be read without the table."""
    assert re.fullmatch(r'[TV]\d+[cme]', name), f'{name} is not a subsystem name'


def test_both_210_lenses_name_one_subsystem():
    """The 210 lens was re-installed 3 deg away; it is still the same view of the same beam."""
    names = {name for (_, phi), name in CER_LENS_SUBSYSTEMS.items() if phi in (160.8, 163.7)}

    assert names == {'T210c'}


def test_unknown_lens_gets_its_own_stable_group():
    """A newly installed lens groups correctly and only reads less well."""
    found = _cer_subsystem('TANGENTIAL', UNKNOWN_LENS_PHI)

    assert found == 'Tlens099'
    # Same lens, two chords: one group. A different lens: a different group.
    assert _cer_subsystem('TANGENTIAL', UNKNOWN_LENS_PHI + 0.02) == found
    assert _cer_subsystem('TANGENTIAL', UNKNOWN_LENS_PHI + 10.0) != found
    # The subsystem letter still separates the tangential and vertical systems.
    assert _cer_subsystem('VERTICAL', UNKNOWN_LENS_PHI) != found


def test_missing_lens_angle_is_not_an_error():
    """A chord with no lens in the tree must not fail the load of every other chord."""
    assert _cer_subsystem('TANGENTIAL', None) == UNKNOWN_GEOMETRY_SUBSYSTEM.format(sub='T')
    assert _cer_subsystem('VERTICAL', None) == UNKNOWN_GEOMETRY_SUBSYSTEM.format(sub='V')


# -----------------------------------------------------------------------------
# Through the resolve-compose loop
# -----------------------------------------------------------------------------

def _resolve_and_compose(shot: int, lens_angles: dict) -> dict:
    """Run the resolve-fetch-compose loop against a synthetic tree.

    Parameters
    ----------
    shot : int
        Shot number the synthetic tree is keyed on.
    lens_angles : dict
        MDSplus subsystem -> {1-based channel number: LENS_PHI in degrees}. Exactly these
        channels have data; every other channel is inactive.

    Returns
    -------
    dict
        The composed identifier and description arrays.
    """
    composer = ImasComposer()
    paths = ['charge_exchange.channel.identifier', 'charge_exchange.channel.description']

    mds_data = {}
    for sub in ('TANGENTIAL', 'VERTICAL'):
        lengths = np.zeros(N_CHANNELS, dtype=int)
        for ch, phi in lens_angles[sub].items():
            lengths[ch - 1] = 1000
            path = f'\\IONS::TOP.CER.CALIBRATION.{sub}.CHANNEL{ch:02d}:LENS_PHI'
            mds_data[(path, shot, 'IONS')] = np.array([phi], dtype=np.float32)
        mds_data[(f'getnci("CER.CERAUTO.{sub}.CHANNEL*:TIME","LENGTH")', shot, 'IONS')] = lengths

    raw_data = {}
    for _ in range(10):
        status, requirements = composer.resolve(paths, shot, raw_data)
        if all(status.values()):
            break
        for requirement in requirements:
            raw_data[requirement.as_key()] = mds_data[requirement.as_key()]
    else:
        pytest.fail(f'Could not resolve {paths} for shot {shot}')

    return composer.compose(paths, shot, raw_data)


def test_description_is_aligned_with_identifier():
    """Descriptions come back per active channel, in the order the identifiers do."""
    lens_angles = {
        'TANGENTIAL': {1: 318.1, 10: 346.3, 26: 318.1, 35: 318.1, 50: 343.5},
        'VERTICAL': {3: 314.8, 9: 331.3, 30: 331.3},
    }

    composed = _resolve_and_compose(MODERN_SHOT, lens_angles)

    assert composed['charge_exchange.channel.identifier'].tolist() == [
        'T01', 'T10', 'T26', 'T35', 'T50', 'V03', 'V09', 'V30',
    ]
    assert composed['charge_exchange.channel.description'].tolist() == [
        'T30c', 'T330e', 'T30c', 'T30c', 'T30m', 'V330m', 'V330e', 'V330e',
    ]


def test_channels_behind_one_lens_share_a_subsystem():
    """The subsystem is a partition by lens: one lens, one group, whatever the channel number."""
    lens_angles = {'TANGENTIAL': {ch: 318.1 for ch in (1, 20, 33, 56)}, 'VERTICAL': {}}

    composed = _resolve_and_compose(MODERN_SHOT, lens_angles)

    assert set(composed['charge_exchange.channel.description'].tolist()) == {'T30c'}


def test_description_does_not_depend_on_the_shot():
    """The same optics must give the same name on any shot, or calibrations stop transferring.

    The table this replaced keyed the subsystem on the channel number and the shot, so these
    two shots grouped the same channels differently.
    """
    lens_angles = {
        'TANGENTIAL': {1: 318.1, 4: 343.5, 26: 318.1, 38: 163.7},
        'VERTICAL': {5: 314.8, 25: 331.3},
    }

    old = _resolve_and_compose(OLD_SHOT, lens_angles)
    modern = _resolve_and_compose(MODERN_SHOT, lens_angles)

    assert old['charge_exchange.channel.description'].tolist() == [
        'T30c', 'T30m', 'T30c', 'T210c', 'V330m', 'V330e',
    ]
    assert (old['charge_exchange.channel.description']
            == modern['charge_exchange.channel.description']).all()


# -----------------------------------------------------------------------------
# Verification against the CER geometry the mapper never reads
# -----------------------------------------------------------------------------

# Shots covering every lens layout. BEAM_ORDER is absent from roughly one shot in six, so a
# shot that carries none is skipped rather than failed.
VERIFICATION_SHOTS = [205000, 200000, 185000, 175000, 160000, 150000, 140000]

# Radial bands of the three views, in metres, as the innermost radius at which the chords of
# a lens cross the beam. DIII-D's geometric major radius is R0 = 1.6955 m, so a 'c' view
# reaches the high field side. The bands are open between 1.70 and 2.10 m, where no lens of
# any layout falls.
VIEW_RADIUS_BANDS = {'c': (0.0, 1.70), 'm': (1.70, 2.10), 'e': (2.10, 3.00)}


def _beam_angle(beam: str) -> str:
    """Toroidal angle of a beam from its BEAM_ORDER name, e.g. '30LT' -> '30'."""
    return beam.strip().rstrip('T').rstrip('LR')


@pytest.fixture(scope='module')
def cer_geometry():
    """Beams and beam intersection radii of every lens, per shot, straight from CALIBRATION.

    Returns
    -------
    dict
        shot -> lens name -> {'beams': set of beam angles, 'radii': list of radii in m}.
        A shot carrying no BEAM_ORDER is left out; see VERIFICATION_SHOTS.
    """
    import MDSplus

    geometry = {}
    for shot in VERIFICATION_SHOTS:
        connection = MDSplus.Connection('atlas.gat.com')
        connection.openTree('IONS', shot)
        try:
            beam_order = [beam.strip().decode() for beam in
                          connection.get('\\IONS::TOP.CER.CALIBRATION.BEAM_ORDER').data()]
        except MDSplus.MdsException:
            continue

        lenses = {}
        for sub in ('TANGENTIAL', 'VERTICAL'):
            for ch in range(1, N_CHANNELS + 1):
                path = f'\\IONS::TOP.CER.CALIBRATION.{sub}.CHANNEL{ch:02d}'
                try:
                    lens_phi = float(np.atleast_1d(connection.get(path + ':LENS_PHI').data())[0])
                    beam_geometry = np.atleast_1d(connection.get(path + ':BEAMGEOMETRY').data())
                    plasma_r = np.atleast_1d(connection.get(path + ':PLASMA_R').data())
                except MDSplus.MdsException:
                    continue
                # A chord with no positive geometric factor is not calibrated against any
                # beam for this shot, so it says nothing about which beam its lens views.
                if not np.any(beam_geometry > 0):
                    continue
                viewed = int(np.argmax(beam_geometry))
                lens = lenses.setdefault(_cer_subsystem(sub, lens_phi),
                                         {'beams': set(), 'radii': []})
                lens['beams'].add(_beam_angle(beam_order[viewed]))
                lens['radii'].append(float(plasma_r[viewed]))
        geometry[shot] = lenses

    if not geometry:
        pytest.skip('no verification shot carries BEAM_ORDER')
    return geometry


@pytest.mark.requires_mdsplus
def test_every_lens_is_in_the_table(cer_geometry):
    """A lens the table does not know would be named after its angle and read poorly."""
    for shot, lenses in sorted(cer_geometry.items()):
        unknown = set(lenses) - set(CER_LENS_SUBSYSTEMS.values())

        assert not unknown, f'shot {shot} has lenses the table does not know: {sorted(unknown)}'


@pytest.mark.requires_mdsplus
def test_each_lens_views_the_beam_its_name_gives(cer_geometry):
    """The beam angle in the name, checked against BEAMGEOMETRY, which the mapper never reads."""
    for shot, lenses in sorted(cer_geometry.items()):
        for name, lens in sorted(lenses.items()):
            assert lens['beams'] == {name[1:-1]}, \
                f'{name} views beam(s) {sorted(lens["beams"])} at shot {shot}'


@pytest.mark.requires_mdsplus
def test_no_lens_reaches_inboard_of_its_view_band(cer_geometry):
    """An 'e' view must stay at the edge and an 'm' view outboard of the axis, on every shot.

    One-sided on purpose: a shot where few of a lens's chords are installed can only raise
    the innermost radius, never lower it, so only the inboard bound holds shot by shot.
    """
    for shot, lenses in sorted(cer_geometry.items()):
        for name, lens in sorted(lenses.items()):
            low, _ = VIEW_RADIUS_BANDS[name[-1]]
            innermost = min(lens['radii'])

            assert innermost >= low, \
                f'{name} reaches R = {innermost:.2f} m at shot {shot}, inboard of its band'


@pytest.mark.requires_mdsplus
def test_each_view_reaches_into_its_band(cer_geometry):
    """The deepest reach of a lens over all shots falls in the band its view letter gives."""
    deepest = {}
    for lenses in cer_geometry.values():
        for name, lens in lenses.items():
            deepest[name] = min(deepest.get(name, np.inf), min(lens['radii']))

    for name, innermost in sorted(deepest.items()):
        low, high = VIEW_RADIUS_BANDS[name[-1]]

        assert low <= innermost <= high, \
            f'{name} reaches R = {innermost:.2f} m, outside the band of view {name[-1]!r}'
