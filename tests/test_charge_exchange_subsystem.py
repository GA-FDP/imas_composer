"""
Tests for the CER channel subsystem (charge_exchange.channel.description).

A subsystem is '{T,V}{beam angle}{view}'. The offline tests feed synthetic LENS_PHI and BEAMID
values through the resolve-compose loop and need no MDSplus and no OMAS. The tests marked
requires_mdsplus check the lens table against the BEAMID the tree carries on real shots.
"""
import numpy as np
import pytest

from imas_composer import ImasComposer
from imas_composer.ids.charge_exchange import (
    CER_LENS_VIEWS,
    HFS_FIRST_CHANNEL,
    LENS_PHI_DECIMALS,
    UNKNOWN_GEOMETRY_SUBSYSTEM,
    _beam_angle_from_beamid,
    _cer_subsystem,
)

# Highest channel number the synthetic trees below describe.
N_CHANNELS = 56

SUB_LETTER = {'TANGENTIAL': 'T', 'VERTICAL': 'V'}
MODERN_SHOT = 200000


# -----------------------------------------------------------------------------
# Naming, offline
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('key,expected', sorted(CER_LENS_VIEWS.items()))
def test_lens_names_its_beam_and_view(key, expected):
    """Without BEAMID a channel takes the angle and view of its lens."""
    letter, phi = key
    sub = 'TANGENTIAL' if letter == 'T' else 'VERTICAL'
    angle, view = expected

    assert _cer_subsystem(sub, phi, channel=1) == f'{letter}{angle}{view}'


@pytest.mark.parametrize('phi', [-0.04, -0.01, 0.0, 0.01, 0.04])
def test_float_noise_in_lens_angle_does_not_split_a_lens(phi):
    """LENS_PHI is stored per channel, so chords behind one lens differ in the last bit."""
    assert _cer_subsystem('TANGENTIAL', 318.1 + phi, channel=1) == 'T30c'


def test_lens_angles_are_separated_by_more_than_the_rounding():
    """Rounding may absorb float noise but must never merge two lenses."""
    rounding = 10.0 ** -LENS_PHI_DECIMALS
    for letter in 'TV':
        angles = sorted(phi for (l, phi) in CER_LENS_VIEWS if l == letter)
        separations = np.diff(angles)

        assert np.all(separations > rounding), f'{letter} lenses {angles} are too close'


@pytest.mark.parametrize('sub,phi,channel,expected', [
    # Tangential 30: core and mid-radius lenses, hfs from HFS_FIRST_CHANNEL on
    ('TANGENTIAL', 318.1, 3, 'T30c'),
    ('TANGENTIAL', 343.5, 6, 'T30m'),
    ('TANGENTIAL', 318.1, 17, 'T30hfs'),
    ('TANGENTIAL', 343.5, 21, 'T30hfs'),
    # Tangential 210: one lens, so only its hfs chords differ
    ('TANGENTIAL', 163.7, 26, 'T210hfs'),
    # Tangential 330: the single optics head, edge, and never hfs
    ('TANGENTIAL', 346.3, 12, 'T330e'),
    ('TANGENTIAL', 346.3, 45, 'T330e'),
    # Vertical 330: core or edge by lens position, never hfs
    ('VERTICAL', 314.8, 30, 'V330c'),
    ('VERTICAL', 331.3, 3, 'V330e'),
])
def test_names_follow_the_agreed_rules(sub, phi, channel, expected):
    assert _cer_subsystem(sub, phi, channel) == expected


@pytest.mark.parametrize('channel', range(1, N_CHANNELS + 1))
def test_hfs_starts_at_the_first_channel_of_the_assumption(channel):
    """The hfs assumption: tangential 30 and 210 chords numbered from HFS_FIRST_CHANNEL are hfs."""
    core_30 = _cer_subsystem('TANGENTIAL', 318.1, channel)
    core_210 = _cer_subsystem('TANGENTIAL', 163.7, channel)

    if channel >= HFS_FIRST_CHANNEL:
        assert core_30 == 'T30hfs' and core_210 == 'T210hfs'
    else:
        assert core_30 == 'T30c' and core_210 == 'T210c'


@pytest.mark.parametrize('channel', range(1, N_CHANNELS + 1))
def test_hfs_never_applies_to_330_or_vertical(channel):
    """No hfs group exists for the 330 optics head or for the vertical system."""
    assert _cer_subsystem('TANGENTIAL', 346.3, channel) == 'T330e'
    assert _cer_subsystem('VERTICAL', 314.8, channel) == 'V330c'
    assert _cer_subsystem('VERTICAL', 331.3, channel) == 'V330e'


def test_beamid_angle_overrides_the_lens_angle():
    """The beam the tree says a chord views names it, even when its lens says otherwise."""
    assert _cer_subsystem('TANGENTIAL', 318.1, channel=1, beam_angle='330') == 'T330c'


def test_beamid_angle_still_drives_the_hfs_assumption():
    """A chord whose BEAMID names the 30 beam is hfs from HFS_FIRST_CHANNEL on, from any lens."""
    assert _cer_subsystem('TANGENTIAL', 343.5, channel=20, beam_angle='30') == 'T30hfs'


def test_edge_view_is_kept_even_when_beamid_disagrees_with_the_lens():
    """The 330 optics head is an edge view by construction; a stray BEAMID does not move it."""
    assert _cer_subsystem('TANGENTIAL', 346.3, channel=20, beam_angle='30') == 'T30e'


def test_unknown_lens_gets_its_own_group():
    """A newly installed lens groups correctly and only reads less well."""
    found = _cer_subsystem('TANGENTIAL', 99.4, channel=1)

    assert found == 'Tlens099'
    assert _cer_subsystem('TANGENTIAL', 99.42, channel=1) == found
    assert _cer_subsystem('VERTICAL', 99.4, channel=1) != found


def test_missing_lens_angle_is_not_an_error():
    """A chord with no lens in the tree must not fail the load of every other chord."""
    assert _cer_subsystem('TANGENTIAL', None, channel=1) == UNKNOWN_GEOMETRY_SUBSYSTEM.format(sub='T')
    assert _cer_subsystem('VERTICAL', None, channel=1) == UNKNOWN_GEOMETRY_SUBSYSTEM.format(sub='V')


# -----------------------------------------------------------------------------
# BEAMID time traces
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('samples,expected', [
    ([b'030L', b'030R', b''], '30'),
    ([b'330B'], '330'),
    (['210L', '210R', '210L'], '210'),
    ([b''], None),
    ([], None),
    (['garbage'], None),
])
def test_beam_angle_from_beamid(samples, expected):
    assert _beam_angle_from_beamid(samples) == expected


def test_side_letter_does_not_split_a_beam():
    """L and R alternate within a shot; the subsystem must not follow them."""
    samples = [b'030L'] * 5 + [b'030R'] * 3

    assert _beam_angle_from_beamid(samples) == '30'


# -----------------------------------------------------------------------------
# Through the resolve-compose loop, with a synthetic tree
# -----------------------------------------------------------------------------

def _synthetic_tree(shot: int, channels: dict) -> dict:
    """MDSplus-shaped data for a shot with the given channels.

    Parameters
    ----------
    shot : int
        Shot number the synthetic tree is keyed on.
    channels : dict
        MDSplus subsystem -> {1-based channel: (LENS_PHI, BEAMID samples or None)}.
        None for the samples means the BEAMID node is absent for that channel; an empty list
        means it is present but carries no samples.

    Returns
    -------
    dict
        Requirement key -> value, as fetch_requirements would return it.
    """
    data = {}
    for sub, members in channels.items():
        time_lengths = np.zeros(N_CHANNELS, dtype=int)
        beamid_names, beamid_lengths = [], []
        for ch, (lens_phi, samples) in sorted(members.items()):
            time_lengths[ch - 1] = 1000
            data[(f'\\IONS::TOP.CER.CALIBRATION.{sub}.CHANNEL{ch:02d}:LENS_PHI', shot, 'IONS')] = (
                np.array([lens_phi], dtype=np.float32)
            )
            if samples is None:
                continue
            name = f'\\IONS::TOP.CER.CERAUTO.{sub}.CHANNEL{ch:02d}:BEAMID'
            beamid_names.append(name.encode())
            beamid_lengths.append(len(samples))
            data[(name, shot, 'IONS')] = np.array(samples, dtype=object)
        data[(f'getnci("CER.CERAUTO.{sub}.CHANNEL*:TIME","LENGTH")', shot, 'IONS')] = time_lengths
        data[(f'getnci("CER.CERAUTO.{sub}.CHANNEL*:BEAMID","LENGTH")', shot, 'IONS')] = np.array(
            beamid_lengths, dtype=int
        )
        data[(f'getnci("CER.CERAUTO.{sub}.CHANNEL*:BEAMID","fullpath")', shot, 'IONS')] = np.array(
            beamid_names, dtype=object
        )
    return data


def _resolve_and_compose(shot: int, channels: dict) -> dict:
    """Run the resolve-fetch-compose loop against a synthetic tree."""
    composer = ImasComposer()
    paths = ['charge_exchange.channel.identifier', 'charge_exchange.channel.description']
    tree = _synthetic_tree(shot, channels)

    raw_data = {}
    for _ in range(10):
        status, requirements = composer.resolve(paths, shot, raw_data)
        if all(status.values()):
            break
        for requirement in requirements:
            raw_data[requirement.as_key()] = tree[requirement.as_key()]
    else:
        pytest.fail(f'Could not resolve {paths} for shot {shot}')

    return composer.compose(paths, shot, raw_data)


def test_description_uses_beamid_and_is_aligned_with_identifier():
    """Descriptions come back per active channel, in the order the identifiers do."""
    channels = {
        'TANGENTIAL': {
            1: (318.1, [b'030L', b'030R']),
            10: (346.3, [b'330L']),
            26: (163.7, [b'210L']),
            50: (318.1, [b'030L']),
        },
        'VERTICAL': {
            3: (314.8, [b'330R']),
            30: (331.3, None),
        },
    }

    composed = _resolve_and_compose(MODERN_SHOT, channels)

    assert composed['charge_exchange.channel.identifier'].tolist() == [
        'T01', 'T10', 'T26', 'T50', 'V03', 'V30',
    ]
    assert composed['charge_exchange.channel.description'].tolist() == [
        'T30c', 'T330e', 'T210hfs', 'T30hfs', 'V330c', 'V330e',
    ]


def test_shot_without_beamid_falls_back_to_the_lens():
    """Older shots carry no BEAMID; the lens still names the subsystem and nothing fails."""
    channels = {
        'TANGENTIAL': {1: (318.1, None), 4: (343.5, None), 9: (346.3, None)},
        'VERTICAL': {5: (314.8, None)},
    }

    composed = _resolve_and_compose(MODERN_SHOT, channels)

    assert composed['charge_exchange.channel.description'].tolist() == [
        'T30c', 'T30m', 'T330e', 'V330c',
    ]


def test_beamid_node_with_no_samples_falls_back_to_the_lens():
    """A BEAMID node that exists but holds no beam sample must not blank the angle."""
    channels = {'TANGENTIAL': {1: (318.1, []), 9: (346.3, [b''])}, 'VERTICAL': {}}

    composed = _resolve_and_compose(MODERN_SHOT, channels)

    assert composed['charge_exchange.channel.description'].tolist() == ['T30c', 'T330e']


def test_beamid_is_read_per_channel_on_a_mixed_shot():
    """Some channels carry BEAMID and some do not; each is named from what it has."""
    channels = {
        'TANGENTIAL': {1: (318.1, [b'030L']), 4: (343.5, None), 17: (318.1, [b'030R'])},
        'VERTICAL': {},
    }

    composed = _resolve_and_compose(MODERN_SHOT, channels)

    assert composed['charge_exchange.channel.description'].tolist() == [
        'T30c', 'T30m', 'T30hfs',
    ]


# -----------------------------------------------------------------------------
# Verification against the tree
# -----------------------------------------------------------------------------

VERIFICATION_SHOTS = [205000, 200000, 185000, 175000, 160000, 150000, 140000]


@pytest.mark.requires_mdsplus
@pytest.mark.parametrize('shot', VERIFICATION_SHOTS)
def test_beamid_agrees_with_the_lens_table(shot):
    """Where the tree names a beam for a chord, it is the beam the lens table gives its lens."""
    import MDSplus

    connection = MDSplus.Connection('atlas.gat.com')
    connection.openTree('IONS', shot)
    checked, disagreements = 0, []
    for sub in ('TANGENTIAL', 'VERTICAL'):
        letter = SUB_LETTER[sub]
        for ch in range(1, N_CHANNELS + 1):
            try:
                lens_phi = float(np.atleast_1d(
                    connection.get(f'\\IONS::TOP.CER.CALIBRATION.{sub}.CHANNEL{ch:02d}:LENS_PHI').data())[0])
                samples = np.atleast_1d(
                    connection.get(f'\\IONS::TOP.CER.CERAUTO.{sub}.CHANNEL{ch:02d}:BEAMID').data())
            except Exception:
                continue
            angle = _beam_angle_from_beamid(samples)
            key = (letter, round(lens_phi, LENS_PHI_DECIMALS))
            if angle is None or key not in CER_LENS_VIEWS:
                continue
            checked += 1
            if angle != CER_LENS_VIEWS[key][0]:
                disagreements.append(f'{letter}{ch:02d} lens {key[1]} views {angle}')

    assert checked, f'shot {shot} carries no BEAMID to check'
    assert not disagreements, f'shot {shot}: {disagreements}'
