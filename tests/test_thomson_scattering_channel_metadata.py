"""
Offline tests for the Thomson scattering channel metadata.

Covers thomson_scattering.channel.{name,description,laser_index} with synthetic
MDSplus data (no MDSplus access, no OMAS). The expected values are written out by
hand from the synthetic inputs rather than produced by the mapper.
"""
import awkward as ak
import numpy as np
import pytest

from imas_composer import ImasComposer

CALIBRATION_SHOT = 170000
# The PTNAME node entered the TS tree model at shot 187769
SHOT_WITH_PTNAME = 200000
SHOT_WITHOUT_PTNAME = 185000

METADATA_PATHS = [
    'thomson_scattering.channel.name',
    'thomson_scattering.channel.description',
    'thomson_scattering.channel.laser_index',
]


def _synthetic_mds_data(shot: int) -> dict:
    """
    Synthetic content of the ELECTRONS and TSCAL trees for one shot.

    Tangential: 3 channels on lens 0, the last one at R > 2.2 m, 2 laser pulses.
    Divertor: no channels.
    Core: 4 channels, two on lens 1 followed by two on lens 0, 3 laser pulses.
    """
    hwmap_tangential = np.zeros((3, 4), dtype=int)
    hwmap_core = np.zeros((4, 4), dtype=int)
    hwmap_core[:, 2] = [1, 1, 0, 0]

    mds_data = {
        ('.ts.BLESSED.header.calib_nums', shot, 'ELECTRONS'): np.array([CALIBRATION_SHOT, 0]),
        ('.TANGENTIAL.hwmapints', CALIBRATION_SHOT, 'TSCAL'): hwmap_tangential,
        ('.DIVERTOR.hwmapints', CALIBRATION_SHOT, 'TSCAL'): np.zeros((1, 4), dtype=int),
        ('.CORE.hwmapints', CALIBRATION_SHOT, 'TSCAL'): hwmap_core,
        ('.TS.BLESSED.TANGENTIAL:R', shot, 'ELECTRONS'): np.array([1.5, 1.9, 2.25]),
        ('.TS.BLESSED.DIVERTOR:R', shot, 'ELECTRONS'): np.array([]),
        ('.TS.BLESSED.CORE:R', shot, 'ELECTRONS'): np.array([1.94, 1.94, 1.94, 1.94]),
        ('.TS.BLESSED.TANGENTIAL:LFORDER', shot, 'ELECTRONS'): np.array([7, 8], dtype=np.int32),
        ('.TS.BLESSED.CORE:LFORDER', shot, 'ELECTRONS'): np.array([1, 2, 1], dtype=np.int32),
    }
    if shot == SHOT_WITH_PTNAME:
        # MDSplus pads the names of a system to a common width. Older shots pad with
        # uninitialised memory after a NUL terminator, newer ones with blanks; both
        # spellings occur in the tree and must decode to the same name.
        mds_data[('.TS.BLESSED.TANGENTIAL:PTNAME', shot, 'ELECTRONS')] = np.array(
            [b'TAN01\x00em 2', b'TAN02\x00\x00\x005', b'TAN03\x00r 4 ']
        )
        mds_data[('.TS.BLESSED.CORE:PTNAME', shot, 'ELECTRONS')] = np.array(
            [b'COR01  ', b'COR02  ', b'COR03  ', b'COR04  ']
        )
    return mds_data


def _resolve_and_compose(shot: int) -> tuple[dict, set]:
    """
    Run the resolve-fetch-compose loop against the synthetic trees.

    Returns the composed fields and the keys of every requirement the composer asked for.
    A requirement missing from the synthetic trees raises KeyError, like a missing node would.
    """
    composer = ImasComposer()
    mds_data = _synthetic_mds_data(shot)
    raw_data = {}
    requested_keys = set()

    for _ in range(10):
        status, requirements = composer.resolve(METADATA_PATHS, shot, raw_data)
        if all(status.values()):
            break
        for requirement in requirements:
            requested_keys.add(requirement.as_key())
            raw_data[requirement.as_key()] = mds_data[requirement.as_key()]
    else:
        pytest.fail(f"Could not resolve {METADATA_PATHS} for shot {shot}")

    return composer.compose(METADATA_PATHS, shot, raw_data), requested_keys


def test_channel_name_uses_ptname_when_available():
    """Shots that store PTNAME use it, stripped of padding, in system order."""
    composed, _ = _resolve_and_compose(SHOT_WITH_PTNAME)

    assert composed['thomson_scattering.channel.name'].tolist() == [
        'TAN01', 'TAN02', 'TAN03', 'COR01', 'COR02', 'COR03', 'COR04'
    ]


def test_channel_name_falls_back_to_generated_name():
    """Shots before PTNAME existed keep TS_{system}_r{lens}_{channel} and never request the node."""
    composed, requested_keys = _resolve_and_compose(SHOT_WITHOUT_PTNAME)

    assert composed['thomson_scattering.channel.name'].tolist() == [
        'TS_tangential_r+0_0', 'TS_tangential_r+0_1', 'TS_tangential_r+0_2',
        'TS_core_r+1_0', 'TS_core_r+1_1', 'TS_core_r+0_2', 'TS_core_r+0_3',
    ]
    assert not any('PTNAME' in mds_path for mds_path, _, _ in requested_keys)


@pytest.mark.parametrize('shot', [SHOT_WITH_PTNAME, SHOT_WITHOUT_PTNAME])
def test_channel_description_is_subsystem(shot):
    """Subsystem is system + lens, with _wide for the channel at R > 2.2 m."""
    composed, _ = _resolve_and_compose(shot)

    assert composed['thomson_scattering.channel.description'].tolist() == [
        'tangential_r+0', 'tangential_r+0', 'tangential_r+0_wide',
        'core_r+1', 'core_r+1', 'core_r+0', 'core_r+0',
    ]


@pytest.mark.parametrize('shot', [SHOT_WITH_PTNAME, SHOT_WITHOUT_PTNAME])
def test_channel_laser_index_repeats_system_lforder(shot):
    """Every channel carries the laser firing order of its own system."""
    composed, _ = _resolve_and_compose(shot)

    laser_index = composed['thomson_scattering.channel.laser_index']
    assert ak.to_list(laser_index) == [[7, 8]] * 3 + [[1, 2, 1]] * 4
    assert np.issubdtype(ak.to_numpy(laser_index[0]).dtype, np.integer)


def test_inactive_system_is_not_queried():
    """PTNAME and LFORDER are only requested for systems that have channels."""
    _, requested_keys = _resolve_and_compose(SHOT_WITH_PTNAME)

    requested_paths = {mds_path for mds_path, _, _ in requested_keys}
    assert '.TS.BLESSED.DIVERTOR:PTNAME' not in requested_paths
    assert '.TS.BLESSED.DIVERTOR:LFORDER' not in requested_paths
    assert '.TS.BLESSED.CORE:PTNAME' in requested_paths
    assert '.TS.BLESSED.CORE:LFORDER' in requested_paths


def test_masked_points_get_an_infinite_error():
    """
    DENSMASK/TEMPMASK = 0 turns the error of that point into inf; the masks are independent,
    zero errors still become inf, and a shot before the masks existed never requests them.
    """
    paths = ['thomson_scattering.channel.n_e.data_error_upper', 'thomson_scattering.channel.t_e.data_error_upper']

    def compose(shot):
        composer = ImasComposer()
        mds_data = _synthetic_mds_data(shot)
        for system, n_channels, n_pulses in (('TANGENTIAL', 3, 2), ('CORE', 4, 3)):
            base = f'.TS.BLESSED.{system}:'
            mds_data[(base + 'DENSITY_E', shot, 'ELECTRONS')] = np.full((n_channels, n_pulses), 2.0)
            mds_data[(base + 'TEMP_E', shot, 'ELECTRONS')] = np.full((n_channels, n_pulses), 3.0)
            mds_data[(base + 'DENSMASK', shot, 'ELECTRONS')] = np.ones((n_channels, n_pulses), dtype=np.int16)
            mds_data[(base + 'TEMPMASK', shot, 'ELECTRONS')] = np.ones((n_channels, n_pulses), dtype=np.int16)
        mds_data[('.TS.BLESSED.DIVERTOR:DENSITY_E', shot, 'ELECTRONS')] = np.array([])
        mds_data[('.TS.BLESSED.DIVERTOR:TEMP_E', shot, 'ELECTRONS')] = np.array([])
        # reject one density point of the tangential system and one temperature point of the core
        mds_data[('.TS.BLESSED.TANGENTIAL:DENSMASK', shot, 'ELECTRONS')][1, 0] = 0
        mds_data[('.TS.BLESSED.CORE:TEMPMASK', shot, 'ELECTRONS')][3, 2] = 0
        mds_data[('.TS.BLESSED.CORE:DENSITY_E', shot, 'ELECTRONS')][0, 1] = 0.0
        raw_data, requested = {}, set()
        for _ in range(10):
            status, requirements = composer.resolve(paths, shot, raw_data)
            if all(status.values()):
                break
            for requirement in requirements:
                requested.add(requirement.as_key()[0])
                raw_data[requirement.as_key()] = mds_data[requirement.as_key()]
        else:
            pytest.fail(f"Could not resolve {paths} for shot {shot}")
        composed = composer.compose(paths, shot, raw_data)
        return ak.to_list(composed[paths[0]]), ak.to_list(composed[paths[1]]), requested

    inf = np.inf
    density_error, temperature_error, requested = compose(SHOT_WITH_PTNAME)
    assert density_error == [[2.0, 2.0], [inf, 2.0], [2.0, 2.0], [2.0, inf, 2.0]] + [[2.0, 2.0, 2.0]] * 3
    assert temperature_error == [[3.0, 3.0]] * 3 + [[3.0, 3.0, 3.0]] * 3 + [[3.0, 3.0, inf]]
    assert '.TS.BLESSED.CORE:DENSMASK' in requested and '.TS.BLESSED.DIVERTOR:DENSMASK' not in requested

    density_error, temperature_error, requested = compose(SHOT_WITHOUT_PTNAME)
    assert density_error == [[2.0, 2.0]] * 3 + [[2.0, inf, 2.0]] + [[2.0, 2.0, 2.0]] * 3
    assert temperature_error == [[3.0, 3.0]] * 3 + [[3.0, 3.0, 3.0]] * 4
    assert not any('MASK' in path for path in requested)
