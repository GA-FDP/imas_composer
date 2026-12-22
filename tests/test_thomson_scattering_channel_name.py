"""
Tests for thomson_scattering.channel.name, the subsystem of each channel.

The offline tests run the composer against synthetic MDSplus data, with the expected
values written out by hand from the synthetic inputs rather than produced by the mapper.
The requires_mdsplus test checks the subsystems of a real shot.
"""
import numpy as np
import pytest

from imas_composer import ImasComposer
from imas_composer.fetchers import simple_load

SHOT = 200000
CALIBRATION_SHOT = 170000
NAME_PATH = 'thomson_scattering.channel.name'


def _synthetic_mds_data(shot: int) -> dict:
    """
    Synthetic content of the ELECTRONS and TSCAL trees for one shot.

    Tangential: 3 channels on lens 0, the last one at R > 2.2 m.
    Divertor: no channels.
    Core: 4 channels, two on lens 1 followed by two on lens -1.
    """
    hwmap_core = np.zeros((4, 4), dtype=int)
    hwmap_core[:, 2] = [1, 1, -1, -1]
    return {
        ('.ts.BLESSED.header.calib_nums', shot, 'ELECTRONS'): np.array([CALIBRATION_SHOT, 0]),
        ('.TANGENTIAL.hwmapints', CALIBRATION_SHOT, 'TSCAL'): np.zeros((3, 4), dtype=int),
        ('.DIVERTOR.hwmapints', CALIBRATION_SHOT, 'TSCAL'): np.zeros((1, 4), dtype=int),
        ('.CORE.hwmapints', CALIBRATION_SHOT, 'TSCAL'): hwmap_core,
        ('.TS.BLESSED.TANGENTIAL:R', shot, 'ELECTRONS'): np.array([1.5, 1.9, 2.25]),
        ('.TS.BLESSED.DIVERTOR:R', shot, 'ELECTRONS'): np.array([]),
        ('.TS.BLESSED.CORE:R', shot, 'ELECTRONS'): np.array([1.94, 1.94, 1.94, 1.94]),
    }


def _resolve_and_compose(shot: int) -> np.ndarray:
    """Resolve and compose channel.name; a requirement missing from the synthetic trees raises KeyError."""
    composer = ImasComposer()
    mds_data = _synthetic_mds_data(shot)
    raw_data = {}
    for _ in range(10):
        status, requirements = composer.resolve([NAME_PATH], shot, raw_data)
        if all(status.values()):
            break
        for requirement in requirements:
            raw_data[requirement.as_key()] = mds_data[requirement.as_key()]
    else:
        pytest.fail(f'Could not resolve {NAME_PATH} for shot {shot}')
    return composer.compose([NAME_PATH], shot, raw_data)[NAME_PATH]


def test_name_is_the_subsystem():
    """System and lens, with _wide for the channel at R > 2.2 m; the empty divertor has no channels."""
    assert _resolve_and_compose(SHOT).tolist() == [
        'tangential_r+0', 'tangential_r+0', 'tangential_r+0_wide',
        'core_r+1', 'core_r+1', 'core_r-1', 'core_r-1',
    ]


@pytest.mark.requires_mdsplus
def test_subsystems_of_a_real_shot():
    """202161 has both core lenses, two divertor lenses and the tangential system, one name per channel."""
    out = simple_load([NAME_PATH, 'thomson_scattering.channel.position.r'], 202161)
    names = out[NAME_PATH]
    radius = np.asarray(out['thomson_scattering.channel.position.r'], dtype=float)

    assert len(names) == len(radius)
    assert set(names) == {'core_r+0', 'core_r+1', 'divertor_r+1', 'divertor_r-1', 'tangential_r+0'}
    assert all(name.endswith('_wide') == (r > 2.2) for name, r in zip(names, radius))
