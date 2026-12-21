"""
Test the ZIPFIT core_profiles fast-ion pressure, ONETWO's beam pressure from AOT01.

OMAS maps pressure_ion_non_thermal for OMFIT_PROFS only, so the OMAS differential
test does not apply to ZIPFIT. The composed profile is checked instead against the
AOT01 nodes, fetched here on their own: its slots against GOOD_TIMES, its values
against PRESS_BEAM where the ZIPFIT and the ONETWO rho axes share a point, so that
no interpolation enters the comparison.

The module is deliberately not named test_core_profiles_* : conftest's
pytest_generate_tests fans the shared `composer` fixture across both profile trees
for modules whose name contains 'core_profiles', and this suite is ZIPFIT-only.
"""
import awkward as ak
import numpy as np
import pytest

from imas_composer.composer import ImasComposer
from imas_composer.core import NoData, Requirement
from imas_composer.fetchers import fetch_requirements
from imas_composer.ids.core_profiles_zipfit import CoreProfilesZipfitMapper
from tests.conftest import resolve_and_compose

PRESSURE = 'core_profiles.profiles_1d.pressure_ion_non_thermal'
RHO_TOR_NORM = 'core_profiles.profiles_1d.grid.rho_tor_norm'
CORE_PROFILES_TIME = 'core_profiles.time'
ONETWO_TREE = 'AOT01'

# shots with an AOT01 analysis; 201897's GOOD_TIMES skip GTIME points, so it has empty slots in between
ONETWO_SHOTS = [203877, 201897]


@pytest.fixture(scope='module')
def zipfit_composer():
    """Composer on the ZIPFIT01 / EFIT01 defaults."""
    return ImasComposer(profiles_tree='ZIPFIT01', efit_tree='EFIT01')


@pytest.fixture(scope='module', params=ONETWO_SHOTS)
def composed(request, zipfit_composer):
    """The composed fast-ion pressure, rho axis and time base of a shot, and AOT01's own nodes."""
    shot = request.param
    paths = [PRESSURE, RHO_TOR_NORM, CORE_PROFILES_TIME]
    result = resolve_and_compose(zipfit_composer, paths, shot)
    nodes = ('\\TOP.EQU:PRESS_BEAM', '\\TOP:GOOD_TIMES', '\\TOP.EQU:RHO')
    requirements = [Requirement(node, shot, ONETWO_TREE) for node in nodes]
    fetched = fetch_requirements(requirements)
    onetwo = {node: np.asarray(fetched[req.as_key()], dtype=float) for node, req in zip(nodes, requirements)}
    return result, onetwo


@pytest.mark.integration
@pytest.mark.requires_mdsplus
def test_slots_follow_the_onetwo_time_base(composed):
    """A GTIME slot holds a profile exactly when AOT01 analysed that time."""
    result, onetwo = composed
    gtime = np.asarray(result[CORE_PROFILES_TIME], dtype=float)
    onetwo_time = onetwo['\\TOP:GOOD_TIMES'] * 1e-3
    expected = np.isclose(gtime[:, None], onetwo_time[None, :], rtol=0.0, atol=1e-3).any(axis=1)
    filled = np.array([len(profile) > 0 for profile in result[PRESSURE]])
    np.testing.assert_array_equal(filled, expected)
    assert filled.sum() > 0, "no GTIME slot carries a fast-ion pressure"


@pytest.mark.integration
@pytest.mark.requires_mdsplus
def test_profile_equals_press_beam_on_shared_rho_points(composed):
    """Where the ZIPFIT rho axis hits a point of EQU:RHO the profile is PRESS_BEAM itself, in Pa."""
    result, onetwo = composed
    gtime = np.asarray(result[CORE_PROFILES_TIME], dtype=float)
    onetwo_time = onetwo['\\TOP:GOOD_TIMES'] * 1e-3
    onetwo_rho = onetwo['\\TOP.EQU:RHO']
    press_beam = onetwo['\\TOP.EQU:PRESS_BEAM']  # (rho, time), J/m^3 = Pa

    n_compared_slots = 0
    for i_time, profile in enumerate(result[PRESSURE]):
        if len(profile) == 0:
            continue
        rho = ak.to_numpy(result[RHO_TOR_NORM][i_time])
        distance = np.abs(rho[:, None] - onetwo_rho[None, :])
        zipfit_points, onetwo_points = np.nonzero(distance < 1e-9)
        assert len(zipfit_points) > 10, f"the ZIPFIT and ONETWO rho axes share only {len(zipfit_points)} points"
        i_onetwo = int(np.flatnonzero(np.abs(onetwo_time - gtime[i_time]) <= 1e-3)[0])
        np.testing.assert_allclose(
            ak.to_numpy(profile)[zipfit_points], press_beam[onetwo_points, i_onetwo], rtol=1e-12, atol=0.0,
            err_msg=f"fast-ion pressure differs from PRESS_BEAM at {gtime[i_time]:.3f} s",
        )
        n_compared_slots += 1
    assert n_compared_slots > 0


def test_missing_onetwo_analysis_is_no_data():
    """A shot without AOT01 serves the NoData of the fetch, so that a caller can tell it from an empty profile."""
    mapper = CoreProfilesZipfitMapper()
    shot = 123456
    missing = NoData("%TREE-E-FOPENR, Error opening file read-only.")
    raw_data = {
        Requirement('\\TOP.EQU:PRESS_BEAM', shot, ONETWO_TREE).as_key(): missing,
        Requirement('\\TOP:GOOD_TIMES', shot, ONETWO_TREE).as_key(): missing,
        Requirement('\\TOP.EQU:RHO', shot, ONETWO_TREE).as_key(): missing,
    }
    assert mapper._compose_pressure_ion_non_thermal(shot, raw_data) is missing
