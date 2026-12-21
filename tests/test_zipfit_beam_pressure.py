"""
Test the ZIPFIT core_profiles fast-ion pressure, ONETWO's beam pressure from the
AOT tree of the ZIPFIT tree: AOT01 for ZIPFIT01, AOT02 for ZIPFIT02.

OMAS maps pressure_ion_non_thermal for OMFIT_PROFS only, so the OMAS differential
test does not apply to ZIPFIT. The composed profile is checked instead against the
AOT nodes, fetched here on their own: its slots against GOOD_TIMES, its values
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
ONETWO_NODES = ('\\TOP.EQU:PRESS_BEAM', '\\TOP:GOOD_TIMES', '\\TOP.EQU:RHO')
# (ZIPFIT tree, the ONETWO analysis that runs on its equilibrium and profiles)
ZIPFIT_ONETWO_TREES = [('ZIPFIT01', 'AOT01'), ('ZIPFIT02', 'AOT02')]

PROFILES_TREE_IGNORED = pytest.mark.xfail(
    strict=True,
    reason=(
        "pre-existing on main 48393bc: ImasComposer passes profiles_tree to IDSFactory, but CoreProfilesZipfitMapper "
        "takes zipfit_tree, so profiles_tree='ZIPFIT02' builds a ZIPFIT01 mapper, which reads AOT01"
    ),
)

# 203877: AOT02 equals AOT01. 201897: AOT02 runs on EFIT02 and has 147 GOOD_TIMES, AOT01 282, and both skip GTIME
# points, so filled and empty slots alternate.
ONETWO_CASES = [
    pytest.param(('ZIPFIT01', 'AOT01', 203877), id='ZIPFIT01-203877'),
    pytest.param(('ZIPFIT01', 'AOT01', 201897), id='ZIPFIT01-201897'),
    pytest.param(('ZIPFIT02', 'AOT02', 203877), id='ZIPFIT02-203877'),
    pytest.param(('ZIPFIT02', 'AOT02', 201897), id='ZIPFIT02-201897', marks=PROFILES_TREE_IGNORED),
]


@pytest.fixture(scope='module', params=ONETWO_CASES)
def composed(request):
    """The composed fast-ion pressure, rho axis and time base of a shot, and its AOT tree's own nodes."""
    zipfit_tree, onetwo_tree, shot = request.param
    composer = ImasComposer(profiles_tree=zipfit_tree, efit_tree='EFIT01')
    paths = [PRESSURE, RHO_TOR_NORM, CORE_PROFILES_TIME]
    result = resolve_and_compose(composer, paths, shot)
    requirements = [Requirement(node, shot, onetwo_tree) for node in ONETWO_NODES]
    fetched = fetch_requirements(requirements)
    onetwo = {node: np.asarray(fetched[req.as_key()], dtype=float) for node, req in zip(ONETWO_NODES, requirements)}
    return result, onetwo


@pytest.mark.integration
@pytest.mark.requires_mdsplus
def test_slots_follow_the_onetwo_time_base(composed):
    """A GTIME slot holds a profile exactly when the AOT tree analysed that time."""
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


@pytest.mark.parametrize('zipfit_tree, onetwo_tree', ZIPFIT_ONETWO_TREES)
def test_mapper_reads_the_aot_tree_of_its_zipfit_tree(zipfit_tree, onetwo_tree):
    """Every ONETWO requirement of the mapper is in the AOT tree that belongs to its ZIPFIT tree."""
    mapper = CoreProfilesZipfitMapper(zipfit_tree=zipfit_tree)
    names = ('_onetwo_beam_pressure', '_onetwo_time', '_onetwo_rho')
    requirements = [
        requirement
        for name in names
        for requirement in mapper.specs[f'core_profiles.profiles_1d.{name}'].static_requirements
    ]
    assert [requirement.mds_path for requirement in requirements] == list(ONETWO_NODES)
    assert {requirement.treename for requirement in requirements} == {onetwo_tree}


@pytest.mark.parametrize(
    'zipfit_tree, onetwo_tree',
    [
        pytest.param('ZIPFIT01', 'AOT01', id='ZIPFIT01'),
        pytest.param('ZIPFIT02', 'AOT02', id='ZIPFIT02', marks=PROFILES_TREE_IGNORED),
    ],
)
def test_composer_requests_the_aot_tree_of_its_profiles_tree(zipfit_tree, onetwo_tree):
    """The caller names only the ZIPFIT tree; the fast-ion pressure is fetched from its AOT tree."""
    composer = ImasComposer(profiles_tree=zipfit_tree)
    _, requirements = composer.resolve([PRESSURE], 203877, {})
    trees = {requirement.treename for requirement in requirements if requirement.mds_path in ONETWO_NODES}
    assert trees == {onetwo_tree}


def test_unknown_zipfit_tree_is_rejected():
    """A ZIPFIT tree without a known ONETWO analysis fails at construction, not at the first fetch."""
    with pytest.raises(ValueError, match='ZIPFIT03'):
        CoreProfilesZipfitMapper(zipfit_tree='ZIPFIT03')


@pytest.mark.parametrize('zipfit_tree, onetwo_tree', ZIPFIT_ONETWO_TREES)
def test_missing_onetwo_analysis_is_no_data(zipfit_tree, onetwo_tree):
    """A shot without its AOT tree serves the fetch's NoData, so that a caller can tell it from an empty profile."""
    mapper = CoreProfilesZipfitMapper(zipfit_tree=zipfit_tree)
    shot = 123456
    missing = NoData("%TREE-E-FOPENR, Error opening file read-only.")
    raw_data = {Requirement(node, shot, onetwo_tree).as_key(): missing for node in ONETWO_NODES}
    assert mapper._compose_pressure_ion_non_thermal(shot, raw_data) is missing
