"""
Test the summary IDS power balance terms.

The four terms (NBI, ECH, ohmic, core radiated) come from four MDSplus trees that
are digitised independently, so each carries its own time base.  These tests pin
down the three things that a wrong mapping gets silently wrong:

  - the unit the node is stored in (only PINJ is not already in W),
  - the ms -> s conversion of the time base,
  - the pairing of a value with its time after non-finite samples are dropped.

Most of them compose from hand-built raw_data rather than from MDSplus, which is
what `ImasComposer` is designed to allow (see DEVELOPMENT_PRINCIPLES.md,
"Separation of Concerns").  The expected numbers are written out here instead of
being read from POWER_SIGNALS, so that a change to the mapper's own table fails
these tests rather than being confirmed by them.
"""
import numpy as np
import pytest

from imas_composer import ImasComposer, NoData
from imas_composer.ids.summary import POWER_SIGNALS

from tests.conftest import REFERENCE_SHOT


SHOT = 200000

# Factor from the stored MDSplus unit to the W that IMAS asks for, by IDS path.
# PINJ is in kW; every other node is already in W.
EXPECTED_TO_WATTS = {
    "summary.heating_current_drive.power_launched_nbi": 1e3,
    "summary.heating_current_drive.power_launched_ec": 1.0,
    "summary.global_quantities.power_ohm": 1.0,
    "summary.global_quantities.power_radiated_inside_lcfs": 1.0,
}

POWER_PATHS = sorted(POWER_SIGNALS)


def resolve_requirements(composer, ids_paths, shot=SHOT):
    """Every requirement the given paths need, with no data fetched."""
    _, requirements = composer.resolve(list(ids_paths), shot, {})
    return requirements


def compose_with(values, times, ids_prefix, composer=None, shot=SHOT):
    """Compose one power term from a hand-built raw_data.

    Args:
        values: Samples to serve for the power node, in its stored MDSplus unit.
        times: Samples to serve for its time base, in ms.
        ids_prefix: IDS path without the .value/.time leaf.
        composer: Composer to use, so that an EFIT run id can be exercised.
        shot: Shot to compose for.

    Returns:
        (value, time) as the composer returns them.
    """
    composer = composer or ImasComposer()
    fields = [f"{ids_prefix}.value", f"{ids_prefix}.time"]
    raw_data = {}
    for requirement in resolve_requirements(composer, fields, shot):
        served = times if requirement.mds_path.startswith("dim_of") else values
        raw_data[requirement.as_key()] = np.asarray(served, dtype=float)
    composed = composer.compose(fields, shot, raw_data)
    return composed[f"{ids_prefix}.value"], composed[f"{ids_prefix}.time"]


@pytest.mark.parametrize("ids_prefix", POWER_PATHS)
def test_every_power_term_is_published_as_value_and_time(ids_prefix, composer):
    """Both leaves of each term are supported fields, so a consumer can pair them."""
    supported = composer.get_supported_fields("summary")
    assert f"{ids_prefix}.value" in supported
    assert f"{ids_prefix}.time" in supported


@pytest.mark.parametrize("ids_prefix", POWER_PATHS)
def test_power_value_is_converted_to_watts(ids_prefix):
    """The stored unit reaches IMAS as W.  Getting PINJ's kW wrong is a factor of 1000."""
    stored = [0.0, 1.5, 4.0]
    value, _ = compose_with(stored, [1000.0, 1100.0, 1200.0], ids_prefix)
    np.testing.assert_allclose(value, np.array(stored) * EXPECTED_TO_WATTS[ids_prefix])


@pytest.mark.parametrize("ids_prefix", POWER_PATHS)
def test_power_time_is_converted_to_seconds(ids_prefix):
    """MDSplus serves the time base in ms; IMAS wants s."""
    _, time = compose_with([1.0, 2.0, 3.0], [1500.0, 2500.0, 3500.0], ids_prefix)
    np.testing.assert_allclose(time, [1.5, 2.5, 3.5])


@pytest.mark.parametrize("ids_prefix", POWER_PATHS)
def test_zero_and_negative_samples_are_kept(ids_prefix):
    """
    Nothing is dropped for being non-positive, unlike tau_energy.

    Zero is the normal value of every heating term before its source turns on, and
    the bolometer inversion returns a slightly negative core power when its baseline
    is over-subtracted.  Dropping those would shorten the trace exactly where it looks
    least suspicious, and would leave the inference without the samples that say the
    heating was off.
    """
    stored = [-0.5, 0.0, 2.0]
    value, time = compose_with(stored, [1000.0, 2000.0, 3000.0], ids_prefix)
    np.testing.assert_allclose(value, np.array(stored) * EXPECTED_TO_WATTS[ids_prefix])
    np.testing.assert_allclose(time, [1.0, 2.0, 3.0])


@pytest.mark.parametrize("ids_prefix", POWER_PATHS)
def test_non_finite_samples_are_dropped_from_both_leaves(ids_prefix):
    """
    A NaN is removed from the value and from its time, so the two stay paired.

    Masking only one of them would shift every later sample onto the wrong time
    without changing either array's dtype or any single number, which no consumer
    can detect.
    """
    value, time = compose_with(
        [1.0, np.nan, 3.0, np.inf, 5.0], [1000.0, 2000.0, 3000.0, 4000.0, 5000.0], ids_prefix
    )
    np.testing.assert_allclose(value, np.array([1.0, 3.0, 5.0]) * EXPECTED_TO_WATTS[ids_prefix])
    np.testing.assert_allclose(time, [1.0, 3.0, 5.0])


@pytest.mark.parametrize("ids_prefix", POWER_PATHS)
def test_a_non_finite_time_drops_its_sample(ids_prefix):
    """A sample whose timestamp is unusable cannot be binned, so it goes too."""
    value, time = compose_with([1.0, 2.0, 3.0], [1000.0, np.nan, 3000.0], ids_prefix)
    np.testing.assert_allclose(value, np.array([1.0, 3.0]) * EXPECTED_TO_WATTS[ids_prefix])
    np.testing.assert_allclose(time, [1.0, 3.0])


@pytest.mark.parametrize("ids_prefix", POWER_PATHS)
def test_a_time_base_of_the_wrong_length_is_rejected(ids_prefix):
    """
    Value and time of different lengths cannot be paired and must not be truncated.

    numpy would happily mask the shorter one against the longer one's mask or
    broadcast, so this has to be checked explicitly.
    """
    with pytest.raises(ValueError, match="time base"):
        compose_with([1.0, 2.0, 3.0], [1000.0, 2000.0], ids_prefix)


@pytest.mark.parametrize("ids_prefix", POWER_PATHS)
def test_a_missing_node_composes_to_no_data(ids_prefix):
    """
    A shot without one of these signals yields NoData, not an exception.

    The terms are optional by nature -- an ohmic-only shot has no PINJ, and the
    bolometer inversion is not run for every shot -- so a consumer has to be able to
    treat one missing term as zero rather than losing the whole power balance.
    """
    composer = ImasComposer()
    no_data = NoData("%TREE-E-NODATA, No data available for this node")
    fields = [f"{ids_prefix}.value", f"{ids_prefix}.time"]
    raw_data = {req.as_key(): no_data for req in resolve_requirements(composer, fields)}

    composed = composer.compose(fields, SHOT, raw_data)
    assert composed[f"{ids_prefix}.value"] is no_data
    assert composed[f"{ids_prefix}.time"] is no_data


def test_power_ohm_follows_the_efit_run_id():
    """
    Only the ohmic power is keyed by the EFIT run id.

    A run-id EFIT (CAKE) stores its reconstruction under shot + run id, so taking its
    ohmic power from the plain shot would quietly mix two reconstructions.  The other
    three terms come from trees keyed by the plain shot and must not be shifted with it.
    """
    composer = ImasComposer(efit_tree="EFIT", efit_run_id="02")
    fields = [f"{prefix}.value" for prefix in POWER_PATHS]

    shots_by_tree = {req.treename: req.shot for req in resolve_requirements(composer, fields)}

    assert shots_by_tree["EFIT"] == 20000002
    assert shots_by_tree["NB"] == SHOT
    assert shots_by_tree["RF"] == SHOT
    assert shots_by_tree["SPECTROSCOPY"] == SHOT


def test_power_ohm_follows_the_efit_tree():
    """The ohmic power comes from the configured reconstruction, not from a fixed tree."""
    requirements = resolve_requirements(
        ImasComposer(efit_tree="EFIT02"), ["summary.global_quantities.power_ohm.value"]
    )
    assert {req.treename for req in requirements} == {"EFIT02"}
    assert all("EFIT02::TOP.RESULTS.CONFINEMENT.POWER:POH" in req.mds_path for req in requirements)


# --------------------------------------------------------------- against MDSplus
# Plausible DIII-D ranges for a whole shot, in W. Wide on purpose: these catch a unit
# error (a factor of 1e3 or 1e6) or a sign flip, not a calibration drift.
#
# Set from the raw nodes on shots 200000, 202161, 203321, 203886, 204601 and 204602:
#   PINJ          0 .. 3175-11190 kW   -> 0 .. 1.1e7 W  (kW confirmed: as W it would be 11 kW)
#   ECHPWRC       -5.6e4 .. 3.0e6 W
#   POH           -1.8e5 .. 1.1e6 W
#   POWER_CORE    5.2e3 .. 5.0e6 W
# The lower bounds are NOT zero: the ECH and bolometer digitizers sit on a slightly
# negative baseline on every shot looked at, and the EFIT ohmic power goes negative too.
# That is the case test_zero_and_negative_samples_are_kept exists for -- masking it the
# way tau_energy masks its non-positive values would silently shorten these traces.
PLAUSIBLE_RANGE = {
    "summary.heating_current_drive.power_launched_nbi": (-1.0e5, 3.0e7),
    "summary.heating_current_drive.power_launched_ec": (-1.0e6, 1.0e7),
    "summary.global_quantities.power_ohm": (-1.0e7, 1.0e7),
    "summary.global_quantities.power_radiated_inside_lcfs": (-1.0e6, 2.0e7),
}


@pytest.mark.integration
@pytest.mark.requires_mdsplus
@pytest.mark.parametrize("ids_prefix", POWER_PATHS)
def test_power_term_against_mdsplus(ids_prefix):
    """
    The real signal composes to a finite trace in W on a seconds time base.

    A term that is absent for the reference shot comes back as NoData and is skipped;
    this test is about the units and the pairing of the terms that are there.
    """
    from imas_composer.fetchers import simple_load

    fields = [f"{ids_prefix}.value", f"{ids_prefix}.time"]
    result = simple_load(fields, REFERENCE_SHOT)
    value, time = result[fields[0]], result[fields[1]]
    if isinstance(value, NoData):
        pytest.skip(f"{ids_prefix} is not filled for shot {REFERENCE_SHOT}: {value}")

    assert len(value) == len(time), f"{len(value)} values against {len(time)} times"
    assert np.all(np.isfinite(value)) and np.all(np.isfinite(time))
    # A DIII-D shot is under 100 s; a time base still in ms would be in the thousands.
    assert np.max(time) < 100.0, f"{ids_prefix}.time max = {np.max(time):.1f}, still in ms?"
    assert np.all(np.diff(time) > 0), f"{ids_prefix}.time is not monotonically increasing"

    low, high = PLAUSIBLE_RANGE[ids_prefix]
    assert low <= np.min(value) and np.max(value) <= high, (
        f"{ids_prefix}.value spans [{np.min(value):.3g}, {np.max(value):.3g}] W, "
        f"outside the plausible DIII-D range [{low:.3g}, {high:.3g}] W -- a unit error?"
    )
