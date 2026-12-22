"""
Test summary.global_quantities.li, the li_3 of the real-time EFIT.

The things a wrong mapping gets silently wrong:

  - the tree: li must come from EFITRT1 at the plain shot number, whatever EFIT
    tree and run id the composer is configured with,
  - the ms -> s conversion of ATIME,
  - the pairing of value and time after the samples the real-time EFIT did not
    reconstruct (li_3 = 0) are dropped.

The expected numbers are written out here, not computed with the mapper's helpers.
"""
import numpy as np
import pytest

from imas_composer import ImasComposer
from imas_composer.fetchers import simple_load
from tests.conftest import REFERENCE_SHOT

SHOT = 200000
FIELDS = ["summary.global_quantities.li.value", "summary.global_quantities.li.time"]


def compose_with(li3, atime, composer=None):
    """Compose li from a hand-built raw_data.

    Args:
        li3: Samples to serve for AEQDSK.LI3.
        atime: Samples to serve for AEQDSK.ATIME, in ms.
        composer: Composer to use, so that the EFIT configuration can be varied.

    Returns:
        (value, time) as the composer returns them.
    """
    composer = composer or ImasComposer()
    _, requirements = composer.resolve(FIELDS, SHOT, {})
    raw_data = {}
    for requirement in requirements:
        served = atime if requirement.mds_path.endswith("ATIME") else li3
        raw_data[requirement.as_key()] = np.asarray(served, dtype=float)
    composed = composer.compose(FIELDS, SHOT, raw_data)
    return composed[FIELDS[0]], composed[FIELDS[1]]


def test_li_is_published_as_value_and_time(composer):
    """Both leaves are supported fields, so a consumer can pair them."""
    supported = composer.get_supported_fields("summary")
    assert set(FIELDS) <= set(supported)


@pytest.mark.parametrize(
    "composer_kwargs",
    [{}, {"efit_tree": "EFIT02"}, {"efit_tree": "EFIT", "efit_run_id": "02"}],
)
def test_li_comes_from_the_realtime_efit_at_the_plain_shot(composer_kwargs):
    """
    The configured EFIT does not move li.

    Taking li from an offline run would bring back the dependency on it that this
    field exists to avoid, and a run id would shift it onto another shot number.
    """
    _, requirements = ImasComposer(**composer_kwargs).resolve(FIELDS, SHOT, {})
    assert {(req.treename, req.shot) for req in requirements} == {("EFITRT1", SHOT)}
    assert {req.mds_path for req in requirements} == {
        r"\EFITRT1::TOP.RESULTS.AEQDSK.LI3",
        r"\EFITRT1::TOP.RESULTS.AEQDSK.ATIME",
    }


def test_li_time_is_converted_to_seconds():
    """ATIME is stored in ms; IMAS wants s."""
    _, time = compose_with([0.8, 0.9, 1.0], [1500.0, 2500.0, 3500.0])
    np.testing.assert_allclose(time, [1.5, 2.5, 3.5])


@pytest.mark.parametrize(
    "li3, atime, expected_li3, expected_time",
    [
        # li_3 = 0 marks a slice the real-time EFIT did not reconstruct
        ([0.0, 0.8, 0.9, 0.0], [100.0, 200.0, 300.0, 400.0], [0.8, 0.9], [0.2, 0.3]),
        # non-finite values go with their time, and a non-finite time with its value
        ([0.8, np.nan, 0.9, 1.0], [100.0, 200.0, 300.0, np.nan], [0.8, 0.9], [0.1, 0.3]),
        # a large li_3 during the current quench is kept: it is not a missing value
        ([0.8, 8.6], [100.0, 200.0], [0.8, 8.6], [0.1, 0.2]),
    ],
)
def test_dropped_samples_leave_value_and_time_paired(li3, atime, expected_li3, expected_time):
    """Masking only one leaf would shift every later sample onto the wrong time."""
    value, time = compose_with(li3, atime)
    np.testing.assert_allclose(value, expected_li3)
    np.testing.assert_allclose(time, expected_time)


def test_a_time_base_of_the_wrong_length_is_rejected():
    """Value and time of different lengths cannot be paired and must not be truncated."""
    with pytest.raises(ValueError, match="time base"):
        compose_with([0.8, 0.9, 1.0], [100.0, 200.0])


@pytest.mark.integration
@pytest.mark.requires_mdsplus
def test_li_against_mdsplus():
    """The real signal composes to a plausible li_3 trace on a seconds time base."""
    result = simple_load(FIELDS, REFERENCE_SHOT)
    value, time = result[FIELDS[0]], result[FIELDS[1]]

    assert len(value) == len(time), f"{len(value)} values against {len(time)} times"
    # A DIII-D shot is under 100 s; a time base still in ms would be in the thousands.
    assert np.max(time) < 100.0, f"li.time max = {np.max(time):.1f}, still in ms?"
    assert np.all(np.diff(time) > 0), "li.time is not monotonically increasing"
    # li_3 of a DIII-D flat top is 0.5 .. 1.5; the median catches a wrong node, the
    # positivity the mask.
    assert np.all(value > 0)
    assert 0.5 < np.median(value) < 1.5, f"median li_3 = {np.median(value):.3g}"
