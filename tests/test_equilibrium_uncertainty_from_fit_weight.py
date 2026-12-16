"""
Test recovering a constraint's uncertainty from the fitting weight EFIT stored for it.

Shots before roughly 2016 leave MEASUREMENTS.SIGMPI and SIGSIL empty while writing FWTMP2 and FWTSI as usual.
The weight is the inverse of the uncertainty -- FWTMP2 * SIGMPI and FWTSI * SIGSIL are 1.0 on every active entry
of shot 200000 -- so the uncertainty is recovered exactly rather than assumed.

Expected values are hand-computed literals, not taken from the mapper.
"""
import numpy as np
import pytest

from imas_composer.core import NoData, Requirement
from imas_composer.ids.equilibrium import EquilibriumMapper

SHOT = 163303
GTIME = [1000.0, 1020.0]
MTIME = GTIME
# (n_time, n_channel); the 0 marks a channel EFIT did not fit
FWTMP2 = [[4.0, 0.0, 2.0], [8.0, 1.0, 0.0]]
EXPECTED_UNCERTAINTY = [[0.25, np.inf, 0.5], [0.125, 1.0, np.inf]]


@pytest.fixture
def mapper():
    return EquilibriumMapper()


def make_raw_data(mapper, sigmpi, fwtmp2=FWTMP2):
    def key(path):
        return Requirement(path, SHOT, mapper.efit_tree).as_key()

    def as_value(value):
        return value if isinstance(value, NoData) else np.asarray(value, dtype=float)

    return {
        key(f"{mapper.geqdsk_node}.GTIME"): np.asarray(GTIME, dtype=float),
        key(f"{mapper.measurements_node}.MTIME"): np.asarray(MTIME, dtype=float),
        key(f"{mapper.measurements_node}.SIGMPI"): as_value(sigmpi),
        key(f"{mapper.measurements_node}.FWTMP2"): as_value(fwtmp2),
    }


def test_uncertainty_is_the_inverse_of_the_weight(mapper):
    raw_data = make_raw_data(mapper, sigmpi=NoData("%TREE-E-NODATA"))
    error = mapper._compose_bpol_probe_measured_error_upper(SHOT, raw_data)
    np.testing.assert_allclose(error, EXPECTED_UNCERTAINTY, rtol=1e-12)


def test_unfitted_channel_becomes_an_infinite_uncertainty(mapper):
    """A weight of 0 means EFIT did not fit the channel; infinity is the exact 'carries no information'."""
    error = mapper._compose_bpol_probe_measured_error_upper(SHOT, make_raw_data(mapper, NoData("%TREE-E-NODATA")))
    assert np.isinf(error[0][1])
    assert np.isinf(error[1][2])
    assert np.all(np.isfinite(np.delete(np.asarray(error).ravel(), [1, 5])))


def test_no_nan_is_produced(mapper):
    error = np.asarray(mapper._compose_bpol_probe_measured_error_upper(
        SHOT, make_raw_data(mapper, NoData("%TREE-E-NODATA"))))
    assert not np.any(np.isnan(error)), "a division by zero leaked into the result"


def test_stored_uncertainty_is_preferred(mapper):
    stored = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    error = mapper._compose_bpol_probe_measured_error_upper(SHOT, make_raw_data(mapper, sigmpi=stored))
    np.testing.assert_allclose(error, stored, rtol=1e-12)


def test_missing_weight_raises(mapper):
    raw_data = make_raw_data(mapper, sigmpi=NoData("%TREE-E-NODATA"), fwtmp2=NoData("%TREE-E-NODATA"))
    with pytest.raises(ValueError, match="fitting weight it could be recovered from"):
        mapper._compose_bpol_probe_measured_error_upper(SHOT, raw_data)
