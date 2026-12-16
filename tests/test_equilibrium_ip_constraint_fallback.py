"""
Test the fallback uncertainty of the Ip constraint for shots whose EFIT trees store none.

Shots before roughly 2016 have an empty MEASUREMENTS.SIGPASMA and MEASUREMENTS.FWTPASMA in every EFIT tree, while
MEASUREMENTS.PLASMA is written as usual, so the Ip constraint used to come back as NoData and take the whole
equilibrium mapping down with it. The mapper then assumes EquilibriumMapper.IP_FALLBACK_RELATIVE_UNCERTAINTY of the
absolute measured current instead.

The expected values here are written out as literals computed by hand from the inputs, not by calling the mapper.
"""
import numpy as np
import pytest

from imas_composer.core import NoData, Requirement
from imas_composer.ids.equilibrium import EquilibriumMapper

SHOT = 163303

# One MEASUREMENTS row per GTIME, so the time filtering is the identity and the arithmetic stays readable.
GTIME = [1000.0, 1020.0, 1040.0]
MTIME = GTIME
# [A]; the third slice is negative to pin down that the fallback does not depend on the sign convention.
PLASMA = [1.0e6, 5.0e5, -2.0e6]
# 3% of |PLASMA|, by hand
EXPECTED_UNCERTAINTY = [3.0e4, 1.5e4, 6.0e4]
# 1 / EXPECTED_UNCERTAINTY, by hand
EXPECTED_WEIGHT = [1.0 / 3.0e4, 1.0 / 1.5e4, 1.0 / 6.0e4]


@pytest.fixture
def mapper():
    return EquilibriumMapper()


def make_raw_data(mapper, sigpasma, fwtpasma, plasma=PLASMA, gtime=GTIME, mtime=MTIME):
    """Fetched requirements of the Ip constraint, with NoData standing in for an empty node."""

    def as_value(value):
        return value if isinstance(value, NoData) else np.asarray(value, dtype=float)

    def key(path):
        return Requirement(path, SHOT, mapper.efit_tree).as_key()

    return {
        key(f"{mapper.geqdsk_node}.GTIME"): np.asarray(gtime, dtype=float),
        key(f"{mapper.measurements_node}.MTIME"): np.asarray(mtime, dtype=float),
        key(f"{mapper.measurements_node}.PLASMA"): as_value(plasma),
        key(f"{mapper.measurements_node}.SIGPASMA"): as_value(sigpasma),
        key(f"{mapper.measurements_node}.FWTPASMA"): as_value(fwtpasma),
    }


def test_fallback_relative_uncertainty_is_three_percent():
    """The value EFIT itself assumed on every slice of shot 200000, in both EFIT01 and EFIT02."""
    assert EquilibriumMapper.IP_FALLBACK_RELATIVE_UNCERTAINTY == 0.03


def test_uncertainty_falls_back_to_a_fraction_of_the_measured_current(mapper):
    raw_data = make_raw_data(mapper, sigpasma=NoData("%TREE-E-NODATA"), fwtpasma=NoData("%TREE-E-NODATA"))
    uncertainty = mapper._compose_ip_measured_error_upper(SHOT, raw_data)
    np.testing.assert_allclose(uncertainty, EXPECTED_UNCERTAINTY, rtol=1e-12)


def test_weight_falls_back_to_the_inverse_of_that_uncertainty(mapper):
    raw_data = make_raw_data(mapper, sigpasma=NoData("%TREE-E-NODATA"), fwtpasma=NoData("%TREE-E-NODATA"))
    weight = mapper._compose_ip_weight(SHOT, raw_data)
    np.testing.assert_allclose(weight, EXPECTED_WEIGHT, rtol=1e-12)


def test_fallback_weight_is_the_exact_inverse_of_the_fallback_uncertainty(mapper):
    """EFIT's own FWTPASMA == 1 / SIGPASMA; a consumer that divides by the weight must get the uncertainty back."""
    raw_data = make_raw_data(mapper, sigpasma=NoData("%TREE-E-NODATA"), fwtpasma=NoData("%TREE-E-NODATA"))
    uncertainty = mapper._compose_ip_measured_error_upper(SHOT, raw_data)
    weight = mapper._compose_ip_weight(SHOT, raw_data)
    np.testing.assert_allclose(weight * uncertainty, np.ones(len(GTIME)), rtol=1e-12)


@pytest.mark.parametrize("missing", ["sigpasma", "fwtpasma"])
def test_stored_values_are_preferred_over_the_fallback(mapper, missing):
    """A tree that has the node must be passed through untouched, even if the other one is empty."""
    stored_uncertainty = [1.0e4, 2.0e4, 3.0e4]
    stored_weight = [1.0e-4, 2.0e-4, 3.0e-4]
    raw_data = make_raw_data(
        mapper,
        sigpasma=NoData("%TREE-E-NODATA") if missing == "sigpasma" else stored_uncertainty,
        fwtpasma=NoData("%TREE-E-NODATA") if missing == "fwtpasma" else stored_weight,
    )
    if missing == "sigpasma":
        np.testing.assert_allclose(mapper._compose_ip_weight(SHOT, raw_data), stored_weight, rtol=1e-12)
    else:
        np.testing.assert_allclose(mapper._compose_ip_measured_error_upper(SHOT, raw_data), stored_uncertainty,
                                   rtol=1e-12)


def test_time_filtering_still_applies_to_the_fallback(mapper):
    """MTIME carries slices that GTIME does not, so the fallback must be indexed like every other constraint."""
    raw_data = make_raw_data(
        mapper,
        sigpasma=NoData("%TREE-E-NODATA"),
        fwtpasma=NoData("%TREE-E-NODATA"),
        plasma=[1.0e6, 9.9e9, 5.0e5, 9.9e9, -2.0e6],
        gtime=GTIME,
        mtime=[1000.0, 1010.0, 1020.0, 1030.0, 1040.0],
    )
    np.testing.assert_allclose(
        mapper._compose_ip_measured_error_upper(SHOT, raw_data), EXPECTED_UNCERTAINTY, rtol=1e-12)


def test_missing_current_raises_instead_of_inventing_an_uncertainty(mapper):
    raw_data = make_raw_data(
        mapper, sigpasma=NoData("%TREE-E-NODATA"), fwtpasma=NoData("%TREE-E-NODATA"),
        plasma=NoData("%TREE-E-NODATA"),
    )
    with pytest.raises(ValueError, match="no Ip constraint"):
        mapper._compose_ip_weight(SHOT, raw_data)


def test_zero_current_raises_instead_of_an_infinite_weight(mapper):
    raw_data = make_raw_data(
        mapper, sigpasma=NoData("%TREE-E-NODATA"), fwtpasma=NoData("%TREE-E-NODATA"),
        plasma=[1.0e6, 0.0, -2.0e6],
    )
    with pytest.raises(ValueError, match="not positive in 1 of 3 slices"):
        mapper._compose_ip_weight(SHOT, raw_data)
