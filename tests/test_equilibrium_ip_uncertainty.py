"""
Test the fallbacks of the plasma-current uncertainty SIGPASMA and fitting weight FWTPASMA.

Old EFIT trees store SIGPASMA as an empty node (EFIT01 of shot 118162, see test_no_data.py), and some store
neither node (EFIT01 of shot 172307). The constraint fields then fall back on each other, FWTPASMA == 1 / SIGPASMA,
and with both missing on EFIT's assumed 3% of |PLASMA|. Runs offline on hand-built raw_data.
"""

import numpy as np
import pytest

from imas_composer import ImasComposer, NoData, Requirement
from imas_composer.ids.equilibrium import EFIT_IP_RELATIVE_UNCERTAINTY, EquilibriumMapper

SHOT = 200000
ERROR_PATH = "equilibrium.time_slice.constraints.ip.measured_error_upper"
WEIGHT_PATH = "equilibrium.time_slice.constraints.ip.weight"

# MTIME has a row that GTIME lacks (removed by a between-shot filter), so the time filtering is exercised too
GTIME = np.array([100.0, 140.0])
MTIME = np.array([100.0, 120.0, 140.0])
PLASMA = np.array([-1.0e6, -1.1e6, -1.2e6])  # [A], negative for a reversed Ip
SIGPASMA = np.array([3.0e4, 3.3e4, 4.0e4])  # [A]
FWTPASMA = np.array([1 / 3.0e4, 1 / 3.3e4, 0.0])  # [1/A], 0 where EFIT did not fit Ip
MISSING = NoData("%TREE-E-NODATA, No data available for this node")


@pytest.fixture
def mapper():
    return EquilibriumMapper()


def make_raw_data(mapper, sigpasma, fwtpasma, plasma=PLASMA):
    """raw_data as fetch_requirements would store it, a missing node as NoData."""

    def key(node, base=mapper.measurements_node):
        return Requirement(f"{base}.{node}", SHOT, mapper.efit_tree).as_key()

    return {
        key("GTIME", mapper.geqdsk_node): GTIME,
        key("MTIME"): MTIME,
        key("PLASMA"): plasma,
        key("SIGPASMA"): sigpasma,
        key("FWTPASMA"): fwtpasma,
    }


@pytest.mark.parametrize(
    "sigpasma, fwtpasma, expected_sigma, expected_weight",
    [
        (SIGPASMA, FWTPASMA, SIGPASMA[[0, 2]], FWTPASMA[[0, 2]]),
        (MISSING, FWTPASMA, [3.0e4, np.inf], [1 / 3.0e4, 0.0]),
        (SIGPASMA, MISSING, SIGPASMA[[0, 2]], [1 / 3.0e4, 1 / 4.0e4]),
        (MISSING, MISSING, [3.0e4, 3.6e4], [1 / 3.0e4, 1 / 3.6e4]),
    ],
    ids=["both_stored", "sigpasma_missing", "fwtpasma_missing", "both_missing"],
)
def test_ip_uncertainty_fallbacks(mapper, sigpasma, fwtpasma, expected_sigma, expected_weight):
    raw_data = make_raw_data(mapper, sigpasma, fwtpasma)

    sigma = mapper._compose_ip_measured_error_upper(SHOT, raw_data)
    weight = mapper._compose_ip_weight(SHOT, raw_data)

    np.testing.assert_allclose(sigma, expected_sigma, rtol=1e-12)
    np.testing.assert_allclose(weight, expected_weight, rtol=1e-12)


def test_relative_uncertainty_is_efits_three_percent():
    """Hand-computed values in test_ip_uncertainty_fallbacks assume the 3% EFIT uses."""
    assert EFIT_IP_RELATIVE_UNCERTAINTY == 0.03


def test_composer_serves_fallback_instead_of_no_data(mapper):
    """Through ImasComposer, the fields are arrays when only PLASMA is stored, NoData when it is missing too."""
    composer = ImasComposer(efit_tree=mapper.efit_tree)

    results = composer.compose([ERROR_PATH, WEIGHT_PATH], SHOT, make_raw_data(mapper, MISSING, MISSING))
    np.testing.assert_allclose(results[WEIGHT_PATH], [1 / 3.0e4, 1 / 3.6e4], rtol=1e-12)
    np.testing.assert_allclose(results[ERROR_PATH], [3.0e4, 3.6e4], rtol=1e-12)

    results = composer.compose([ERROR_PATH, WEIGHT_PATH], SHOT, make_raw_data(mapper, MISSING, MISSING, MISSING))
    assert isinstance(results[WEIGHT_PATH], NoData), repr(results[WEIGHT_PATH])
    assert isinstance(results[ERROR_PATH], NoData), repr(results[ERROR_PATH])
