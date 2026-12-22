"""
Test that the flux loop and bpol probe uncertainties are 1 / EFIT's fitting weight (FWTSI, FWTMP2).

EFIT stores the weight of every channel for every shot, while SIGSIL and SIGMPI are usually absent. The uncertainty
is therefore 1 / weight, with inf where EFIT gave no usable weight. Runs offline on hand-built raw_data.
"""

import numpy as np
import pytest
from imas_composer.ids.equilibrium import EquilibriumMapper, inverse_weight

from imas_composer import Requirement

SHOT = 200000
FLUX_LOOP_ERROR_PATH = "equilibrium.time_slice.constraints.flux_loop.measured_error_upper"
BPOL_ERROR_PATH = "equilibrium.time_slice.constraints.bpol_probe.measured_error_upper"

# MTIME has a row that GTIME lacks (removed by a between-shot filter), so the time filtering is exercised too
GTIME = np.array([100.0, 140.0])
MTIME = np.array([100.0, 120.0, 140.0])
FWTSI = np.array([[0.5, 0.0], [2.0, 4.0], [1.0, np.nan]])
FWTMP2 = np.array([[0.25, 8.0], [1.0, -1.0], [2.0, 0.5]])


@pytest.fixture
def mapper():
    return EquilibriumMapper()


def make_raw_data(mapper: EquilibriumMapper) -> dict:
    """raw_data as fetch_requirements would store it."""

    def key(node, base=mapper.measurements_node):
        return Requirement(f"{base}.{node}", SHOT, mapper.efit_tree).as_key()

    return {
        key("GTIME", mapper.geqdsk_node): GTIME,
        key("MTIME"): MTIME,
        key("FWTSI"): FWTSI,
        key("FWTMP2"): FWTMP2,
    }


def test_inverse_weight():
    """Zero, negative and non-finite weights give an infinite uncertainty (channel masked); positive ones 1 / weight."""
    weight = np.array([0.5, 0.0, -1.0, np.nan, np.inf, 4.0])
    expected = np.array([2.0, np.inf, np.inf, np.inf, np.inf, 0.25])
    np.testing.assert_array_equal(inverse_weight(weight), expected)


def test_bpol_error_is_inverse_fwtmp2_in_the_constraint_slices(mapper):
    """The bpol uncertainty is 1 / FWTMP2 of the slices that survive the time filter."""
    sigma = mapper._compose_bpol_probe_measured_error_upper(SHOT, make_raw_data(mapper))

    # rows 0 and 2 survive; FWTMP2 = -1 in the dropped row 1 is never read
    np.testing.assert_allclose(sigma, [[4.0, 0.125], [0.5, 2.0]], rtol=1e-12)


def test_flux_loop_error_is_inverse_fwtsi_before_the_cocos_transform(mapper, monkeypatch):
    """The flux loop uncertainty is 1 / FWTSI of the surviving slices, then transformed like the flux (no_sign)."""
    seen = {}

    def record_transform(data, shot, raw_data, ids_path, no_sign=False):
        seen.update(data=data, ids_path=ids_path, no_sign=no_sign)
        return data

    monkeypatch.setattr(mapper, "_apply_cocos_transform", record_transform)

    sigma = mapper._compose_flux_loop_measured_error_upper(SHOT, make_raw_data(mapper))

    # rows 0 and 2 survive; FWTSI = 0 and NaN are unusable weights, so their channels are masked with inf
    np.testing.assert_array_equal(seen["data"], [[2.0, np.inf], [1.0, np.inf]])
    assert seen["ids_path"] == FLUX_LOOP_ERROR_PATH
    assert seen["no_sign"] is True
    np.testing.assert_array_equal(sigma, seen["data"])
