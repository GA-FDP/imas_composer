"""
Thomson scattering composition when one system has no data in the shot.

DIII-D has no DIVERTOR Thomson in many shots (e.g. 172307): imas_composer serves its nodes as NoData, and the
composition has to leave that system out and keep the TANGENTIAL and CORE channels. Built from synthetic raw data, so
it runs without MDSplus.
"""

import awkward as ak
import numpy as np
from imas_composer.core import NoData, Requirement
from imas_composer.ids.thomson_scattering import ThomsonScatteringMapper

SHOT = 172307


def _key(path: str) -> tuple:
    """Requirement key of an ELECTRONS node of SHOT."""
    return Requirement(path, SHOT, "ELECTRONS").as_key()


def _raw_data_without_divertor() -> dict:
    """Raw data of a shot with TANGENTIAL (2 channels, 4 times) and CORE (3 channels, 5 times), no DIVERTOR."""
    raw = {}
    for system, n_channels, n_times, r_value in [("TANGENTIAL", 2, 4, 1.95), ("CORE", 3, 5, 1.94)]:
        raw[_key(f".TS.BLESSED.{system}:TEMP")] = np.full((n_channels, n_times), 2.0)
        raw[_key(f".TS.BLESSED.{system}:TEMP_E")] = np.full((n_channels, n_times), 0.5)
        raw[_key(f".TS.BLESSED.{system}:TIME")] = np.arange(n_times, dtype=float) * 1e3
        raw[_key(f".TS.BLESSED.{system}:R")] = np.full(n_channels, r_value)
        raw[_key(f".TS.BLESSED.{system}:Z")] = np.zeros(n_channels)
        raw[_key(f".TS.BLESSED.{system}:PHI")] = np.zeros(n_channels)
    for quantity in ["TEMP", "TEMP_E", "TIME", "R", "Z", "PHI"]:
        raw[_key(f".TS.BLESSED.DIVERTOR:{quantity}")] = NoData("%TREE-E-NODATA, No data available for this node")
    return raw


def test_system_without_data_is_left_out_of_the_composition():
    """The DIVERTOR's NoData nodes give no channels; the other systems are composed as if it were absent."""
    mapper = ThomsonScatteringMapper()
    raw = _raw_data_without_divertor()

    t_e = mapper._compose_channel_measurement_data(SHOT, raw, "t_e", "TEMP")
    t_e_error = mapper._compose_channel_measurement_data_error_upper(SHOT, raw, "t_e", "TEMP")
    time = mapper._compose_channel_time(SHOT, raw)

    assert len(t_e) == 5
    assert ak.to_list(ak.num(t_e)) == [4, 4, 5, 5, 5]
    np.testing.assert_array_equal(ak.to_numpy(ak.flatten(t_e)), np.full(23, 2.0))
    np.testing.assert_array_equal(ak.to_numpy(ak.flatten(t_e_error)), np.full(23, 0.5))
    assert ak.to_list(ak.num(time)) == [4, 4, 5, 5, 5]
    np.testing.assert_allclose(ak.to_list(time[2]), [0.0, 1.0, 2.0, 3.0, 4.0])


def test_positions_skip_the_system_without_data():
    """The R coordinate holds only the channels of the systems that have data."""
    mapper = ThomsonScatteringMapper()
    raw = _raw_data_without_divertor()

    r_positions = mapper._compose_position_r(SHOT, raw)

    np.testing.assert_array_equal(r_positions, [1.95, 1.95, 1.94, 1.94, 1.94])
