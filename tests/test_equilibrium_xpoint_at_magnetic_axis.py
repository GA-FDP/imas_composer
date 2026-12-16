"""
Test that an X-point slot holding the magnetic axis is treated as padding.

EFIT pads an X-point slot it did not fill with R = 0 and Z = -9.99 m, but on occasional slices it writes the
magnetic axis there instead. R > 0 cannot tell that from a real X-point, because RMAXIS is an ordinary positive
major radius, so it used to reach consumers as a second X-point a few centimetres from the midplane. On shot
163303 that is one slice in EFIT01 (4800 ms) and one in EFIT02 (960 ms); IDA's identify_x_points rejected the
EFIT02 one because the artefact and the real lower X-point were both below the magnetic axis.

The expected values here are written out by hand from the inputs, not taken from the mapper.
"""
import awkward as ak
import numpy as np
import pytest

from imas_composer.core import Requirement
from imas_composer.ids.equilibrium import EquilibriumMapper

SHOT = 163303

# One a-file slice per equilibrium slice, so the time mapping is the identity.
GTIME = [1000.0, 1020.0, 1040.0, 1060.0]
ATIME = GTIME
AXIS_R = [1.72, 1.72, 1.72, 1.72]
AXIS_Z = [0.009, 0.009, 0.009, 0.009]

# Slice 0: a real lower X-point and a real upper one.
# Slice 1: a real lower X-point, the second slot padded the way EFIT normally pads it.
# Slice 2: a real lower X-point, the second slot holding the magnetic axis -- the case under test.
# Slice 3: a real lower X-point, the second slot holding the axis to within a float32 ulp in R, as in EFIT02.
RXPT1 = [1.30, 1.30, 1.30, 1.30]
ZXPT1 = [-1.15, -1.15, -1.15, -1.15]
RXPT2 = [1.18, 0.0, 1.72, 1.7200001]
ZXPT2 = [1.40, -9.99, 0.009, 0.009]

EXPECTED_R = [[1.30, 1.18], [1.30], [1.30], [1.30]]
EXPECTED_Z = [[-1.15, 1.40], [-1.15], [-1.15], [-1.15]]


@pytest.fixture
def mapper():
    return EquilibriumMapper()


def make_raw_data(mapper, rxpt2=RXPT2, zxpt2=ZXPT2, axis_r=AXIS_R, axis_z=AXIS_Z):
    def aeqdsk(node, value):
        return {Requirement(f"{mapper.aeqdsk_node}.{node}", SHOT, mapper.efit_tree).as_key():
                np.asarray(value, dtype=float)}

    def geqdsk(node, value):
        return {Requirement(f"{mapper.geqdsk_node}.{node}", SHOT, mapper.efit_tree).as_key():
                np.asarray(value, dtype=float)}

    raw_data = {}
    for node, value in (("RXPT1", RXPT1), ("RXPT2", rxpt2), ("ZXPT1", ZXPT1), ("ZXPT2", zxpt2), ("ATIME", ATIME)):
        raw_data.update(aeqdsk(node, value))
    for node, value in (("GTIME", GTIME), ("RMAXIS", axis_r), ("ZMAXIS", axis_z)):
        raw_data.update(geqdsk(node, value))
    return raw_data


def test_axis_valued_slot_is_dropped(mapper):
    raw_data = make_raw_data(mapper)
    assert ak.to_list(mapper._compose_xpoint_r(SHOT, raw_data)) == EXPECTED_R
    assert ak.to_list(mapper._compose_xpoint_z(SHOT, raw_data)) == EXPECTED_Z


def test_real_x_points_are_kept(mapper):
    """Slice 0 has a genuine pair; neither is near the axis and both must survive."""
    r = ak.to_list(mapper._compose_xpoint_r(SHOT, make_raw_data(mapper))[0])
    z = ak.to_list(mapper._compose_xpoint_z(SHOT, make_raw_data(mapper))[0])
    assert r == [1.30, 1.18]
    assert z == [-1.15, 1.40]


def test_r_and_z_are_masked_identically(mapper):
    """A slice with more R than Z would silently re-pair the coordinates of different X-points."""
    raw_data = make_raw_data(mapper)
    counts_r = ak.to_numpy(ak.num(mapper._compose_xpoint_r(SHOT, raw_data)))
    counts_z = ak.to_numpy(ak.num(mapper._compose_xpoint_z(SHOT, raw_data)))
    np.testing.assert_array_equal(counts_r, counts_z)


def test_no_slice_keeps_two_x_points_on_one_side(mapper):
    """The condition IDA's identify_x_points checks, which shot 163303 used to violate."""
    raw_data = make_raw_data(mapper)
    z = ak.from_regular(mapper._compose_xpoint_z(SHOT, raw_data))
    below = ak.to_numpy(ak.sum(z < ak.Array(np.asarray(AXIS_Z)), axis=1))
    above = ak.to_numpy(ak.sum(z > ak.Array(np.asarray(AXIS_Z)), axis=1))
    assert below.max() <= 1
    assert above.max() <= 1


@pytest.mark.parametrize("offset, kept", [(0.0, False), (0.049, False), (0.051, True), (1.0, True)],
                         ids=["exactly_on_axis", "inside_tolerance", "outside_tolerance", "far_away"])
def test_tolerance_boundary(mapper, offset, kept):
    """An X-point is dropped only while it is within X_POINT_AXIS_TOLERANCE of the axis."""
    assert mapper.X_POINT_AXIS_TOLERANCE == 0.05
    zxpt2 = [1.40, -9.99, AXIS_Z[2] + offset, 1.40]
    rxpt2 = [1.18, 0.0, AXIS_R[2], 1.18]
    counts = ak.to_numpy(ak.num(mapper._compose_xpoint_r(SHOT, make_raw_data(mapper, rxpt2=rxpt2, zxpt2=zxpt2))))
    assert (counts[2] == 2) == kept


def test_distance_is_radial_not_vertical(mapper):
    """A slot at the axis height but a metre away in R is a real X-point, not the axis."""
    rxpt2 = [1.18, 0.0, AXIS_R[2] - 1.0, 1.18]
    zxpt2 = [1.40, -9.99, AXIS_Z[2], 1.40]
    counts = ak.to_numpy(ak.num(mapper._compose_xpoint_r(SHOT, make_raw_data(mapper, rxpt2=rxpt2, zxpt2=zxpt2))))
    assert counts[2] == 2


def test_axis_off_the_equilibrium_time_base_raises(mapper):
    with pytest.raises(ValueError, match="not on the equilibrium time base"):
        mapper._compose_xpoint_r(SHOT, make_raw_data(mapper, axis_r=AXIS_R[:3], axis_z=AXIS_Z[:3]))
