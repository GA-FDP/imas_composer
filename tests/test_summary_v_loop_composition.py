"""
Test summary.global_quantities.v_loop, the surface loop voltage of the real-time EFIT.

The things a wrong mapping gets silently wrong:

  - the sign: EFIT stores the boundary flux in a COCOS that depends on the signs of
    Bt and Ip, so a bare -2 pi dSSIBRY/dt is right for one Ip direction and wrong
    for the other,
  - the tree: v_loop must come from EFITRT1 at the plain shot number, whatever EFIT
    tree and run id the composer is configured with,
  - the ms -> s conversion of GTIME, which scales the derivative by 1000,
  - the slices the real-time EFIT did not reconstruct (SSIBRY = 0), whose step to
    zero would turn into a spike of tens of volts.

The expected numbers are written out here, not computed with the mapper's helpers.
The MDSplus test checks against EFIT01's own AEQDSK.VSURF.
"""
import numpy as np
import pytest

from imas_composer import ImasComposer
from imas_composer.core import Requirement
from imas_composer.fetchers import fetch_requirements, simple_load
from tests.conftest import REFERENCE_SHOT

SHOT = 200000
FIELDS = ["summary.global_quantities.v_loop.value", "summary.global_quantities.v_loop.time"]


def compose_with(ssibry, gtime, bcentr=-2.0, cpasma=1.0e6, composer=None):
    """Compose v_loop from a hand-built raw_data.

    Args:
        ssibry: Samples to serve for GEQDSK.SSIBRY, in EFIT's Wb/rad.
        gtime: Samples to serve for GEQDSK.GTIME, in ms.
        bcentr: Toroidal field served for every slice, in T.
        cpasma: Plasma current served for every slice, in A.
        composer: Composer to use, so that the EFIT configuration can be varied.

    Returns:
        (value, time) as the composer returns them.
    """
    composer = composer or ImasComposer()
    _, requirements = composer.resolve(FIELDS, SHOT, {})
    served = {
        "SSIBRY": np.asarray(ssibry, dtype=float),
        "GTIME": np.asarray(gtime, dtype=float),
        "BCENTR": np.full(len(gtime), bcentr),
        "CPASMA": np.full(len(gtime), cpasma),
    }
    raw_data = {req.as_key(): served[req.mds_path.rsplit(".", 1)[-1]] for req in requirements}
    composed = composer.compose(FIELDS, SHOT, raw_data)
    return composed[FIELDS[0]], composed[FIELDS[1]]


def test_v_loop_is_published_as_value_and_time(composer):
    """Both leaves are supported fields, so a consumer can pair them."""
    supported = composer.get_supported_fields("summary")
    assert set(FIELDS) <= set(supported)


@pytest.mark.parametrize(
    "composer_kwargs",
    [{}, {"efit_tree": "EFIT02"}, {"efit_tree": "EFIT", "efit_run_id": "02"}],
)
def test_v_loop_comes_from_the_realtime_efit_at_the_plain_shot(composer_kwargs):
    """The configured EFIT does not move v_loop, as for li."""
    _, requirements = ImasComposer(**composer_kwargs).resolve(FIELDS, SHOT, {})
    assert {(req.treename, req.shot) for req in requirements} == {("EFITRT1", SHOT)}
    assert {req.mds_path for req in requirements} == {
        r"\EFITRT1::TOP.RESULTS.GEQDSK.SSIBRY",
        r"\EFITRT1::TOP.RESULTS.GEQDSK.GTIME",
        r"\EFITRT1::TOP.RESULTS.GEQDSK.BCENTR",
        r"\EFITRT1::TOP.RESULTS.GEQDSK.CPASMA",
    }


@pytest.mark.parametrize("bcentr", [-2.0, 2.0])
@pytest.mark.parametrize("cpasma", [-1.0e6, 1.0e6])
def test_v_loop_has_the_sign_of_ip(bcentr, cpasma):
    """
    A boundary flux rising by 0.01 Wb/rad per s is a loop voltage of 2 pi * 0.01 V
    that drives the current: positive for positive Ip, negative for negative Ip.

    EFIT keeps psi_axis < psi_boundary for either Ip direction, so the same SSIBRY
    trace means opposite voltages for opposite currents. Bt does not enter.
    """
    gtime = np.array([1000.0, 1020.0, 1030.0, 1050.0, 1070.0])  # ms, unevenly spaced
    ssibry = -0.2 + 0.01 * gtime / 1e3
    value, time = compose_with(ssibry, gtime, bcentr=bcentr, cpasma=cpasma)
    np.testing.assert_allclose(value, np.sign(cpasma) * 2 * np.pi * 0.01, rtol=1e-12)
    np.testing.assert_allclose(time, [1.0, 1.02, 1.03, 1.05, 1.07])


def test_unreconstructed_slices_are_dropped_with_their_time():
    """
    SSIBRY = 0 marks a slice the real-time EFIT did not reconstruct. Kept, the step
    from -0.04 to 0 in 7.5 ms would read as a 34 V loop voltage.
    """
    gtime = [5540.0, 5560.0, 5580.0, 5587.5, 5588.5]
    ssibry = [-0.0412, -0.0411, -0.0410, 0.0, 0.0]
    value, time = compose_with(ssibry, gtime)
    np.testing.assert_allclose(time, [5.54, 5.56, 5.58])
    np.testing.assert_allclose(value, 2 * np.pi * 0.005, rtol=1e-9)


def test_a_time_base_of_the_wrong_length_is_rejected():
    """SSIBRY and GTIME of different lengths cannot be paired and must not be truncated."""
    with pytest.raises(ValueError, match="time base"):
        compose_with([-0.2, -0.19, -0.18], [100.0, 120.0])


def test_a_repeated_time_is_rejected():
    """A zero time step would divide by zero in the derivative."""
    with pytest.raises(ValueError, match="strictly increasing"):
        compose_with([-0.2, -0.19, -0.18], [100.0, 120.0, 120.0])


@pytest.mark.integration
@pytest.mark.requires_mdsplus
@pytest.mark.parametrize("shot", [REFERENCE_SHOT, 190507], ids=["positive_ip", "negative_ip"])
def test_v_loop_against_efit01_vsurf(shot):
    """
    Averaged over 0.5 s, v_loop of the real-time EFIT follows EFIT01's VSURF.

    EFIT01 reconstructs the same flux loops independently, so the two differ by
    reconstruction noise only; the 0.5 s mean is what the IDA two-point model uses.
    Both Ip directions are covered, so a sign error fails one of the two shots.
    """
    result = simple_load(FIELDS, shot)
    value, time = np.asarray(result[FIELDS[0]]), np.asarray(result[FIELDS[1]])
    assert len(value) == len(time), f"{len(value)} values against {len(time)} times"

    nodes = [r"\EFIT01::TOP.RESULTS.AEQDSK.VSURF", r"\EFIT01::TOP.RESULTS.AEQDSK.ATIME"]
    requirements = [Requirement(node, shot, "EFIT01") for node in nodes]
    raw = fetch_requirements(requirements)
    vsurf, vsurf_time = (np.asarray(raw[req.as_key()], dtype=float).reshape(-1) for req in requirements)
    vsurf_time = vsurf_time / 1e3

    centres = np.arange(2.0, 4.01, 0.25)
    mean_v_loop = np.array([np.mean(value[np.abs(time - c) < 0.25]) for c in centres])
    mean_vsurf = np.array([np.mean(vsurf[np.abs(vsurf_time - c) < 0.25]) for c in centres])
    np.testing.assert_allclose(mean_v_loop, mean_vsurf, atol=0.05)
