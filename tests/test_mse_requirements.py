"""
Offline tests for the MSE raw-measurement mapping (imas_composer.ids.mse).

They check that every EFIT02 MEASUREMENTS node read by ida_lite's MSE load_data is requested
with the right tree and path, and that compose returns the fetched node unchanged. They need
no MDSplus and no OMAS fetch: the raw data is synthetic.
"""
import numpy as np
import pytest

from imas_composer import ImasComposer
from imas_composer.core import Requirement
from imas_composer.ids.mse import MseMapper

MSE_SHOT = 200000
TREE = 'EFIT02'
MEAS = '\\EFIT02::TOP.MEASUREMENTS'

# Nodes read by D3D/synt_diags/MSE.py load_data (A7GAM is not on the tree).
MSE_PY_NODES = [
    'MTIME', 'RRGAM', 'ZZGAM',
    'A1GAM', 'A2GAM', 'A3GAM', 'A4GAM', 'A5GAM', 'A6GAM',
    'TANGAM', 'CMGAM', 'SIGGAM', 'FWTGAM',
]


@pytest.fixture(scope='module')
def composer():
    return ImasComposer()


def test_mapper_covers_every_node_load_data_reads():
    assert set(MseMapper.NODES) == set(MSE_PY_NODES)


@pytest.mark.parametrize('node', MSE_PY_NODES)
def test_field_is_listed_as_supported(composer, node):
    assert f'mse.{node.lower()}' in composer.get_supported_fields('mse')


@pytest.mark.parametrize('node', MSE_PY_NODES)
def test_requirement_points_at_efit02_measurements(composer, node):
    status, reqs = composer.resolve([f'mse.{node.lower()}'], MSE_SHOT, {})

    assert status == {f'mse.{node.lower()}': False}
    assert reqs == [Requirement(f'{MEAS}.{node}', MSE_SHOT, TREE)]


def test_all_nodes_resolve_in_one_batch(composer):
    paths = [f'mse.{n.lower()}' for n in MSE_PY_NODES]
    status, reqs = composer.resolve(paths, MSE_SHOT, {})

    assert all(v is False for v in status.values())
    assert {r.mds_path for r in reqs} == {f'{MEAS}.{n}' for n in MSE_PY_NODES}
    assert len(reqs) == len(MSE_PY_NODES)


@pytest.mark.parametrize('node', MSE_PY_NODES)
def test_compose_returns_fetched_node_unchanged(composer, node):
    path = f'mse.{node.lower()}'
    value = np.arange(5, dtype=float) + 0.5
    raw = {Requirement(f'{MEAS}.{node}', MSE_SHOT, TREE).as_key(): value}

    status, _ = composer.resolve([path], MSE_SHOT, raw)
    assert status[path] is True

    out = composer.compose([path], MSE_SHOT, raw)
    np.testing.assert_array_equal(out[path], value)


def test_all_nodes_load_in_one_round(composer):
    """Mirror of load_data: fetch every requirement, then compose every field."""
    paths = [f'mse.{n.lower()}' for n in MSE_PY_NODES]
    raw = {}
    status, reqs = composer.resolve(paths, MSE_SHOT, raw)
    for req in reqs:
        raw[req.as_key()] = np.zeros(3) + len(raw)

    status, reqs = composer.resolve(paths, MSE_SHOT, raw)
    assert all(status.values()) and reqs == []

    out = composer.compose(paths, MSE_SHOT, raw)
    assert set(out) == set(paths)
