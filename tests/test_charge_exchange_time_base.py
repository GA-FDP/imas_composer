"""
Test that the CER times stored as float32 milliseconds are converted to seconds in float64.

IMPDENS, CONCEN and ZEFF share a time axis that the tree stores as float32 ms. Dividing it by 1000
inside the TDI expression rounded every time to float32 seconds, up to 2.3e-7 s on 201897, so n_i
left the 5 ms grid it shares with the channel positions and t_i. Converted in float64, each time in
ms is again the stored float32 value.
"""
import awkward as ak
import numpy as np
import pytest

from imas_composer.composer import ImasComposer
from tests.conftest import TEST_SHOTS, resolve_and_compose

FLOAT32_MS_TIMES = [
    'charge_exchange.channel.ion.n_i.time',
    'charge_exchange.channel.ion.n_i_over_n_e.time',
    'charge_exchange.channel.zeff.time',
]


@pytest.fixture(scope='module', params=sorted(set(TEST_SHOTS) | {201897}))
def composed(request):
    return resolve_and_compose(ImasComposer(), FLOAT32_MS_TIMES, request.param)


@pytest.mark.integration
@pytest.mark.requires_mdsplus
@pytest.mark.parametrize('ids_path', FLOAT32_MS_TIMES)
def test_time_in_ms_is_the_stored_float32_value(composed, ids_path):
    time_ms = ak.to_numpy(ak.flatten(composed[ids_path], axis=None)) * 1e3
    assert time_ms.dtype == np.float64
    assert len(time_ms) > 0
    np.testing.assert_allclose(time_ms, time_ms.astype(np.float32), rtol=1e-15, atol=0.0)
