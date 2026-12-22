"""
Test Magnetics IDS data composition against OMAS.

Parametric test that verifies compose() matches OMAS for all magnetics fields, and tests that
rebuild the OMAS data_error_upper from the separate error components.
"""

import numpy as np
import pytest
from tests.conftest import load_ids_fields, run_composition_against_omas, resolve_and_compose

pytestmark = [pytest.mark.omas_validation]


@pytest.mark.parametrize('ids_path', load_ids_fields('magnetics'))
def test_composition_matches_omas(ids_path, composer, omas_data, test_shot):
    """Test that composed data matches OMAS for each magnetics field."""
    run_composition_against_omas(ids_path, composer, omas_data, 'magnetics', test_shot)


def test_bpol_error_components_match_omas(composer, omas_data, test_shot):
    """OMAS data_error_upper of each probe is the fmax of its error components."""
    error = resolve_and_compose(composer, 'magnetics.b_field_pol_probe.field.error', test_shot)
    ods = omas_data('magnetics', shot=test_shot)
    for k in range(len(error)):
        np.testing.assert_allclose(np.fmax.reduce(error[k].to_numpy()),
                                   ods[f'magnetics.b_field_pol_probe.{k}.field.data_error_upper'],
                                   rtol=1e-10, err_msg=f'probe {k}')


def test_floop_error_components_match_omas(composer, omas_data, test_shot):
    """OMAS data_error_upper of each flux loop is rebuilt from its error components.

    OMAS propagates fmax of the reference loop (index 0) components in quadrature into fmax of
    the components of loop k; composer propagates per component, so the components of loop k
    before propagation are sqrt(error[k]^2 - error[0]^2).
    """
    error = resolve_and_compose(composer, 'magnetics.flux_loop.flux.error', test_shot)
    ods = omas_data('magnetics', shot=test_shot)
    ref = error[0].to_numpy()
    np.testing.assert_allclose(np.fmax.reduce(ref), ods['magnetics.flux_loop.0.flux.data_error_upper'],
                               rtol=1e-10, err_msg='reference loop')
    for k in range(1, len(error)):
        err_k = error[k].to_numpy()
        assert err_k.shape == ref.shape, f'loop {k} is not on the reference loop time base'
        unpropagated = np.sqrt(err_k**2 - ref**2)
        expected = np.sqrt(np.fmax.reduce(unpropagated)**2 + np.fmax.reduce(ref)**2)
        np.testing.assert_allclose(expected, ods[f'magnetics.flux_loop.{k}.flux.data_error_upper'],
                                   rtol=1e-9, err_msg=f'loop {k}')
