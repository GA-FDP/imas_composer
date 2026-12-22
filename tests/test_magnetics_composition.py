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


def _error_component(error, error_type, error_description, source, expected_type):
    """Return the error component whose description starts with source, checking its error_type."""
    matches = [i for i, description in enumerate(error_description) if description.startswith(source)]
    assert len(matches) == 1, f'{source}: {len(matches)} components in {list(error_description)}'
    assert error_type[matches[0]] == expected_type, f'{source}: error_type {error_type[matches[0]]}'
    return error[matches[0]]


def test_error_annotations_match_components(composer, test_shot):
    """Each error component found through error_description is the term it names, with its error_type.

    fmax in the OMAS comparisons is symmetric in the components, so it cannot catch a mislabelled one.
    The compensation term of a flux loop is that of its own differential flux, flux.data minus the
    reference loop (index 0) that flux.data adds; the reference loop's is that of its own flux.
    """
    paths = ['magnetics.b_field_pol_probe.field.error', 'magnetics.b_field_pol_probe.field.error_type',
             'magnetics.b_field_pol_probe.field.error_description', 'magnetics.b_field_pol_probe.field.data',
             'magnetics.b_field_pol_probe.field.validity', 'magnetics.flux_loop.flux.error',
             'magnetics.flux_loop.flux.error_type', 'magnetics.flux_loop.flux.error_description',
             'magnetics.flux_loop.flux.data', 'magnetics.flux_loop.flux.time',
             'magnetics.flux_loop.position.r', 'magnetics.ip.data', 'magnetics.ip.time']
    out = resolve_and_compose(composer, paths, test_shot)
    for k, valid in enumerate(out['magnetics.b_field_pol_probe.field.validity']):
        if valid != 0:
            continue
        annotated = (out['magnetics.b_field_pol_probe.field.error'][k].to_numpy(),
                     out['magnetics.b_field_pol_probe.field.error_type'][k],
                     out['magnetics.b_field_pol_probe.field.error_description'][k])
        digitizer = _error_component(*annotated, 'digitizer', 0)
        assert np.all(digitizer == digitizer[0]), f'probe {k}: digitizer error is not constant'
        np.testing.assert_allclose(_error_component(*annotated, 'compensation', 1),
                                   0.03 * np.abs(out['magnetics.b_field_pol_probe.field.data'][k].to_numpy()),
                                   rtol=1e-12, err_msg=f'probe {k}: compensation error')
    reference = out['magnetics.flux_loop.flux.data'][0].to_numpy()
    for k, valid in enumerate(out['magnetics.flux_loop.flux.validity']):
        if valid != 0:
            continue
        annotated = (out['magnetics.flux_loop.flux.error'][k].to_numpy(),
                     out['magnetics.flux_loop.flux.error_type'][k],
                     out['magnetics.flux_loop.flux.error_description'][k])
        digitizer = _error_component(*annotated, 'digitizer', 0)
        assert np.all(digitizer == digitizer[0]), f'loop {k}: digitizer error is not constant'
        flux = out['magnetics.flux_loop.flux.data'][k].to_numpy()
        own_flux = flux if k == 0 else flux - reference
        assert own_flux.shape == reference.shape, f'loop {k} is not on the reference loop time base'
        np.testing.assert_allclose(_error_component(*annotated, 'compensation', 1), 0.03 * np.abs(own_flux),
                                   rtol=1e-12, atol=1e-12, err_msg=f'loop {k}: compensation error')
        ip = np.interp(out['magnetics.flux_loop.flux.time'][k].to_numpy(), out['magnetics.ip.time'][0].to_numpy(),
                       out['magnetics.ip.data'][0].to_numpy(), left=0.0, right=0.0)
        np.testing.assert_allclose(_error_component(*annotated, 'position', 1),
                                   1e-9 * out['magnetics.flux_loop.position.r'][k][0] * np.abs(ip),
                                   rtol=1e-12, err_msg=f'loop {k}: position error')


def test_floop_error_components_match_omas(composer, omas_data, test_shot):
    """OMAS data_error_upper of each flux loop is rebuilt from its error components.

    OMAS adds fmax of the reference loop (index 0) components in quadrature to fmax of the
    components of loop k; composer serves the components of each loop without that propagation.
    """
    error = resolve_and_compose(composer, 'magnetics.flux_loop.flux.error', test_shot)
    ods = omas_data('magnetics', shot=test_shot)
    ref = error[0].to_numpy()
    np.testing.assert_allclose(np.fmax.reduce(ref), ods['magnetics.flux_loop.0.flux.data_error_upper'],
                               rtol=1e-10, err_msg='reference loop')
    for k in range(1, len(error)):
        err_k = error[k].to_numpy()
        assert err_k.shape == ref.shape, f'loop {k} is not on the reference loop time base'
        expected = np.sqrt(np.fmax.reduce(err_k)**2 + np.fmax.reduce(ref)**2)
        np.testing.assert_allclose(expected, ods[f'magnetics.flux_loop.{k}.flux.data_error_upper'],
                                   rtol=1e-10, err_msg=f'loop {k}')
