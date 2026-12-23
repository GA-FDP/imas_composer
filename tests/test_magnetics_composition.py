"""
Test Magnetics IDS data composition against OMAS.

Parametric test that verifies compose() matches OMAS for all magnetics fields, and tests that
rebuild the OMAS data_error_upper from the separate error components.
"""

import numpy as np
import pytest
from imas_composer.core import Requirement
from imas_composer.fetchers import fetch_requirements
from tests.conftest import load_ids_fields, run_composition_against_omas, resolve_and_compose

pytestmark = [pytest.mark.omas_validation]


@pytest.mark.parametrize('ids_path', load_ids_fields('magnetics'))
def test_composition_matches_omas(ids_path, composer, omas_data, test_shot):
    """Test that composed data matches OMAS for each magnetics field."""
    run_composition_against_omas(ids_path, composer, omas_data, 'magnetics', test_shot)


def test_bpol_error_components_match_omas(composer, omas_data, test_shot):
    """OMAS data_error_upper of each probe is the fmax of its error components.

    rtol 1e-7, as the other OMAS comparisons: toksearch serves the digitizer header in float32,
    OMAS in float64.
    """
    error = resolve_and_compose(composer, 'magnetics.b_field_pol_probe.field.error', test_shot)
    ods = omas_data('magnetics', shot=test_shot)
    for k in range(len(error)):
        components = error[k].to_numpy()
        omas_upper = ods[f'magnetics.b_field_pol_probe.{k}.field.data_error_upper']
        if components.shape[-1] == 0:
            # toksearch: an empty composer channel, where OMAS keeps the single sample of ptdata
            assert np.size(omas_upper) <= 1, \
                f'probe {k}: composer is empty, OMAS has {np.size(omas_upper)} samples'
            continue
        np.testing.assert_allclose(np.fmax.reduce(components), omas_upper, rtol=1e-7,
                                   err_msg=f'probe {k}')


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
             'magnetics.flux_loop.flux.data', 'magnetics.flux_loop.flux.time', 'magnetics.flux_loop.flux.validity',
             'magnetics.flux_loop.position.r', 'magnetics.ip.data', 'magnetics.ip.time']
    out = resolve_and_compose(composer, paths, test_shot)
    for k, valid in enumerate(out['magnetics.b_field_pol_probe.field.validity']):
        if valid != 0:
            continue
        annotated = (out['magnetics.b_field_pol_probe.field.error'][k].to_numpy(),
                     out['magnetics.b_field_pol_probe.field.error_type'][k],
                     out['magnetics.b_field_pol_probe.field.error_description'][k])
        digitizer = _error_component(*annotated, 'digitizer', 1)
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
        digitizer = _error_component(*annotated, 'digitizer', 1)
        assert np.all(digitizer == digitizer[0]), f'loop {k}: digitizer error is not constant'
        flux = out['magnetics.flux_loop.flux.data'][k].to_numpy()
        own_flux = flux if k == 0 else flux - reference
        assert own_flux.shape == reference.shape, f'loop {k} is not on the reference loop time base'
        np.testing.assert_allclose(_error_component(*annotated, 'compensation', 1), 0.03 * np.abs(own_flux),
                                   rtol=1e-12, atol=1e-12, err_msg=f'loop {k}: compensation error')
        ip = np.interp(out['magnetics.flux_loop.flux.time'][k].to_numpy(), out['magnetics.ip.time'][0].to_numpy(),
                       out['magnetics.ip.data'][0].to_numpy(), left=0.0, right=0.0)
        np.testing.assert_allclose(_error_component(*annotated, 'position', 1),
                                   2 * np.pi * 1e-9 * out['magnetics.flux_loop.position.r'][k][0] * np.abs(ip),
                                   rtol=1e-12, err_msg=f'loop {k}: position error')


def test_floop_error_components_match_omas(composer, omas_data, test_shot):
    """OMAS data_error_upper of each flux loop is the fmax of its error components.

    Neither OMAS nor composer propagates the uncertainty of the reference loop (index 0) into the other loops.
    rtol 1e-7, as the other OMAS comparisons: toksearch serves the digitizer header in float32,
    OMAS in float64.
    """
    error = resolve_and_compose(composer, 'magnetics.flux_loop.flux.error', test_shot)
    ods = omas_data('magnetics', shot=test_shot)
    for k in range(len(error)):
        components = error[k].to_numpy()
        omas_upper = ods[f'magnetics.flux_loop.{k}.flux.data_error_upper']
        if components.shape[-1] == 0:
            # toksearch: an empty composer channel, where OMAS keeps the single sample of ptdata
            assert np.size(omas_upper) <= 1, \
                f'loop {k}: composer is empty, OMAS has {np.size(omas_upper)} samples'
            continue
        np.testing.assert_allclose(np.fmax.reduce(components), omas_upper, rtol=1e-7,
                                   err_msg=f'loop {k}')


def _efit01_measurements(shot, nodes):
    """Fetch nodes of EFIT01's MEASUREMENTS, which hold EFIT's inputs and weights on the time base MTIME."""
    requirements = {node: Requirement(f'\\EFIT01::TOP.MEASUREMENTS.{node}', shot, 'EFIT01') for node in nodes}
    fetched = fetch_requirements(list(requirements.values()))
    for node, requirement in requirements.items():
        assert not isinstance(fetched[requirement.as_key()], Exception), f'EFIT01 {node}: {fetched[requirement.as_key()]}'
    return {node: np.asarray(fetched[requirement.as_key()]) for node, requirement in requirements.items()}


def test_bpol_digitizer_error_matches_efit(composer, test_shot):
    """EFIT01's probe uncertainty is the larger of 3% of its probe signal and composer's digitizer term.

    EFIT stores 1/sigma as FWTMP2 (nsq=1 in data_input.F90, fitweight 1) and 0 for a probe it excludes.
    Its sigma is max(serror * |EXPMPI|, vbit * bit) with serror = 0.03 and vbit = 80 for these shots,
    so wherever the digitizer floor sets it, it checks composer's digitizer term against EFIT.
    """
    paths = ['magnetics.b_field_pol_probe.field.error', 'magnetics.b_field_pol_probe.field.error_type',
             'magnetics.b_field_pol_probe.field.error_description', 'magnetics.b_field_pol_probe.field.validity']
    out = resolve_and_compose(composer, paths, test_shot)
    efit = _efit01_measurements(test_shot, ['FWTMP2', 'EXPMPI'])
    validity = out['magnetics.b_field_pol_probe.field.validity']
    assert efit['FWTMP2'].shape[1] == len(validity), 'EFIT01 and composer list a different number of probes'
    n_floor_slices = 0
    for k, valid in enumerate(validity):
        used = efit['FWTMP2'][:, k] > 0
        if valid != 0 or not np.any(used):
            continue
        annotated = (out['magnetics.b_field_pol_probe.field.error'][k].to_numpy(),
                     out['magnetics.b_field_pol_probe.field.error_type'][k],
                     out['magnetics.b_field_pol_probe.field.error_description'][k])
        digitizer = _error_component(*annotated, 'digitizer', 1)[0]
        sigma_efit = 1.0 / efit['FWTMP2'][used, k]
        compensation_efit = 0.03 * np.abs(efit['EXPMPI'][used, k])
        np.testing.assert_allclose(sigma_efit, np.maximum(compensation_efit, digitizer), rtol=1e-5,
                                   err_msg=f'probe {k}')
        n_floor_slices += np.sum(digitizer > compensation_efit)
    assert n_floor_slices > 0, 'the digitizer floor sets no EFIT uncertainty, so this test checks nothing'


def test_floop_digitizer_error_matches_efit(composer, test_shot):
    """EFIT01's flux loop uncertainty, times 2pi, is composer's digitizer term wherever that floor sets it.

    EFIT stores 1/sigma as FWTSI and 0 for a loop it excludes. With kersil = 3 its sigma is
    max(vbit * bit, errsil * |SILOPT|, sicont * r * |PLASMA|) (data_input.F90), errsil = 0.03 and
    sicont = 1e-9, per radian. EFIT01 runs with fitsiref, so SILOPT is each loop's differential flux and 0 for
    the reference loop. The other two terms rebuilt from the stored SILOPT and PLASMA differ from EFIT's by up
    to 7e-4, so they only decide where the floor is at least 1% above them: there EFIT's sigma must be the
    digitizer term, including the 2pi to Wb, and everywhere it must be at least that.
    """
    paths = ['magnetics.flux_loop.flux.error', 'magnetics.flux_loop.flux.error_type',
             'magnetics.flux_loop.flux.error_description', 'magnetics.flux_loop.flux.validity',
             'magnetics.flux_loop.position.r']
    out = resolve_and_compose(composer, paths, test_shot)
    efit = _efit01_measurements(test_shot, ['FWTSI', 'SILOPT', 'PLASMA'])
    validity = out['magnetics.flux_loop.flux.validity']
    assert efit['FWTSI'].shape[1] == len(validity), 'EFIT01 and composer list a different number of flux loops'
    n_floor_slices = 0
    for k, valid in enumerate(validity):
        used = efit['FWTSI'][:, k] > 0
        if valid != 0 or not np.any(used):
            continue
        annotated = (out['magnetics.flux_loop.flux.error'][k].to_numpy(),
                     out['magnetics.flux_loop.flux.error_type'][k],
                     out['magnetics.flux_loop.flux.error_description'][k])
        digitizer = _error_component(*annotated, 'digitizer', 1)[0]
        sigma_efit = 2 * np.pi / efit['FWTSI'][used, k]
        compensation_efit = 2 * np.pi * 0.03 * np.abs(efit['SILOPT'][used, k])
        position_efit = 2 * np.pi * 1e-9 * out['magnetics.flux_loop.position.r'][k][0] * np.abs(efit['PLASMA'][used])
        floor = digitizer > 1.01 * np.maximum(compensation_efit, position_efit)
        np.testing.assert_allclose(sigma_efit[floor], digitizer, rtol=1e-5, err_msg=f'loop {k}')
        assert np.all(sigma_efit >= digitizer * (1 - 1e-5)), f'loop {k}: EFIT sigma below the digitizer floor'
        n_floor_slices += np.sum(floor)
    assert n_floor_slices > 0, 'the digitizer floor sets no EFIT uncertainty, so this test checks nothing'
