"""
Test Charge Exchange IDS requirement resolution.

Single parametric test that verifies resolve() can fully resolve all requirements
for each Charge Exchange field, tracking resolution depth.
"""
import pytest

from imas_composer import ImasComposer
from imas_composer.ids.charge_exchange import CER_ANALYSIS_TYPES, ChargeExchangeMapper
from tests.conftest import REFERENCE_SHOT, load_ids_fields, run_requirements_resolution

@pytest.mark.parametrize('ids_path', load_ids_fields('charge_exchange'))
def test_can_resolve_requirements(ids_path, composer):
    """Test that resolve() can fully resolve requirements for each Charge Exchange field."""
    resolution_steps = run_requirements_resolution(ids_path, composer, REFERENCE_SHOT)
    print(f"\n{ids_path}: resolved in {resolution_steps} steps")


# -----------------------------------------------------------------------------
# Analysis flavour selection
# -----------------------------------------------------------------------------

def test_default_analysis_type_is_cerauto():
    """CERAUTO is the only flavour filled for nearly every shot; see CER_ANALYSIS_TYPES."""
    assert ChargeExchangeMapper().analysis_type == 'CERAUTO'
    assert ImasComposer().cer_analysis_type == 'CERAUTO'


@pytest.mark.parametrize('cer_analysis_type', CER_ANALYSIS_TYPES)
def test_analysis_type_reaches_the_mds_paths(cer_analysis_type):
    """A selected flavour must reach the paths, not just the attribute."""
    mapper = ChargeExchangeMapper(cer_analysis_type=cer_analysis_type)

    assert mapper._get_active_path('TANGENTIAL') == (
        f'getnci("CER.{cer_analysis_type}.TANGENTIAL.CHANNEL*:TIME","LENGTH")'
    )
    assert mapper._cer_path('TANGENTIAL', 1, 'TEMP').startswith(
        f'\\IONS::TOP.CER.{cer_analysis_type}.'
    )
    assert mapper._zeff_path() == f'\\IONS::TOP.IMPDENS.{cer_analysis_type}.ZEFF'


@pytest.mark.parametrize('cer_analysis_type', CER_ANALYSIS_TYPES)
def test_composer_passes_the_analysis_type_to_the_mapper(cer_analysis_type):
    """The argument is dead unless ImasComposer forwards it through the factory."""
    composer = ImasComposer(cer_analysis_type=cer_analysis_type)

    assert composer._mappers['charge_exchange'].analysis_type == cer_analysis_type


def test_unknown_analysis_type_is_rejected_at_construction():
    """It is interpolated into every path, so a typo must not surface as a tree error."""
    with pytest.raises(ValueError, match='CERBOGUS'):
        ChargeExchangeMapper(cer_analysis_type='CERBOGUS')


def test_lineid_is_not_affected_by_the_analysis_type():
    """CALIBRATION is shared by the flavours; only the analysis subtrees differ."""
    paths = {ChargeExchangeMapper(cer_analysis_type=flavour)._lineid_path('TANGENTIAL', 1)
             for flavour in CER_ANALYSIS_TYPES}

    assert len(paths) == 1
