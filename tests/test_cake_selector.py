"""Tests of the CakeSelector widget that need no D3DRDB connection."""

import os

import pytest

# A headless run (CI) has no display to open the widgets on.
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
# pyqtgraph prefers PySide6 if it is installed, the plots run on PyQt5.
os.environ['PYQTGRAPH_QT_LIB'] = 'PyQt5'

from pyqtgraph.Qt import QT_LIB, QtWidgets

from imas_composer.plots.cake_selector import STANDARD_EFIT_TAG, CakeSelector


@pytest.fixture(scope='module')
def qt_application():
    """The QApplication every widget needs, shared by the tests of this module."""
    assert QT_LIB == 'PyQt5', f'pyqtgraph was imported with {QT_LIB} before this module could select PyQt5'
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.mark.parametrize('flavor', [STANDARD_EFIT_TAG, 'IRI_CAKE02', 'CAKE_FDP'])
def test_initial_tag_is_shown(qt_application, flavor):
    """The tag passed to the constructor is the one shown, before D3DRDB has listed any tags.

    D3DRDB is never queried here: its queries are started by timers, and no event loop runs.
    """
    selector = CakeSelector(shot=203877, flavor=flavor, show_profiles=False)
    assert selector._flavor_combo.currentText() == flavor


@pytest.mark.parametrize('flavor', [STANDARD_EFIT_TAG, 'IRI_CAKE02'])
def test_initial_tag_survives_tag_list(qt_application, monkeypatch, flavor):
    """Listing the tags of D3DRDB keeps the tag passed to the constructor."""
    selector = CakeSelector(shot=-1, flavor=flavor, show_profiles=False)
    # would query D3DRDB for the shots of the tag
    monkeypatch.setattr(selector, '_populate_shots', lambda: None)
    selector._on_tags_found(['CAKE_FDP', 'IRI_CAKE02'])
    assert selector._flavor_combo.currentText() == flavor
