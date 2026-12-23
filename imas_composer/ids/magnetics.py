"""
Magnetics IDS Mapping for DIII-D

Maps plasma current, diamagnetic flux, poloidal field probe, flux loop and
loop voltage measurements to IMAS magnetics IDS.
See OMAS: omas/machine_mappings/d3d.py::ip_bt_dflux_data, magnetics_hardware,
          magnetics_probes_data, magnetics_floops_data, magnetics_floops_voltage_data
"""

from pathlib import Path
import json
from typing import Dict, List
import numpy as np
import awkward as ak

from ..core import RequirementStage, Requirement, IDSEntrySpec, NoData
from .base import IDSMapper, efit_digitizer_counts

# Loop voltage ptdata per flux loop identifier: the slow digitizer with the smallest dynamic range
VLOOP_SIGNALS = {
    "PSF1A": "VLOOP",
    "PSF6NA": "VLOOPF6NA",
    "PSI11M": "VLOOPI11M",
    "PSI6A": "VLOOPI6A",
}

# Annotations of the error components (IMAS-DD#195), in the order the error compose functions stack them.
# error_type 0: statistical standard deviation; 1: systematic error expressed as a standard deviation
# The digitizer term is flagged systematic: EFIT's vbit counts are far above quantization noise and
# keep the same floor in physical units across the 12- to 16-bit upgrade, about the
# signal-independent budget of Strait, D3DPM 0202 (position, calibration, pickup, drift), which is
# mostly systematic. Which part of it is statistical is open.
BPOL_ERROR_TYPES = [1, 1]
BPOL_ERROR_DESCRIPTIONS = ["digitizer floor: EFIT's vbit digitizer counts (80 after shot 152000, 10 before)",
                           "compensation error: 3% of |field|, as in EFIT"]
FLOOP_ERROR_TYPES = [1, 1, 1]
FLOOP_ERROR_DESCRIPTIONS = ["digitizer floor: EFIT's vbit digitizer counts (80 after shot 152000, 10 before)",
                            "compensation error: 3% of |flux|, as in EFIT",
                            "position error: 2pi * 1e-9 * r * |Ip|, EFIT's 1e-9 * r * |Ip| per radian"]


class MagneticsMapper(IDSMapper):
    """Maps DIII-D magnetics data to IMAS magnetics IDS."""

    CONFIG_PATH = "magnetics.yaml"

    def __init__(self, **kwargs):
        """Initialize Magnetics mapper."""
        # Initialize base class (loads config, static_values, supported_fields)
        super().__init__()

        # Build IDS specs
        self._build_specs()

    def _load_mhdin(self, shot: int, key: str) -> list:
        """
        Load a magnetics hardware list from mhdin_ods.json.

        Selects the file for the nearest shot boundary <= shot.

        Args:
            shot: Shot number
            key: Key under magnetics (e.g. 'b_field_pol_probe', 'flux_loop')
        """
        machine_desc_dir = Path(__file__).parent.parent / 'machine_description' / 'D3D'
        available = sorted(
            int(d.name) for d in machine_desc_dir.iterdir()
            if d.is_dir() and d.name.isdigit()
        )
        shot_dir = available[0]
        for s in available:
            if s <= shot:
                shot_dir = s
            else:
                break
        json_path = machine_desc_dir / str(shot_dir) / 'mhdin_ods.json'
        with open(json_path) as f:
            data = json.load(f)
        return data['magnetics'][key]

    def _load_probes(self, shot: int) -> list:
        """Load b_field_pol_probe hardware geometry from mhdin_ods.json."""
        return self._load_mhdin(shot, 'b_field_pol_probe')

    def _load_flux_loops(self, shot: int) -> list:
        """Load flux_loop hardware geometry from mhdin_ods.json."""
        return self._load_mhdin(shot, 'flux_loop')

    def _load_fitweights(self, shot: int, name: str) -> list:
        """
        Load fitweight data for the given shot and weight name.

        Parses fitweight.dat using the same logic as D3DFitweight from OMAS _common.py.
        Selects the nearest shot boundary <= shot.

        Args:
            shot: Shot number
            name: Weight name, either 'fwtsi' (flux_loop) or 'fwtmp2' (b_field_pol_probe)
        """
        fitweight_path = Path(__file__).parent.parent / 'machine_description' / 'D3D' / 'fitweight.dat'

        magpri67 = 29
        magpri322 = 31
        magprirdp = 8
        magudom = 5
        maglds = 3
        nsilds = 3
        nsilol = 41

        with open(fitweight_path) as f:
            data = f.read()

        tokens = data.strip().split()
        weights_by_shot = {}
        ishot = None
        for token in tokens:
            ifloat = float(token)
            if ifloat > 100:
                ishot = int(ifloat)
                weights_by_shot[ishot] = []
            else:
                weights_by_shot[ishot].append(ifloat)

        processed = {}
        for irshot, vals in weights_by_shot.items():
            if irshot < 124985:
                mloop = nsilol
            else:
                mloop = nsilol + nsilds

            if irshot < 59350:
                mprobe = magpri67
            elif irshot < 91000:
                mprobe = magpri67 + magpri322
            elif irshot < 100771:
                mprobe = magpri67 + magpri322 + magprirdp
            elif irshot < 124985:
                mprobe = magpri67 + magpri322 + magprirdp + magudom
            else:
                mprobe = magpri67 + magpri322 + magprirdp + magudom + maglds

            processed[irshot] = {
                'fwtsi': vals[0:mloop],
                'fwtmp2': vals[mloop:mloop + mprobe],
            }

        available = sorted(processed.keys())
        selected = available[0]
        for s in available:
            if s <= shot:
                selected = s
            else:
                break

        return processed[selected][name]

    def _load_compfile(self, path: Path) -> dict:
        """
        Parse a compensation file (btcomp, ccomp, or icomp).

        Replicates D3DCompfile.load() from OMAS _common.py.
        Returns {compshot: {compsig: {identifier: coeff}}}.
        """
        with open(path) as f:
            lines = f.readlines()

        result = {}
        compshot = None
        for line in lines:
            linesplit = line.split()
            if not linesplit:
                continue
            try:
                compshot = int(eval(linesplit[0]))
                result[compshot] = {}
                for compsig in linesplit[1:]:
                    result[compshot][compsig.strip("'")] = {}
            except Exception:
                sig = linesplit[0][1:].strip()
                comps = [float(x) for x in linesplit[2:]]
                for comp_val, compsig in zip(comps, result[compshot]):
                    result[compshot][compsig][sig] = comp_val
        return result

    def _get_comp_corrections(self, shot: int) -> list:
        """
        Load all compensation corrections active for the given shot.

        Reads btcomp, ccomp, and icomp; selects the nearest compshot <= shot
        for each. Excludes N1COIL for shots > 112962.

        Returns list of (compsig, coeff_map) tuples where coeff_map is
        {identifier: coeff}. Multiple entries may share the same compsig
        (from different comp files) and are applied sequentially.
        """
        comp_dir = Path(__file__).parent.parent / 'machine_description' / 'D3D'
        corrections = []
        for compfile in ['btcomp', 'ccomp', 'icomp']:
            comp = self._load_compfile(comp_dir / f'{compfile}.dat')
            available = sorted(comp.keys())
            compshot = available[0]
            for s in available:
                if s <= shot:
                    compshot = s
                else:
                    break
            for compsig, coeff_map in comp[compshot].items():
                if compsig == 'N1COIL' and shot > 112962:
                    continue
                corrections.append((compsig, coeff_map))
        return corrections

    def _apply_compensation(
        self,
        corrections: list,
        shot: int,
        raw_data: dict,
        identifier: str,
        channel_data: np.ndarray,
        channel_time: np.ndarray,
    ) -> np.ndarray:
        """
        Apply all compensation corrections to one channel's data array.

        Args:
            corrections: Output of _get_comp_corrections(shot)
            shot: Shot number
            raw_data: Fetched MDS+ data dict
            identifier: Channel identifier (e.g. 'MPI11M067' or 'PSF1A')
            channel_data: Raw data array for the channel
            channel_time: Time array for the channel (seconds)
        """
        result = channel_data.copy()
        for compsig, coeff_map in corrections:
            coeff = coeff_map.get(identifier)
            if coeff is None:
                continue
            key = Requirement(compsig, shot, "__ptdata__").as_key()
            compsig_data = raw_data[key]['data']
            compsig_time = raw_data[key]['times'] / 1000.0
            compsig_interp = np.interp(channel_time, compsig_time, compsig_data)
            result = result - coeff * compsig_interp
        return result

    def _build_specs(self):
        """Build all IDS entry specifications"""

        # Plasma current (Ip) - auxiliary nodes
        self.specs["magnetics._ip_data"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            derive_requirements=self._derive_ip_data_requirements,
            ids_path="magnetics._ip_data",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics._ip_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            derive_requirements=self._derive_ip_time_requirements,
            ids_path="magnetics._ip_time",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics._ip_header"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            derive_requirements=self._derive_ip_header_requirements,
            ids_path="magnetics._ip_header",
            docs_file=self.CONFIG_PATH
        )

        # IPSPR15V (second IP source) - auxiliary nodes
        self.specs["magnetics._ipspr15v_data"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            derive_requirements=self._derive_ipspr15v_data_requirements,
            ids_path="magnetics._ipspr15v_data",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics._ipspr15v_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            derive_requirements=self._derive_ipspr15v_time_requirements,
            ids_path="magnetics._ipspr15v_time",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics._ipspr15v_header"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            derive_requirements=self._derive_ipspr15v_header_requirements,
            ids_path="magnetics._ipspr15v_header",
            docs_file=self.CONFIG_PATH
        )

        # Diamagnetic flux - auxiliary nodes
        self.specs["magnetics._diamag_data"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            derive_requirements=self._derive_diamag_data_requirements,
            ids_path="magnetics._diamag_data",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics._diamag_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            derive_requirements=self._derive_diamag_time_requirements,
            ids_path="magnetics._diamag_time",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics._diamag_header"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            derive_requirements=self._derive_diamag_header_requirements,
            ids_path="magnetics._diamag_header",
            docs_file=self.CONFIG_PATH
        )

        # User-facing fields - COMPUTED stage
        # Note: ip and diamagnetic_flux are arrays (dimension 0 is measurement index)
        self.specs["magnetics.ip.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._ip_data", "magnetics._ipspr15v_data"],
            compose=self._compose_ip_data,
            ids_path="magnetics.ip.data",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.ip.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._ip_time", "magnetics._ipspr15v_time"],
            compose=self._compose_ip_time,
            ids_path="magnetics.ip.time",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.ip.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._ip_data", "magnetics._ip_header",
                        "magnetics._ipspr15v_data", "magnetics._ipspr15v_header"],
            compose=self._compose_ip_data_error_upper,
            ids_path="magnetics.ip.data_error_upper",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.ip.method_name"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=self._compose_ip_method_name,
            ids_path="magnetics.ip.method_name",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.diamagnetic_flux.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._diamag_data"],
            compose=self._compose_diamagnetic_flux_data,
            ids_path="magnetics.diamagnetic_flux.data",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.diamagnetic_flux.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._diamag_time"],
            compose=self._compose_diamagnetic_flux_time,
            ids_path="magnetics.diamagnetic_flux.time",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.diamagnetic_flux.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._diamag_data", "magnetics._diamag_header"],
            compose=self._compose_diamagnetic_flux_data_error_upper,
            ids_path="magnetics.diamagnetic_flux.data_error_upper",
            docs_file=self.CONFIG_PATH
        )

        # Compensation signals - auxiliary nodes (shared by bpol and floop)
        self.specs["magnetics._comp_data"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=self._derive_comp_data_requirements,
            ids_path="magnetics._comp_data",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics._comp_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=self._derive_comp_time_requirements,
            ids_path="magnetics._comp_time",
            docs_file=self.CONFIG_PATH
        )

        # b_field_pol_probe - auxiliary nodes (hardware-derived MDSplus requirements)
        self.specs["magnetics._bpol_data"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=self._derive_bpol_data_requirements,
            ids_path="magnetics._bpol_data",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics._bpol_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=self._derive_bpol_time_requirements,
            ids_path="magnetics._bpol_time",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics._bpol_header"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=self._derive_bpol_header_requirements,
            ids_path="magnetics._bpol_header",
            docs_file=self.CONFIG_PATH
        )

        # b_field_pol_probe - hardware geometry (from mhdin_ods.json)
        self.specs["magnetics.b_field_pol_probe.identifier"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([p['identifier'] for p in self._load_probes(shot)]),
            ids_path="magnetics.b_field_pol_probe.identifier",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.name"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([p['name'] for p in self._load_probes(shot)]),
            ids_path="magnetics.b_field_pol_probe.name",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.length"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([p['length'] for p in self._load_probes(shot)]),
            ids_path="magnetics.b_field_pol_probe.length",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.poloidal_angle"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([p['poloidal_angle'] for p in self._load_probes(shot)]),
            ids_path="magnetics.b_field_pol_probe.poloidal_angle",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.position.r"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([p['position']['r'] for p in self._load_probes(shot)]),
            ids_path="magnetics.b_field_pol_probe.position.r",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.position.z"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([p['position']['z'] for p in self._load_probes(shot)]),
            ids_path="magnetics.b_field_pol_probe.position.z",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.toroidal_angle"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([p['toroidal_angle'] for p in self._load_probes(shot)]),
            ids_path="magnetics.b_field_pol_probe.toroidal_angle",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.turns"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([p['turns'] for p in self._load_probes(shot)]),
            ids_path="magnetics.b_field_pol_probe.turns",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.type.index"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([p['type']['index'] for p in self._load_probes(shot)]),
            ids_path="magnetics.b_field_pol_probe.type.index",
            docs_file=self.CONFIG_PATH
        )

        # b_field_pol_probe - time-series data (from MDSplus)
        self.specs["magnetics.b_field_pol_probe.field.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._bpol_data", "magnetics._bpol_time", "magnetics._comp_data", "magnetics._comp_time"],
            compose=self._compose_bpol_field_data,
            ids_path="magnetics.b_field_pol_probe.field.data",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.field.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._bpol_time"],
            compose=self._compose_bpol_field_time,
            ids_path="magnetics.b_field_pol_probe.field.time",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.field.validity"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._bpol_data"],
            compose=self._compose_bpol_field_validity,
            ids_path="magnetics.b_field_pol_probe.field.validity",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.field.error"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._bpol_data", "magnetics._bpol_time", "magnetics._bpol_header", "magnetics._comp_data", "magnetics._comp_time"],
            compose=self._compose_bpol_field_error,
            ids_path="magnetics.b_field_pol_probe.field.error",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.field.error_type"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([BPOL_ERROR_TYPES] * len(self._load_probes(shot)), dtype=int),
            ids_path="magnetics.b_field_pol_probe.field.error_type",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.field.error_description"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([BPOL_ERROR_DESCRIPTIONS] * len(self._load_probes(shot))),
            ids_path="magnetics.b_field_pol_probe.field.error_description",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.b_field_pol_probe.field.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._bpol_data", "magnetics._bpol_time", "magnetics._bpol_header", "magnetics._comp_data", "magnetics._comp_time"],
            compose=self._compose_bpol_field_data_error_upper,
            ids_path="magnetics.b_field_pol_probe.field.data_error_upper",
            docs_file=self.CONFIG_PATH
        )

        # flux_loop - auxiliary nodes
        self.specs["magnetics._floop_data"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=self._derive_floop_data_requirements,
            ids_path="magnetics._floop_data",
            docs_file=self.CONFIG_PATH
        )

        # flux_loop uses homogeneous_time=True: all loops share one time base.
        # Only one dim_of requirement is needed (from the first loop identifier).
        self.specs["magnetics._floop_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=self._derive_floop_time_requirements,
            ids_path="magnetics._floop_time",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics._floop_header"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=self._derive_floop_header_requirements,
            ids_path="magnetics._floop_header",
            docs_file=self.CONFIG_PATH
        )

        # flux_loop - hardware geometry (from mhdin_ods.json)
        self.specs["magnetics.flux_loop.identifier"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([f['identifier'] for f in self._load_flux_loops(shot)]),
            ids_path="magnetics.flux_loop.identifier",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.flux_loop.name"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([f['name'] for f in self._load_flux_loops(shot)]),
            ids_path="magnetics.flux_loop.name",
            docs_file=self.CONFIG_PATH
        )
        # This needs to be an array not a floating point
        self.specs["magnetics.flux_loop.position.r"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([[f['position'][i]['r'] for i in range(len(f['position']))] for f in self._load_flux_loops(shot)]),
            ids_path="magnetics.flux_loop.position.r",
            docs_file=self.CONFIG_PATH
        )
        # This needs to be an array not a floating point
        self.specs["magnetics.flux_loop.position.z"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([[f['position'][i]['z'] for i in range(len(f['position']))] for f in self._load_flux_loops(shot)]),
            ids_path="magnetics.flux_loop.position.z",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.flux_loop.type.index"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.ones(len(self._load_flux_loops(shot)), dtype=int),
            ids_path="magnetics.flux_loop.type.index",
            docs_file=self.CONFIG_PATH
        )

        # flux_loop - time-series data (from MDSplus)
        self.specs["magnetics.flux_loop.flux.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._floop_data", "magnetics._floop_time", "magnetics._comp_data", "magnetics._comp_time"],
            compose=self._compose_floop_flux_data,
            ids_path="magnetics.flux_loop.flux.data",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.flux_loop.flux.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._floop_time"],
            compose=self._compose_floop_flux_time,
            ids_path="magnetics.flux_loop.flux.time",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.flux_loop.flux.validity"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._floop_data"],
            compose=self._compose_floop_flux_validity,
            ids_path="magnetics.flux_loop.flux.validity",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.flux_loop.flux.error"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._floop_data", "magnetics._floop_time", "magnetics._floop_header", "magnetics._comp_data", "magnetics._comp_time", "magnetics._ip_data", "magnetics._ip_time"],
            compose=self._compose_floop_flux_error,
            ids_path="magnetics.flux_loop.flux.error",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.flux_loop.flux.error_type"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([FLOOP_ERROR_TYPES] * len(self._load_flux_loops(shot)), dtype=int),
            ids_path="magnetics.flux_loop.flux.error_type",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.flux_loop.flux.error_description"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=lambda shot, _: np.array([FLOOP_ERROR_DESCRIPTIONS] * len(self._load_flux_loops(shot))),
            ids_path="magnetics.flux_loop.flux.error_description",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.flux_loop.flux.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._floop_data", "magnetics._floop_time", "magnetics._floop_header", "magnetics._comp_data", "magnetics._comp_time", "magnetics._ip_data", "magnetics._ip_time"],
            compose=self._compose_floop_flux_data_error_upper,
            ids_path="magnetics.flux_loop.flux.data_error_upper",
            docs_file=self.CONFIG_PATH
        )

        # flux_loop loop voltage - auxiliary nodes
        self.specs["magnetics._vloop_data"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=self._derive_vloop_data_requirements,
            ids_path="magnetics._vloop_data",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics._vloop_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=self._derive_vloop_time_requirements,
            ids_path="magnetics._vloop_time",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics._vloop_header"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=self._derive_vloop_header_requirements,
            ids_path="magnetics._vloop_header",
            docs_file=self.CONFIG_PATH
        )

        # flux_loop - loop voltage time-series data (from MDSplus, empty for loops without a VLOOP signal)
        self.specs["magnetics.flux_loop.voltage.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._vloop_data"],
            compose=self._compose_floop_voltage_data,
            ids_path="magnetics.flux_loop.voltage.data",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.flux_loop.voltage.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._vloop_time"],
            compose=self._compose_floop_voltage_time,
            ids_path="magnetics.flux_loop.voltage.time",
            docs_file=self.CONFIG_PATH
        )

        self.specs["magnetics.flux_loop.voltage.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["magnetics._vloop_data", "magnetics._vloop_header"],
            compose=self._compose_floop_voltage_data_error_upper,
            ids_path="magnetics.flux_loop.voltage.data_error_upper",
            docs_file=self.CONFIG_PATH
        )

    # Requirement derivation functions
    def _derive_ip_data_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive requirements for IP (data, time, and header bundled under __ptdata__ key)."""
        return [Requirement("IP", shot, "__ptdata__")]

    def _derive_ip_time_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive requirements for IP time (same key as data — deduplication handles it)."""
        return [Requirement("IP", shot, "__ptdata__")]

    def _derive_ip_header_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive requirements for IP header (same key as data — deduplication handles it)."""
        return [Requirement("IP", shot, "__ptdata__")]

    def _derive_ipspr15v_data_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive requirements for IPSPR15V (data, time, and header bundled under __ptdata__ key)."""
        return [Requirement("IPSPR15V", shot, "__ptdata__")]

    def _derive_ipspr15v_time_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive requirements for IPSPR15V time (same key as data — deduplication handles it)."""
        return [Requirement("IPSPR15V", shot, "__ptdata__")]

    def _derive_ipspr15v_header_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive requirements for IPSPR15V header (same key as data — deduplication handles it)."""
        return [Requirement("IPSPR15V", shot, "__ptdata__")]

    def _derive_diamag_data_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive requirements for DIAMAG3 (data, time, and header bundled under __ptdata__ key)."""
        return [Requirement("DIAMAG3", shot, "__ptdata__")]

    def _derive_diamag_time_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive requirements for DIAMAG3 time (same key as data — deduplication handles it)."""
        return [Requirement("DIAMAG3", shot, "__ptdata__")]

    def _derive_diamag_header_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive requirements for DIAMAG3 header (same key as data — deduplication handles it)."""
        return [Requirement("DIAMAG3", shot, "__ptdata__")]

    def _derive_comp_data_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive ptdata requirements for all compensation signals (btcomp, ccomp, icomp)."""
        corrections = self._get_comp_corrections(shot)
        seen = set()
        reqs = []
        for compsig, _ in corrections:
            if compsig not in seen:
                seen.add(compsig)
                reqs.append(Requirement(compsig, shot, "__ptdata__"))
        return reqs

    def _derive_comp_time_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive compensation signal time requirements (same keys as data — dedup handles it)."""
        return self._derive_comp_data_requirements(shot, _raw_data)

    def _derive_bpol_data_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive ptdata requirements for all b_field_pol_probe channels."""
        probes = self._load_probes(shot)
        return [Requirement(p["identifier"], shot, "__ptdata__") for p in probes]

    def _derive_bpol_time_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive b_field_pol_probe time requirements (same keys as data — dedup handles it)."""
        return self._derive_bpol_data_requirements(shot, _raw_data)

    def _derive_bpol_header_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive b_field_pol_probe header requirements (same keys as data — dedup handles it)."""
        return self._derive_bpol_data_requirements(shot, _raw_data)

    def _derive_floop_data_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive ptdata requirements for all flux_loop channels."""
        loops = self._load_flux_loops(shot)
        return [Requirement(f["identifier"], shot, "__ptdata__") for f in loops]

    def _derive_floop_time_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive flux_loop time requirements (same keys as data — dedup handles it)."""
        return self._derive_floop_data_requirements(shot, _raw_data)

    def _derive_floop_header_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive flux_loop header requirements (same keys as data — dedup handles it)."""
        return self._derive_floop_data_requirements(shot, _raw_data)

    def _derive_vloop_data_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive ptdata requirements for the loop voltage of each flux loop that has a VLOOP signal."""
        loops = self._load_flux_loops(shot)
        return [Requirement(VLOOP_SIGNALS[f["identifier"]], shot, "__ptdata__")
                for f in loops if f["identifier"] in VLOOP_SIGNALS]

    def _derive_vloop_time_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive loop voltage time requirements (same keys as data — dedup handles it)."""
        return self._derive_vloop_data_requirements(shot, _raw_data)

    def _derive_vloop_header_requirements(self, shot: int, _raw_data: dict) -> List[Requirement]:
        """Derive loop voltage header requirements (same keys as data — dedup handles it)."""
        return self._derive_vloop_data_requirements(shot, _raw_data)

    # Compose functions
    def _compose_ip_data(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Get plasma current data.

        Returns awkward array of shape (n_measurements,) where each element is a 1D time series.
        For DIII-D: 2 measurements (IP and IPSPR15V) with different time bases.
        """
        # Get first IP source (already in Amperes)
        ip_key = Requirement("IP", shot, "__ptdata__").as_key()
        ip_data = raw_data[ip_key]['data']

        # Get second IP source (IPSPR15V) and convert units
        # IPSPR15V is in units of 2 V/MA, multiply by 500e3 to convert to Amperes
        ipspr15v_key = Requirement("IPSPR15V", shot, "__ptdata__").as_key()
        ipspr15v_data = raw_data[ipspr15v_key]['data'] * 500e3

        # Return as awkward array (ragged array for different time bases)
        return ak.Array([ip_data, ipspr15v_data])

    def _compose_ip_time(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Get plasma current time base with unit conversion.

        From OMAS: dim_of(...,0)/1000. (convert ms to s)
        Returns awkward array of shape (n_measurements,) where each element is a 1D time series.
        For DIII-D: 2 measurements (IP and IPSPR15V) with potentially different time bases.
        """
        # Get first IP source time
        ip_key = Requirement("IP", shot, "__ptdata__").as_key()
        ip_time = raw_data[ip_key]['times'] / 1000.0

        # Get second IP source time (IPSPR15V)
        ipspr15v_key = Requirement("IPSPR15V", shot, "__ptdata__").as_key()
        ipspr15v_time = raw_data[ipspr15v_key]['times'] / 1000.0

        # Return as awkward array (ragged array for different time bases)
        return ak.Array([ip_time, ipspr15v_time])

    def _compose_ip_data_error_upper(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Compute uncertainty for plasma current.

        IP: abs(header[3] * header[4]) * ones(nt) * efit_digitizer_counts(shot), EFIT's digitizer floor,
        where header is the ptdata rarray for IP.
        IPSPR15V: abs(header[3] * header[4]) * ones(nt) * 10.0, as in OMAS. EFIT does not use IPSPR15V, and its
        header is that of processed real data (dfi 2203) with header[3] * header[4] = 1, not a digitizer count.
        Returns awkward array of shape (n_measurements,) where each element is a 1D time series.
        For DIII-D: 2 measurements (IP and IPSPR15V) with different time bases.
        """
        # Get the first IP source data to determine time length
        ip_key = Requirement("IP", shot, "__ptdata__").as_key()
        nt_ip = len(raw_data[ip_key]['data'])
        ip_header = raw_data[ip_key]['rarray']

        ip_error = np.abs(ip_header[3] * ip_header[4]) * np.ones(nt_ip) * efit_digitizer_counts(shot)

        # Get the second IP source (IPSPR15V) data to determine time length
        ipspr15v_key = Requirement("IPSPR15V", shot, "__ptdata__").as_key()
        nt_ipspr15v = len(raw_data[ipspr15v_key]['data'])
        ipspr15v_header = raw_data[ipspr15v_key]['rarray']

        # Since IPSPR15V is in units of 2 V/MA, the error also needs to be scaled by 500e3
        ipspr15v_error = np.abs(ipspr15v_header[3] * ipspr15v_header[4]) * np.ones(nt_ipspr15v) * 10.0 * 500e3

        # Return as awkward array (ragged array for different time bases)
        return ak.Array([ip_error, ipspr15v_error])

    def _compose_ip_method_name(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Get method names for IP measurements.

        Returns array of strings with length n_measurements.
        For DIII-D: ["IP", "IPSPR15V"] - two IP source names.
        """
        return np.array(["IP", "IPSPR15V"], dtype=str)

    def _compose_diamagnetic_flux_data(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Get diamagnetic flux data with unit conversion.

        From OMAS: data * 1e-3 (convert to Weber)
        Returns array of shape (n_measurements, n_time).
        For DIII-D: (1, n_time) - single diamagnetic flux measurement.
        """
        key = Requirement("DIAMAG3", shot, "__ptdata__").as_key()
        # Add measurement dimension: (n_time,) -> (1, n_time)
        return (raw_data[key]['data'] * 1e-3)[np.newaxis, :]

    def _compose_diamagnetic_flux_time(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Get diamagnetic flux time base with unit conversion.

        From OMAS: dim_of(...,0)/1000. (convert ms to s)
        Returns array of shape (n_measurements, n_time).
        For DIII-D: (1, n_time) - single diamagnetic flux measurement.
        """
        key = Requirement("DIAMAG3", shot, "__ptdata__").as_key()
        # Add measurement dimension: (n_time,) -> (1, n_time)
        return (raw_data[key]['times'] / 1000.0)[np.newaxis, :]

    def _compose_diamagnetic_flux_data_error_upper(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Compute uncertainty for diamagnetic flux.

        From OMAS: abs(header[3] * header[4]) * ones(nt) * 10.0 / 1000.0
        where header is the ptdata rarray for DIAMAG3
        Returns array of shape (n_measurements, n_time).
        For DIII-D: (1, n_time) - single diamagnetic flux measurement.
        """
        key = Requirement("DIAMAG3", shot, "__ptdata__").as_key()
        nt = len(raw_data[key]['data'])
        header = raw_data[key]['rarray']

        # OMAS formula: abs(header[3] * header[4]) * ones(nt) / 100.0
        # Add measurement dimension: (n_time,) -> (1, n_time)
        return (np.abs(header[3] * header[4]) * np.ones(nt) / 100.0)[np.newaxis, :]

    def _compose_bpol_field_data(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Get b_field_pol_probe field data per channel with compensation applied.

        From OMAS: the probe ptdata pointname minus compensation corrections
        from btcomp, ccomp, icomp (applied only to valid channels).
        A probe without data keeps its slot with an empty array, so the probe
        arrays stay aligned with the hardware fields.
        Returns ragged awkward array of shape (n_probes, n_time).
        """
        probes = self._load_probes(shot)
        corrections = self._get_comp_corrections(shot)
        result = []
        for p in probes:
            key = Requirement(p["identifier"], shot, "__ptdata__").as_key()
            if isinstance(raw_data[key], NoData):
                result.append(np.array([]))
                continue
            data = raw_data[key]['data']
            time_s = raw_data[key]['times'] / 1000.0
            result.append(self._apply_compensation(corrections, shot, raw_data, p['identifier'], data, time_s))
        return ak.Array(result)

    def _compose_bpol_field_time(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Get b_field_pol_probe time base per channel with unit conversion.

        From OMAS: dim_of(...,0) / 1000 (convert ms to s).
        A probe without data has an empty time base.
        Returns ragged awkward array of shape (n_probes, n_time).
        """
        probes = self._load_probes(shot)
        signals = [raw_data[Requirement(p["identifier"], shot, "__ptdata__").as_key()] for p in probes]
        return ak.Array([
            np.array([]) if isinstance(signal, NoData) else signal['times'] / 1000.0
            for signal in signals
        ])

    def _compose_bpol_field_validity(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Get validity flags for b_field_pol_probe channels.

        0 = valid, -2 = invalid (data fetch failed or fitweight < 0.5).
        Returns array of shape (n_probes,).
        """
        probes = self._load_probes(shot)
        weights = self._load_fitweights(shot, 'fwtmp2')
        result = []
        for k, p in enumerate(probes):
            key = Requirement(p["identifier"], shot, "__ptdata__").as_key()
            data_missing = (key not in raw_data or isinstance(raw_data[key], NoData)
                            or len(raw_data[key]['data']) <= 1)
            weight_invalid = k < len(weights) and weights[k] < 0.5
            result.append(-2 if data_missing or weight_invalid else 0)
        return np.array(result, dtype=int)

    def _compose_bpol_field_error(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Compute uncertainty components for b_field_pol_probe channels, shape (2, n_time) per probe.

        Element 0: systematic uncertainty, digitizer floor abs(header[3]*header[4]) * ones(nt) * n_counts
        Element 1: systematic uncertainty, 0.03 * abs(compensated_data) (EFIT's estimate of the
                   compensation error)
        where header is the ptdata rarray for the probe pointname and n_counts = efit_digitizer_counts(shot).
        OMAS and EFIT combine the two by fmax; this keeps them separate.
        field.error_type and field.error_description annotate the components (BPOL_ERROR_TYPES,
        BPOL_ERROR_DESCRIPTIONS), which must follow the order stacked here.
        Both components are inf for channels with invalid data or fitweight < 0.5.
        Returns ragged awkward array of shape (n_probes, 2, n_time).
        """
        probes = self._load_probes(shot)
        weights = self._load_fitweights(shot, 'fwtmp2')
        corrections = self._get_comp_corrections(shot)
        result = []
        for k, p in enumerate(probes):
            key = Requirement(p["identifier"], shot, "__ptdata__").as_key()
            data = np.array([]) if isinstance(raw_data[key], NoData) else raw_data[key]['data']
            nt = len(data)
            data_missing = nt <= 1
            weight_invalid = k < len(weights) and weights[k] < 0.5
            if data_missing or weight_invalid:
                result.append(np.full((2, nt), np.inf))
            else:
                time_s = raw_data[key]['times'] / 1000.0
                compensated = self._apply_compensation(corrections, shot, raw_data, p['identifier'], data, time_s)
                header = raw_data[key]['rarray']
                digi_error = np.abs(header[3] * header[4]) * np.ones(nt) * efit_digitizer_counts(shot)
                rel_error = 0.03 * np.abs(compensated)
                result.append(np.stack([digi_error, rel_error]))
        return ak.Array(result)

    def _compose_bpol_field_data_error_upper(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Compute total uncertainty for b_field_pol_probe channels: the sum of the components of field.error.

        Differs from OMAS, which takes the fmax of the components.
        Returns ragged awkward array of shape (n_probes, n_time).
        """
        return ak.sum(self._compose_bpol_field_error(shot, raw_data), axis=1)

    def _compose_floop_flux_data(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Get flux_loop flux data per channel with compensation and differential-to-total conversion.

        From OMAS magnetics_floops_data (store_differential=False, nref=0):
          1. Fetch ptdata per loop
          2. Apply compensation corrections (btcomp, ccomp, icomp) for valid channels
          3. Convert differential fluxes to total by adding reference loop (index 0) data
        Returns ragged awkward array of shape (n_loops, n_time).
        """
        loops = self._load_flux_loops(shot)
        corrections = self._get_comp_corrections(shot)
        result = []
        all_time = []
        for f in loops:
            key = Requirement(f["identifier"], shot, "__ptdata__").as_key()
            data = raw_data[key]['data'] * -2 * np.pi # COCOS transformation
            time_s = raw_data[key]['times'] / 1000.0
            result.append(self._apply_compensation(corrections, shot, raw_data, f['identifier'], data, time_s))
            all_time.append(time_s)

        # Differential-to-total conversion: add reference loop (nref=0) to all other valid loops
        ref_data = np.asarray(result[0])
        for k in range(1, len(loops)):
            data_k = np.asarray(result[k])
            if len(data_k) < 2:
                continue
            elif len(data_k) == len(ref_data):
                result[k] = data_k + ref_data
            else:
                ref_time = np.asarray(all_time[0])
                time_k = np.asarray(all_time[k])
                ref_interp = np.interp(time_k, ref_time, ref_data,
                                       left=0.0, right=0.0)
                result[k] = data_k + ref_interp
        return ak.Array(result)

    def _compose_floop_flux_time(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Get flux_loop time base with unit conversion.

        From OMAS: dim_of(...,0) / 1000 (convert ms to s).
        Returns ragged awkward array of shape (n_loops, n_time).
        """
        loops = self._load_flux_loops(shot)
        return ak.Array([
            raw_data[Requirement(f["identifier"], shot, "__ptdata__").as_key()]['times'] / 1000.0
            for f in loops
        ])

    def _compose_floop_flux_validity(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Get validity flags for flux_loop channels.

        0 = valid, -2 = invalid (data fetch failed or fitweight < 0.5).
        Returns array of shape (n_loops,).
        """
        loops = self._load_flux_loops(shot)
        weights = self._load_fitweights(shot, 'fwtsi')
        result = []
        for k, f in enumerate(loops):
            key = Requirement(f["identifier"], shot, "__ptdata__").as_key()
            data_missing = key not in raw_data or len(raw_data[key]['data']) <= 1
            weight_invalid = k < len(weights) and weights[k] < 0.5
            result.append(-2 if data_missing or weight_invalid else 0)
        return np.array(result, dtype=int)

    def _compose_floop_flux_error(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Compute uncertainty components for flux_loop channels, shape (3, n_time) per loop.

        Element 0: systematic uncertainty, digitizer floor 2pi * n_counts * abs(header[3]*header[4]) * ones(nt)
        Element 1: systematic uncertainty, 0.03 * abs(compensated_data) (EFIT's estimate of the
                   compensation error)
        Element 2: systematic uncertainty, flux loop position error 2pi * 1e-9 * position.r * abs(Ip)
        where n_counts = efit_digitizer_counts(shot). The raw flux, the header and EFIT's position term are
        per radian; the 2pi converts the digitizer and position terms to Wb, as flux.data is.
        flux.error_type and flux.error_description annotate the components (FLOOP_ERROR_TYPES,
        FLOOP_ERROR_DESCRIPTIONS), which must follow the order stacked here.

        From OMAS magnetics_floops_data (store_differential=False, nref=0), which combines the
        components by fmax; this keeps them separate. All components are inf for invalid channels
        (data missing or fitweight < 0.5).

        As in OMAS, the uncertainty of the reference loop (index 0) is not propagated into the
        other loops. flux.data adds the reference loop to every differential loop, a normalization
        common to all loops: its error is one offset shared by them, not an independent error of each,
        and a consumer that fits the reference offset (IDA, EFIT) absorbs it. Each loop carries the
        terms of its own measurement, the reference loop its own.
        Returns ragged awkward array of shape (n_loops, 3, n_time).
        """
        loops = self._load_flux_loops(shot)
        weights = self._load_fitweights(shot, 'fwtsi')
        corrections = self._get_comp_corrections(shot)

        result = []
        for k, f in enumerate(loops):
            key = Requirement(f["identifier"], shot, "__ptdata__").as_key()
            data = raw_data[key]['data'] * -2 * np.pi # COCOS transformation
            time_s = raw_data[key]['times'] / 1000.0
            nt = len(data)
            data_missing = nt <= 1
            weight_invalid = k < len(weights) and weights[k] < 0.5
            if data_missing or weight_invalid:
                result.append(np.full((3, nt), np.inf))
            else:
                compensated = self._apply_compensation(corrections, shot, raw_data, f['identifier'], data, time_s)
                header = raw_data[key]['rarray']
                digi_error = 2 * np.pi * efit_digitizer_counts(shot) * np.abs(header[3] * header[4]) * np.ones(nt)
                rel_error = 0.03 * np.abs(compensated)
                # Interpolate Ip to flux loop time base for position_error term
                ip_key = Requirement("IP", shot, "__ptdata__").as_key()
                Ip = np.interp(time_s, np.ravel(raw_data[ip_key]['times']) / 1000.0,
                            np.ravel(raw_data[ip_key]['data']), left=0.0, right=0.0)
                position_r = f['position'][0]['r']
                position_error = 2 * np.pi * 1.e-9 * position_r * np.abs(Ip)
                result.append(np.stack([digi_error, rel_error, position_error]))
        return ak.Array(result)

    def _compose_floop_flux_data_error_upper(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Compute total uncertainty for flux_loop channels: the sum of the components of flux.error.

        Differs from OMAS, which takes the fmax of the components.
        Returns ragged awkward array of shape (n_loops, n_time).
        """
        return ak.sum(self._compose_floop_flux_error(shot, raw_data), axis=1)

    def _compose_floop_voltage_data(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Get loop voltage data per flux loop.

        From OMAS magnetics_floops_voltage_data: ptdata of the VLOOP signal measured on the loop.
        No COCOS sign change: loop voltage transforms as 'TOR', which is +1 from COCOS 7 to 11.
        Returns ragged awkward array of shape (n_loops, n_time), empty for loops without a VLOOP signal.
        """
        loops = self._load_flux_loops(shot)
        result = []
        for f in loops:
            if f["identifier"] not in VLOOP_SIGNALS:
                result.append(np.array([]))
                continue
            key = Requirement(VLOOP_SIGNALS[f["identifier"]], shot, "__ptdata__").as_key()
            result.append(raw_data[key]['data'])
        return ak.Array(result)

    def _compose_floop_voltage_time(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Get loop voltage time base per flux loop with unit conversion.

        From OMAS: dim_of(...,0) / 1000 (convert ms to s).
        Returns ragged awkward array of shape (n_loops, n_time), empty for loops without a VLOOP signal.
        """
        loops = self._load_flux_loops(shot)
        result = []
        for f in loops:
            if f["identifier"] not in VLOOP_SIGNALS:
                result.append(np.array([]))
                continue
            key = Requirement(VLOOP_SIGNALS[f["identifier"]], shot, "__ptdata__").as_key()
            result.append(raw_data[key]['times'] / 1000.0)
        return ak.Array(result)

    def _compose_floop_voltage_data_error_upper(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Compute loop voltage uncertainty per flux loop.

        From OMAS: abs(header[3] * header[4]) * ones(nt) * 10.0
        where header is the ptdata rarray for the VLOOP signal.
        Returns ragged awkward array of shape (n_loops, n_time), empty for loops without a VLOOP signal.
        """
        loops = self._load_flux_loops(shot)
        result = []
        for f in loops:
            if f["identifier"] not in VLOOP_SIGNALS:
                result.append(np.array([]))
                continue
            key = Requirement(VLOOP_SIGNALS[f["identifier"]], shot, "__ptdata__").as_key()
            nt = len(raw_data[key]['data'])
            header = raw_data[key]['rarray']
            k = header[3] # inherent number
            rcg = header[4] # integrator calibration factor
            result.append(np.abs(k * rcg) * np.ones(nt) * 6.02) # Est. 6 bit of noise variance using 200000 and Vloop
        return ak.Array(result)

    def get_specs(self) -> Dict[str, IDSEntrySpec]:
        return self.specs
