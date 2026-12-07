"""
Thomson Scattering IDS Mapping for DIII-D

See OMAS: omas/machine_mappings/d3d.py::thomson_scattering_data
"""

from typing import Dict, Iterator, List, Optional, Tuple
import numpy as np
import awkward as ak

from ..core import RequirementStage, Requirement, IDSEntrySpec
from .base import IDSMapper


class ThomsonScatteringMapper(IDSMapper):
    """Maps DIII-D Thomson scattering data to IMAS thomson_scattering IDS."""

    SYSTEMS = ['TANGENTIAL', 'DIVERTOR', 'CORE']
    REVISION = 'BLESSED'

    # Channels at a major radius above this value [m] are flagged as "wide" in
    # channel.name. Same threshold as the subsystem split in ida_lite.
    WIDE_LENS_MIN_R = 2.2

    DOCS_PATH = "thomson_scattering.yaml"
    CONFIG_PATH = "thomson_scattering.yaml"

    def __init__(self, **kwargs):
        # Initialize base class (loads config, static_values, supported_fields)
        super().__init__()

        # Build IDS specs
        self._build_specs()

    def _get_calib_nums_path(self) -> str:
        """Get MDSplus path for calibration numbers."""
        return f'.ts.{self.REVISION}.header.calib_nums'

    def _get_system_coordinate_path(self, system: str, coordinate: str) -> str:
        """Get MDSplus path for system coordinate (R, Z, PHI)."""
        return f'.TS.{self.REVISION}.{system}:{coordinate}'

    def _get_system_measurement_path(self, system: str, quantity: str) -> str:
        """Get MDSplus path for system measurement (DENSITY, TEMP, TIME, etc)."""
        return f'.TS.{self.REVISION}.{system}:{quantity}'

    def _get_hwmap_path(self, system: str) -> str:
        """Get MDSplus path for hardware map."""
        return f'.{system}.hwmapints'
    
    def _build_specs(self):
        """Build all IDS entry specifications"""
        
        # Internal dependencies
        self.specs["thomson_scattering._calib_nums"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[
                Requirement(self._get_calib_nums_path(), 0, 'ELECTRONS')
            ],
            ids_path="thomson_scattering._calib_nums",
            docs_file=self.DOCS_PATH
        )
        
        self.specs["thomson_scattering._hwmap"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=["thomson_scattering._calib_nums"],
            derive_requirements=self._derive_hwmap_requirements,
            ids_path="thomson_scattering._hwmap",
            docs_file=self.DOCS_PATH
        )
        
        # Split position requirements by coordinate to avoid unnecessary coupling
        self.specs["thomson_scattering._position_r"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=["thomson_scattering._calib_nums"],
            derive_requirements=lambda shot, raw: self._derive_position_requirements(shot, raw, 'R'),
            ids_path="thomson_scattering._position_r",
            docs_file=self.DOCS_PATH
        )

        self.specs["thomson_scattering._position_z"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=["thomson_scattering._calib_nums"],
            derive_requirements=lambda shot, raw: self._derive_position_requirements(shot, raw, 'Z'),
            ids_path="thomson_scattering._position_z",
            docs_file=self.DOCS_PATH
        )

        self.specs["thomson_scattering._position_phi"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=["thomson_scattering._calib_nums"],
            derive_requirements=lambda shot, raw: self._derive_position_requirements(shot, raw, 'PHI'),
            ids_path="thomson_scattering._position_phi",
            docs_file=self.DOCS_PATH
        )

        # R of every system: a system with a non-empty R is active, and its channels are those of R.
        # Every channel field depends on it, so that all of them list the same channels; see
        # _get_active_channels.
        self.specs["thomson_scattering._system_availability"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=["thomson_scattering._calib_nums"],
            derive_requirements=lambda shot, raw: self._derive_position_requirements(shot, raw, 'R'),
            ids_path="thomson_scattering._system_availability",
            docs_file=self.DOCS_PATH
        )
        
        # Channel metadata
        self.specs["thomson_scattering.channel.name"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[
                "thomson_scattering._hwmap",
                "thomson_scattering._system_availability"
            ],
            compose=self._compose_channel_name,
            ids_path="thomson_scattering.channel.name",
            docs_file=self.DOCS_PATH
        )
        
        self.specs["thomson_scattering.channel.identifier"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["thomson_scattering._system_availability"],
            compose=self._compose_channel_identifier,
            ids_path="thomson_scattering.channel.identifier",
            docs_file=self.DOCS_PATH
        )
        
        # Position coordinates - each independently resolvable
        self.specs["thomson_scattering.channel.position.r"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["thomson_scattering._position_r", "thomson_scattering._system_availability"],
            compose=self._compose_position_r,
            ids_path="thomson_scattering.channel.position.r",
            docs_file=self.DOCS_PATH
        )

        self.specs["thomson_scattering.channel.position.z"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["thomson_scattering._position_z", "thomson_scattering._system_availability"],
            compose=self._compose_position_z,
            ids_path="thomson_scattering.channel.position.z",
            docs_file=self.DOCS_PATH
        )

        self.specs["thomson_scattering.channel.position.phi"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["thomson_scattering._position_phi", "thomson_scattering._system_availability"],
            compose=self._compose_position_phi,
            ids_path="thomson_scattering.channel.position.phi",
            docs_file=self.DOCS_PATH
        )
        
        # Measurements
        self._add_measurement_specs('n_e', 'DENSITY')
        self._add_measurement_specs('t_e', 'TEMP')
    
    def _add_measurement_specs(self, measurement: str, mds_quantity: str):
        """Add specs for a measurement (time, data, and data_error_upper)"""

        # Split requirements into separate specs to avoid unnecessary bundling
        # Each field should only depend on exactly what it needs

        # Time requirements: only TIME data from each system
        time_reqs = []
        for system in self.SYSTEMS:
            time_reqs.append(
                Requirement(self._get_system_measurement_path(system, 'TIME'), 0, 'ELECTRONS')
            )

        self.specs[f"thomson_scattering._{measurement}_time"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=time_reqs,
            ids_path=f"thomson_scattering._{measurement}_time",
            docs_file=self.DOCS_PATH
        )

        # Data requirements: only measurement data from each system
        data_reqs = []
        for system in self.SYSTEMS:
            data_reqs.append(
                Requirement(self._get_system_measurement_path(system, mds_quantity), 0, 'ELECTRONS')
            )

        self.specs[f"thomson_scattering._{measurement}_data"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=data_reqs,
            ids_path=f"thomson_scattering._{measurement}_data",
            docs_file=self.DOCS_PATH
        )

        # Error requirements: only error data from each system
        error_reqs = []
        for system in self.SYSTEMS:
            error_reqs.append(
                Requirement(self._get_system_measurement_path(system, f'{mds_quantity}_E'), 0, 'ELECTRONS')
            )

        self.specs[f"thomson_scattering._{measurement}_error"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=error_reqs,
            ids_path=f"thomson_scattering._{measurement}_error",
            docs_file=self.DOCS_PATH
        )

        # Time array (shared between data and error)
        # See OMAS d3d.py:72,74 - uses tsdat[f'{system}_TIME'] / 1e3
        self.specs[f"thomson_scattering.channel.{measurement}.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[
                f"thomson_scattering._{measurement}_time",
                "thomson_scattering._system_availability"
            ],
            compose=lambda shot, raw: self._compose_channel_time(shot, raw),
            ids_path=f"thomson_scattering.channel.{measurement}.time",
            docs_file=self.DOCS_PATH
        )

        # Synthesized data
        self.specs[f"thomson_scattering.channel.{measurement}.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[
                f"thomson_scattering._{measurement}_data",
                f"thomson_scattering._{measurement}_time",
                "thomson_scattering._system_availability"
            ],
            compose=lambda shot, raw, m=measurement, q=mds_quantity:
                self._compose_channel_measurement_data(shot, raw, m, q),
            ids_path=f"thomson_scattering.channel.{measurement}.data",
            docs_file=self.DOCS_PATH
        )

        # Synthesized error
        self.specs[f"thomson_scattering.channel.{measurement}.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[
                f"thomson_scattering._{measurement}_error",
                f"thomson_scattering._{measurement}_time",
                "thomson_scattering._system_availability"
            ],
            compose=lambda shot, raw, m=measurement, q=mds_quantity:
                self._compose_channel_measurement_data_error_upper(shot, raw, m, q),
            ids_path=f"thomson_scattering.channel.{measurement}.data_error_upper",
            docs_file=self.DOCS_PATH
        )
    
    # Requirement derivation functions
    
    def _derive_hwmap_requirements(self, shot: int, raw_data: dict) -> List[Requirement]:
        """Determine hardware map requirements using calibration numbers"""
        calib_key = Requirement(self._get_calib_nums_path(), shot, 'ELECTRONS').as_key()
        cal_set = raw_data[calib_key][0]

        return [
            Requirement(self._get_hwmap_path(system), cal_set, 'TSCAL')
            for system in self.SYSTEMS
        ]
    
    def _derive_position_requirements(self, shot: int, raw_data: dict, coordinate: str) -> List[Requirement]:
        """Request position data for a specific coordinate across all systems"""
        requirements = []
        for system in self.SYSTEMS:
            requirements.append(
                Requirement(self._get_system_coordinate_path(system, coordinate), shot, 'ELECTRONS')
            )
        return requirements

    # Synthesis functions
    #
    # Every channel field iterates _get_active_channels and takes channel j of a system from row j
    # of that system's arrays, as OMAS does, so that all fields list the same channels in the same
    # order. A system array whose row count is not the channel count raises instead of shifting the
    # channels after it.

    def _compose_channel_name(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Subsystem of every channel: {system}_r{lens}, with a _wide suffix for
        channels at R > WIDE_LENS_MIN_R. Examples: core_r+0, tangential_r+0_wide.

        This is the DD 3.41 name, which the DD 3 -> 4 conversion moves to
        channel.description. OMAS writes TS_{system}_r{lens}_{channel} here instead.
        """
        names = []
        for system, j in self._get_active_channels(shot, raw_data):
            lenses = self._get_system_lenses(system, shot, raw_data)
            r = self._get_system_coordinate(system, shot, raw_data, 'R')[j]
            suffix = '_wide' if r > self.WIDE_LENS_MIN_R else ''
            # Channels beyond the end of the hardware map reuse its last entry
            names.append(f'{system.lower()}_r{lenses[min(j, len(lenses) - 1)]:+0d}{suffix}')
        return np.array(names)

    def _compose_channel_identifier(self, shot: int, raw_data: dict) -> np.ndarray:
        """Generate short identifiers: {T|D|C}{channel:02d}"""
        return np.array([f'{system[0]}{j:02d}' for system, j in self._get_active_channels(shot, raw_data)])

    def _compose_position_r(self, shot: int, raw_data: dict) -> np.ndarray:
        """R of every channel (m)"""
        return np.array([self._get_system_coordinate(system, shot, raw_data, 'R')[j]
                         for system, j in self._get_active_channels(shot, raw_data)])

    def _compose_position_z(self, shot: int, raw_data: dict) -> np.ndarray:
        """Z of every channel (m)"""
        return np.array([self._get_system_coordinate(system, shot, raw_data, 'Z')[j]
                         for system, j in self._get_active_channels(shot, raw_data)])

    def _compose_position_phi(self, shot: int, raw_data: dict) -> np.ndarray:
        """Phi of every channel, converted to IMAS convention: negative radians"""
        return np.array([-self._get_system_coordinate(system, shot, raw_data, 'PHI')[j] * np.pi / 180.0
                         for system, j in self._get_active_channels(shot, raw_data)])

    def _compose_channel_time(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Time of every channel (s): the TIME of its system, empty where the tree has none.

        Implements thomson_scattering.channel.{n_e|t_e}.time

        See OMAS d3d.py:72,74 - ch['n_e.time'] = tsdat[f'{system}_TIME'] / 1e3
        """
        all_time = []
        for system, _ in self._get_active_channels(shot, raw_data):
            system_time = self._get_system_time(system, shot, raw_data)
            all_time.append(np.array([]) if system_time is None else system_time / 1e3)
        return ak.Array(all_time)

    def _compose_channel_measurement_data(self, shot: int, raw_data: dict,
                                             measurement: str, quantity: str) -> ak.Array:
        """
        Measurement of every channel, empty where the tree has none for its system.

        Implements thomson_scattering.channel.{n_e|t_e}.data
        """
        return ak.Array([[] if rows is None else rows[j]
                         for (system, j), rows in self._iter_channel_rows(shot, raw_data, quantity)])

    def _compose_channel_measurement_data_error_upper(self, shot: int, raw_data: dict,
                                                         measurement: str, quantity: str) -> ak.Array:
        """
        Measurement upper uncertainty of every channel, empty where the tree has none for its system.

        Implements thomson_scattering.channel.{n_e|t_e}.data_error_upper
        A zero uncertainty is replaced by inf, on a copy of the fetched array.
        """
        all_errors = []
        for (system, j), rows in self._iter_channel_rows(shot, raw_data, f'{quantity}_E'):
            if rows is None:
                all_errors.append([])
                continue
            channel_error = rows[j].astype(float)
            channel_error[channel_error == 0] = np.inf
            all_errors.append(channel_error)
        return ak.Array(all_errors)

    # Helper functions

    def _lookup(self, raw_data: dict, shot: int, path: str) -> Optional[np.ndarray]:
        """Value of an ELECTRONS path in raw_data; None if missing or an Exception."""
        value = raw_data.get(Requirement(path, shot, 'ELECTRONS').as_key())
        if value is None or isinstance(value, Exception):
            return None
        return value

    def _is_system_active(self, system: str, shot: int, raw_data: dict) -> bool:
        """A system is active if its R coordinate was fetched and is non-empty."""
        r_data = self._lookup(raw_data, shot, self._get_system_coordinate_path(system, 'R'))
        return r_data is not None and len(r_data) > 0

    def _get_active_channels(self, shot: int, raw_data: dict) -> List[Tuple[str, int]]:
        """(system, channel index within the system) of every channel, in system order."""
        return [(system, j)
                for system in self.SYSTEMS if self._is_system_active(system, shot, raw_data)
                for j in range(self._get_system_channel_count(system, shot, raw_data))]

    def _get_system_coordinate(self, system: str, shot: int, raw_data: dict, coordinate: str) -> np.ndarray:
        """R, Z or PHI of an active system, one value per channel; ValueError if missing or of another length."""
        path = self._get_system_coordinate_path(system, coordinate)
        values = self._lookup(raw_data, shot, path)
        if values is None:
            raise ValueError(f'{path} has no data, but {system} has channels.')
        values = np.atleast_1d(values)
        n_channels = self._get_system_channel_count(system, shot, raw_data)
        if len(values) != n_channels:
            raise ValueError(f'{path} has {len(values)} values for the {n_channels} channels of {system}.')
        return values

    def _get_system_time(self, system: str, shot: int, raw_data: dict) -> Optional[np.ndarray]:
        """TIME of a system as stored (ms), or None where the tree has none."""
        time = self._lookup(raw_data, shot, self._get_system_measurement_path(system, 'TIME'))
        return None if time is None else np.atleast_1d(time)

    def _iter_channel_rows(self, shot: int, raw_data: dict,
                           quantity: str) -> Iterator[Tuple[Tuple[str, int], Optional[np.ndarray]]]:
        """
        ((system, j), rows) for every channel, rows being the system's quantity array with
        shape (n_channels, n_time), or None where the tree has none for the system.

        Raises ValueError if the rows are not one per channel of the system, or not one value
        per TIME sample.
        """
        rows_of = {}
        for system, j in self._get_active_channels(shot, raw_data):
            if system not in rows_of:
                rows_of[system] = self._get_system_rows(system, shot, raw_data, quantity)
            yield (system, j), rows_of[system]

    def _get_system_rows(self, system: str, shot: int, raw_data: dict, quantity: str) -> Optional[np.ndarray]:
        """A system's quantity array as (n_channels, n_time); see _iter_channel_rows."""
        path = self._get_system_measurement_path(system, quantity)
        rows = self._lookup(raw_data, shot, path)
        if rows is None:
            return None
        n_channels = self._get_system_channel_count(system, shot, raw_data)
        rows = np.asarray(rows)
        if rows.ndim == 1 and n_channels == 1:
            rows = rows.reshape(1, -1)
        if rows.ndim != 2 or rows.shape[0] != n_channels:
            raise ValueError(f'{path} has shape {rows.shape} for the {n_channels} channels of {system}.')
        time = self._get_system_time(system, shot, raw_data)
        n_time = 0 if time is None else len(time)
        if rows.shape[1] != n_time:
            raise ValueError(f'{path} has {rows.shape[1]} samples per channel, but TIME of {system} has {n_time}.')
        return rows

    def _get_system_lenses(self, system: str, shot: int, raw_data: dict) -> np.ndarray:
        """Lens of every hardware-map entry of a system, from column 2 of hwmapints."""
        ints = raw_data[self._get_hwmap_key(system, shot, raw_data)]
        if len(np.shape(ints)) < 2:
            # Contingency needed for cases where all view-chords are taken off of divertor laser and reassigned to core
            ints = ints.reshape(1, -1)
        return ints[:, 2]

    def _get_system_channel_count(self, system: str, shot: int, raw_data: dict) -> int:
        """Get number of channels in a system"""
        r_key = Requirement(
            self._get_system_coordinate_path(system, 'R'), shot, 'ELECTRONS'
        ).as_key()
        return len(raw_data[r_key])

    def _get_hwmap_key(self, system: str, shot: int, raw_data: dict) -> Tuple:
        """Get the raw_data key for a system's hardware map"""
        calib_key = Requirement(self._get_calib_nums_path(), shot, 'ELECTRONS').as_key()
        cal_set = raw_data[calib_key][0]
        return Requirement(self._get_hwmap_path(system), cal_set, 'TSCAL').as_key()
    
    def get_specs(self) -> Dict[str, IDSEntrySpec]:
        """Return all IDS entry specifications"""
        return self.specs
