"""
Interferometer IDS Mapping for DIII-D CO2 Interferometer and RIP

See OMAS: omas/machine_mappings/d3d.py::interferometer_polarimeter_hardware
and interferometer_polarimeter_data
"""

import logging
from typing import Dict, List
import numpy as np
from scipy.interpolate import interp1d

from ..core import RequirementStage, Requirement, IDSEntrySpec, NoData
from .base import IDSMapper
from scipy.signal import medfilt
from typing import Tuple
import awkward as ak

logger = logging.getLogger(__name__)


class InterferometerMapper(IDSMapper):
    """
    Maps DIII-D interferometer data to IMAS interferometer IDS.

    Supports two systems:
    - CO2 Interferometer (BCI tree): 4 channels (r0, v1, v2, v3)
    - Radial Interferometer Polarimeter (RPI tree): 3-4 channels (Z, P, N, [T])
      - RIP only available for shots >= 168823
      - T channel only available for shots > 202680
    """

    # Configuration YAML file contains static values and field ledger
    DOCS_PATH = "interferometer.yaml"
    CONFIG_PATH = "interferometer.yaml"

    # MDSplus tree holding the RIP signals
    RIP_TREE = "RPI"

    # The four interferometer measurements a RIP channel is built from, for shots >= 177052.
    RIP_MEASUREMENTS = ('a1', 'a3', 'b1', 'b3')

    # First shot with the four-measurement RIP format; before it a channel is a single node
    # without an error estimate.
    RIP_MULTI_MEASUREMENT_SHOT = 177052

    # Single-pass phase-to-line-integrated-density calibration [m^-2 per degree of phase], and
    # the extra scale of the toroidal channel. Both from ida_lite's D3D/synt_diags/RIP.py.
    RIP_PHASE_TO_DENSITY = 6.71e15
    RIP_T_CHANNEL_SCALE = 1.436

    # A channel needs this many samples before t = 0 for the offset subtraction and the noise
    # estimate to mean anything. ida_lite raises NoDataError below it (seen on #204441).
    RIP_MIN_PRE_SHOT_SAMPLES = 100

    # Block length of the second-difference noise estimate used on the single-node shots, from
    # ida_lite's `n = 20`.
    RIP_NOISE_BLOCK = 20

    # A channel whose shot-averaged line density falls below this is miscalibrated rather than
    # measuring a low density, and is switched off. ida_lite's threshold, seen on #175492.
    RIP_MIN_MEAN_DENSITY = 1e18  # [m^-2]

    def __init__(self, include_rip: bool = False, **kwargs):
        """
        Initialize Interferometer mapper.

        Args:
            include_rip: If True, include RIP channels in addition to CO2 channels
            **kwargs: Additional parameters passed to base class
        """
        self.include_rip = include_rip

        # (shot, dropped channels) already reported by _available_rip_channels, so that the
        # warning appears once instead of once per per-channel field.
        self._warned_unusable_rip = set()

        # Initialize base class (loads config, static_values, supported_fields)
        super().__init__(**kwargs)

        # Load channel configuration from static_values
        self.CO2_CHANNEL_NAMES = self.static_values['co2_channel_names']
        self.N_CO2_CHANNELS = self.static_values['n_co2_channels']
        self.RIP_CHANNEL_NAMES_BASE = self.static_values['rip_channel_names_base']
        self.RIP_CHANNEL_NAME_T = self.static_values['rip_channel_name_t']

        # Build IDS specs
        self._build_specs()

    def _get_bci_tree(self, pulse: int) -> str:
        """Determine BCI tree path based on pulse number."""
        if pulse <= 197528:
            return "BCI::TOP"
        else:
            return "BCI::TOP.MAIN"

    def _get_rip_channel_names(self, pulse: int) -> List[str]:
        """
        Get RIP channel names based on shot number.

        Returns empty list if shot < 168823 (no RIP available).
        """
        if pulse < 168823:
            return []

        channels = self.RIP_CHANNEL_NAMES_BASE.copy()
        if pulse > 202680:
            channels.append(self.RIP_CHANNEL_NAME_T)

        return channels

    def _get_rip_identifier(self, channel: str, pulse: int) -> str:
        """
        Get RIP channel identifier based on shot number.

        Identifier format changes at pulse 177052.
        """
        if pulse < 177052:
            # Old format: RPICH{n}PHI[S]
            idx = self.RIP_CHANNEL_NAMES_BASE.index(channel) if channel in self.RIP_CHANNEL_NAMES_BASE else 3
            identifier = f'RPICH{2*idx+2}PHI'
            if pulse > 169007:
                identifier += 'S'
            return identifier
        else:
            # New format: RIP{channel}
            return f'RIP{channel}'

    def _rip_signal_paths(self, channel: str, pulse: int) -> Tuple[List[str], str]:
        """
        MDSplus paths a single RIP channel is built from.

        Parameters
        ----------
        channel : str
            RIP channel name, one of 'Z', 'P', 'N', 'T'.
        pulse : int
            Shot number; the node layout changed at `RIP_MULTI_MEASUREMENT_SHOT`.

        Returns
        -------
        signal_paths : list of str
            The phase signal nodes, one before `RIP_MULTI_MEASUREMENT_SHOT` and four after.
        time_path : str
            The node whose dimension carries the channel's time base.
        """
        identifier = self._get_rip_identifier(channel, pulse)
        if pulse < self.RIP_MULTI_MEASUREMENT_SHOT:
            return [f"\\{self.RIP_TREE}::{identifier}"], f"\\{self.RIP_TREE}::{identifier}"
        signal_paths = [f"\\{self.RIP_TREE}::{identifier}{m}PHIS" for m in self.RIP_MEASUREMENTS]
        return signal_paths, f"\\{self.RIP_TREE}::{identifier}A1PHIS"

    def _available_rip_channels(self, shot: int, raw_data: dict) -> List[str]:
        """
        The RIP channels of this shot whose MDSplus nodes actually hold data.

        The RPI tree is empty for a large fraction of shots, and a single missing node used to
        propagate as `NoData` for the whole `interferometer.channel.n_e_line`, taking the CO2
        chords with it. Dropping the unusable RIP channels here keeps the CO2 chords, and keeps
        every per-channel field of the IDS the same length, because they all go through this
        method. Composing a channel out of only part of its four measurements is deliberately not
        attempted: the error estimate is their spread, so it would be meaningless.

        Parameters
        ----------
        shot : int
            Shot number.
        raw_data : dict
            Fetched requirements, keyed by `Requirement.as_key()`. Must contain the RIP
            requirements, which every spec reaching this method declares via
            `interferometer._rip_data` and `interferometer._rip_time`.

        Returns
        -------
        list of str
            The usable channel names, in the order of `_get_rip_channel_names`. Empty if the
            shot predates RIP or if no channel holds data.

        Raises
        ------
        KeyError
            If a RIP requirement was never fetched, which means the calling spec is missing
            `interferometer._rip_data` or `interferometer._rip_time` in its `depends_on`.
        """
        channels = self._get_rip_channel_names(shot)
        if not channels:
            return []

        available = []
        unusable = {}
        for channel in channels:
            signal_paths, time_path = self._rip_signal_paths(channel, shot)
            keys = [Requirement(path, shot, self.RIP_TREE).as_key() for path in signal_paths]
            keys.append(Requirement(f"dim_of({time_path})", shot, self.RIP_TREE).as_key())

            reasons = []
            for key in keys:
                if key not in raw_data:
                    raise KeyError(
                        f"RIP requirement {key[0]} of #{shot} was never fetched. The spec that "
                        f"called _available_rip_channels must depend on 'interferometer._rip_data' "
                        f"and 'interferometer._rip_time'."
                    )
                value = raw_data[key]
                if isinstance(value, NoData):
                    reasons.append(f"{key[0]}: {value}")
                elif np.size(value) == 0:
                    reasons.append(f"{key[0]}: node is empty")

            if not reasons:
                # The offset subtraction and the noise estimate are both built on the samples
                # before t = 0, so a channel that starts too late carries no usable zero point.
                time_key = Requirement(f"dim_of({time_path})", shot, self.RIP_TREE).as_key()
                n_pre_shot = int(np.searchsorted(raw_data[time_key] / 1e3, 0.0))
                if n_pre_shot < self.RIP_MIN_PRE_SHOT_SAMPLES:
                    reasons.append(
                        f"only {n_pre_shot} samples before t = 0, "
                        f"fewer than the {self.RIP_MIN_PRE_SHOT_SAMPLES} the offset subtraction needs"
                    )

            if reasons:
                unusable[channel] = reasons
            else:
                available.append(channel)

        # Every per-channel field asks the same question, so warn once per shot and outcome.
        if unusable and (shot, tuple(unusable)) not in self._warned_unusable_rip:
            self._warned_unusable_rip.add((shot, tuple(unusable)))
            logger.warning(
                "#%d: dropping RIP channel(s) %s; the CO2 chords are kept. %s",
                shot,
                ", ".join(unusable),
                "; ".join(f"{ch} -> {r[0]}" for ch, r in unusable.items()),
            )
        return available

    def _build_specs(self):
        """Build all IDS entry specifications"""

        # Which channels the IDS has is only known once the RIP nodes have been fetched, because a
        # channel whose nodes are empty is dropped (see _available_rip_channels). Every field that
        # is one value per channel therefore depends on the RIP data, not only the measurements.
        channel_set_deps = (
            ["interferometer._rip_data", "interferometer._rip_time"] if self.include_rip else []
        )

        # CO2 measurement data requirements
        for i, name in enumerate(self.CO2_CHANNEL_NAMES):
            identifier = name.upper()
            self.specs[f"interferometer._co2_channel_{i}_density"] = IDSEntrySpec(
                stage=RequirementStage.DERIVED,
                depends_on=[],
                derive_requirements=lambda shot, raw, ident=identifier:
                    [Requirement(f"\\{self._get_bci_tree(shot)}.DEN{ident}", shot, 'BCI')],
                ids_path=f"interferometer._co2_channel_{i}_density",
                docs_file=self.DOCS_PATH
            )

            self.specs[f"interferometer._co2_channel_{i}_validity"] = IDSEntrySpec(
                stage=RequirementStage.DERIVED,
                depends_on=[],
                derive_requirements=lambda shot, raw, ident=identifier:
                    [Requirement(f"\\{self._get_bci_tree(shot)}.STAT{ident}", shot, 'BCI')],
                ids_path=f"interferometer._co2_channel_{i}_validity",
                docs_file=self.DOCS_PATH
            )

        # CO2 time bases
        self.specs["interferometer._co2_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=lambda shot, raw:
                [Requirement(f"dim_of(\\{self._get_bci_tree(shot)}.DENR0)", shot, 'BCI')],
            ids_path="interferometer._co2_time",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer._co2_time_valid"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=lambda shot, raw:
                [Requirement(f"dim_of(\\{self._get_bci_tree(shot)}.STATR0)", shot, 'BCI')],
            ids_path="interferometer._co2_time_valid",
            docs_file=self.DOCS_PATH
        )

        # RIP measurement data requirements (if enabled)
        if self.include_rip:
            # RIP requirements are DERIVED based on shot number
            self.specs["interferometer._rip_data"] = IDSEntrySpec(
                stage=RequirementStage.DERIVED,
                depends_on=[],
                derive_requirements=self._derive_rip_requirements,
                ids_path="interferometer._rip_data",
                docs_file=self.DOCS_PATH
            )

            self.specs["interferometer._rip_time"] = IDSEntrySpec(
                stage=RequirementStage.DERIVED,
                depends_on=[],
                derive_requirements=self._derive_rip_time_requirement,
                ids_path="interferometer._rip_time",
                docs_file=self.DOCS_PATH
            )

        # Channel metadata (arrays across all channels)
        self.specs["interferometer.channel.identifier"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=channel_set_deps,
            compose=self._compose_channel_identifier,
            ids_path="interferometer.channel.identifier",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer.channel.name"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=channel_set_deps,
            compose=self._compose_channel_name,
            ids_path="interferometer.channel.name",
            docs_file=self.DOCS_PATH
        )

        # Line of sight geometry (arrays across all channels)
        self.specs["interferometer.channel.line_of_sight.first_point.r"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=channel_set_deps,
            compose=self._compose_first_point_r,
            ids_path="interferometer.channel.line_of_sight.first_point.r",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer.channel.line_of_sight.first_point.z"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=channel_set_deps,
            compose=self._compose_first_point_z,
            ids_path="interferometer.channel.line_of_sight.first_point.z",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer.channel.line_of_sight.first_point.phi"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=channel_set_deps,
            compose=self._compose_first_point_phi,
            ids_path="interferometer.channel.line_of_sight.first_point.phi",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer.channel.line_of_sight.second_point.r"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=channel_set_deps,
            compose=self._compose_second_point_r,
            ids_path="interferometer.channel.line_of_sight.second_point.r",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer.channel.line_of_sight.second_point.z"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=channel_set_deps,
            compose=self._compose_second_point_z,
            ids_path="interferometer.channel.line_of_sight.second_point.z",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer.channel.line_of_sight.second_point.phi"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=channel_set_deps,
            compose=self._compose_second_point_phi,
            ids_path="interferometer.channel.line_of_sight.second_point.phi",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer.channel.line_of_sight.third_point.r"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=channel_set_deps,
            compose=self._compose_third_point_r,
            ids_path="interferometer.channel.line_of_sight.third_point.r",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer.channel.line_of_sight.third_point.z"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=channel_set_deps,
            compose=self._compose_third_point_z,
            ids_path="interferometer.channel.line_of_sight.third_point.z",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer.channel.line_of_sight.third_point.phi"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=channel_set_deps,
            compose=self._compose_third_point_phi,
            ids_path="interferometer.channel.line_of_sight.third_point.phi",
            docs_file=self.DOCS_PATH
        )

        # Wavelength (array across all channels)
        self.specs["interferometer.channel.wavelength.value"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=channel_set_deps,
            compose=self._compose_wavelength,
            ids_path="interferometer.channel.wavelength.value",
            docs_file=self.DOCS_PATH
        )

        # Measurement data (arrays across all channels)
        self.specs["interferometer.channel.n_e_line.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["interferometer._co2_time"] + channel_set_deps,
            compose=self._compose_n_e_line_time,
            ids_path="interferometer.channel.n_e_line.time",
            docs_file=self.DOCS_PATH
        )

        # Density data depends on all channel density requirements
        density_deps = [
            f"interferometer._co2_channel_{i}_density" for i in range(self.N_CO2_CHANNELS)
        ] + channel_set_deps

        self.specs["interferometer.channel.n_e_line.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=density_deps,
            compose=self._compose_n_e_line_data,
            ids_path="interferometer.channel.n_e_line.data",
            docs_file=self.DOCS_PATH
        )

        # Error estimate depends on density, validity, and time data
        error_deps = density_deps.copy()
        error_deps.extend([f"interferometer._co2_channel_{i}_validity" for i in range(self.N_CO2_CHANNELS)])
        error_deps.extend(["interferometer._co2_time", "interferometer._co2_time_valid"])

        self.specs["interferometer.channel.n_e_line.error"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=error_deps,
            compose=self._compose_n_e_line_error,
            ids_path="interferometer.channel.n_e_line.error",
            docs_file=self.DOCS_PATH
        )

        # Interlock signal from the ECSDENSF ptdata pointname
        self.specs["interferometer._interlock_signal_data"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=lambda shot, raw:
                [Requirement("ECSDENSF", shot, "__ptdata__")],
            ids_path="interferometer._interlock_signal_data",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer._interlock_signal_time"] = IDSEntrySpec(
            stage=RequirementStage.DERIVED,
            depends_on=[],
            derive_requirements=lambda shot, raw:
                [Requirement("ECSDENSF", shot, "__ptdata__")],
            ids_path="interferometer._interlock_signal_time",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer.interlock_signal.name"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=[],
            compose=self._compose_interlock_signal_name,
            ids_path="interferometer.interlock_signal.name",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer.interlock_signal.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["interferometer._interlock_signal_time"],
            compose=self._compose_interlock_signal_time,
            ids_path="interferometer.interlock_signal.time",
            docs_file=self.DOCS_PATH
        )

        self.specs["interferometer.interlock_signal.data"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["interferometer._interlock_signal_data"],
            compose=self._compose_interlock_signal_data,
            ids_path="interferometer.interlock_signal.data",
            docs_file=self.DOCS_PATH
        )

        # data_error_upper is sum of error components across axis=1
        self.specs["interferometer.channel.n_e_line.data_error_upper"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["interferometer.channel.n_e_line.error"],
            compose=self._compose_n_e_line_data_error_upper,
            ids_path="interferometer.channel.n_e_line.data_error_upper",
            docs_file=self.DOCS_PATH
        )

        # Validity depends on all channel validity requirements plus time bases
        validity_deps = [f"interferometer._co2_channel_{i}_validity" for i in range(self.N_CO2_CHANNELS)]
        validity_deps.extend(["interferometer._co2_time", "interferometer._co2_time_valid"])
        if self.include_rip:
            validity_deps.extend(["interferometer._rip_data", "interferometer._rip_time"])

        self.specs["interferometer.channel.n_e_line.validity_timed"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=validity_deps,
            compose=self._compose_n_e_line_validity_timed,
            ids_path="interferometer.channel.n_e_line.validity_timed",
            docs_file=self.DOCS_PATH
        )

    # RIP requirement derivation functions
    def _derive_rip_requirements(self, shot: int, raw_data: dict) -> List[Requirement]:
        """
        Derive RIP data requirements based on shot number.

        Returns empty list if shot < 168823 (no RIP available).
        """
        requirements = []
        for ch in self._get_rip_channel_names(shot):
            signal_paths, _ = self._rip_signal_paths(ch, shot)
            requirements.extend(Requirement(path, shot, self.RIP_TREE) for path in signal_paths)

        return requirements

    def _derive_rip_time_requirement(self, shot: int, raw_data: dict) -> List[Requirement]:
        """Derive RIP time requirements for all channels."""
        requirements = []
        for ch in self._get_rip_channel_names(shot):
            _, time_path = self._rip_signal_paths(ch, shot)
            requirements.append(Requirement(f"dim_of({time_path})", shot, self.RIP_TREE))

        return requirements

    def _phase_noise(self, phase: np.ndarray) -> np.ndarray:
        """
        Random-noise level of a phase trace, from its second difference block by block.

        Ported from ida_lite's D3D/synt_diags/RIP.py, which estimates the noise of the
        single-node RIP channels as

            np.diff(phase.reshape(-1, nt // n, n), 2, axis=2).std(2)

        with `n = 20`, then tiles the per-block value back over the block. The second difference
        suppresses the plasma signal, which is smooth on 20 samples, and leaves the noise; it is
        not normalised, so the estimate is larger than the sample standard deviation by about
        sqrt(6). That conservative scaling is kept, because it is what the production fits used.

        Parameters
        ----------
        phase : np.ndarray
            Phase trace [deg], one channel.

        Returns
        -------
        np.ndarray
            Noise level per sample [deg], the same length as `phase`.

        Raises
        ------
        ValueError
            If the trace is shorter than one block, which no real RIP channel is.
        """
        n_samples = len(phase)
        block = self.RIP_NOISE_BLOCK
        n_blocks = n_samples // block
        if n_blocks < 1:
            raise ValueError(
                f"A RIP phase trace of {n_samples} samples is shorter than the "
                f"{block}-sample block the noise estimate needs."
            )

        blocks = phase[: n_blocks * block].reshape(n_blocks, block)
        noise = np.diff(blocks, n=2, axis=1).std(axis=1)

        # Back to one value per sample. ida_lite truncates the trace to whole blocks instead; the
        # tail is carried over here so that the error keeps the length of the data.
        per_sample = np.repeat(noise, block)
        return np.concatenate([per_sample, np.full(n_samples - len(per_sample), noise[-1])])

    def _process_rip_phase_data(self, shot: int, raw_data: dict, channel: str):
        """
        Process RIP phase data for a single channel, applying all corrections.

        Returns:
            tuple: (time_s, phase, phase_error), all the same length
        """
        signal_paths, time_path = self._rip_signal_paths(channel, shot)

        # Get time and ioff
        time_key = Requirement(f"dim_of({time_path})", shot, self.RIP_TREE).as_key()
        time_ms = raw_data[time_key]
        time_s = time_ms / 1e3
        ioff = np.searchsorted(time_s, 0)

        if shot < self.RIP_MULTI_MEASUREMENT_SHOT:
            # Old format - a single node, so there is no spread across measurements to take.
            rip_key = Requirement(signal_paths[0], shot, self.RIP_TREE).as_key()
            phase_data = raw_data[rip_key].copy()

            # Standard deviation of the pre-shot samples, i.e. of the offset itself. Taken before
            # the subtraction, as in ida_lite; subtracting a constant does not change it.
            offset_error = phase_data[1:ioff].std()

            # Offset correction: subtract mean before t=0
            if ioff > 1:
                offset = phase_data[1:ioff].mean()
                phase_data -= offset

            # Sign correction: ensure positivity
            phase = phase_data * np.sign(phase_data.mean())
            phase_error = self._phase_noise(phase) + offset_error
        else:
            # New format - process 4 measurements with unwrapping and fringe corrections
            phases = np.zeros([len(signal_paths), len(time_s)])

            for i, path in enumerate(signal_paths):
                rip_key = Requirement(path, shot, self.RIP_TREE).as_key()
                phase_data = raw_data[rip_key].copy()

                # Offset correction: subtract mean before t=0
                if ioff > 1:
                    offset = phase_data[1:ioff].mean()
                    phase_data -= offset

                # Sign correction: ensure positivity
                phases[i] = phase_data * np.sign(phase_data.mean())

            # Phase unwrapping (default axis=-1 = time axis)
            phases = np.rad2deg(np.unwrap(np.deg2rad(phases)))

            # Fringe jump corrections
            # Subtract time-median from each measurement, then unwrap the result
            jumps = phases - np.median(phases, axis=1, keepdims=True)
            jumps = jumps - np.rad2deg(np.unwrap(np.deg2rad(jumps)))
            phases -= jumps

            # Use median across measurements (axis 0) for each time point
            phase = np.median(phases, axis=0)

            # Calculate phase error (std across measurements + mean std before t=0)
            phase_error = phases.std(axis=0) + phases[:, 1:ioff].std(axis=1).mean()

        return time_s, phase, phase_error

    # Helper methods for geometry
    def _get_co2_geometry(self, channel_idx: int) -> dict:
        """
        Get hardcoded CO2 geometry for a channel.

        As of 2018 June 07, DIII-D has four CO2 interferometers:
        - r0: Radial chord at midplane
        - v1, v2, v3: Vertical chords at different radii

        Endpoints are approximative from OMFITprofiles.
        """
        if channel_idx == 0:  # r0 - radial chord
            return {
                'first_point': {'r': 2.36, 'z': 0.0, 'phi': 225 * (-np.pi / 180.0)},
                'second_point': {'r': 1.01, 'z': 0.0, 'phi': 225 * (-np.pi / 180.0)}
            }
        else:  # v1, v2, v3 - vertical chords
            r_values = [1.48, 1.94, 2.10]
            r = r_values[channel_idx - 1]
            Z_top = 1.24
            Z_bottom = -1.375
            return {
                'first_point': {'r': r, 'z': Z_top, 'phi': 240 * (-np.pi / 180.0)},
                'second_point': {'r': r, 'z': Z_bottom, 'phi': 240 * (-np.pi / 180.0)}
            }

    def _get_rip_geometry(self, channel: str, shot: int) -> dict:
        """
        Get hardcoded RIP geometry for a channel.

        From IDA-lite:
        https://github.com/GA-IDA/ida_lite/blob/c1398c826b7a327d6629b5518c3219b8870436ce/D3D/synt_diags/RIP.py#L47
        """
        Rin = 1.017
        Rout = 2.36
        z_positions = {'Z': 0.0, 'P': 0.135, 'N': -0.135, 'T': 0.0}
        z = z_positions[channel]

        # T channel has different phi angle
        if channel == 'T':
            phi = 283 * (-np.pi / 180.0)
        else:
            phi = 286.6 * (-np.pi / 180.0)

        return {
            'first_point': {'r': Rout, 'z': z, 'phi': phi},
            'second_point': {'r': Rin, 'z': z, 'phi': phi}
        }

    def _get_rip_conversion_factor(self, channel: str) -> float:
        """
        RIP phase-to-density conversion factor [m^-2/deg], single pass times two.

        From ida_lite D3D/synt_diags/RIP.py::load_data:

            ne_integ = ne_phase * 6.71e15
            if 'T' in channels:
                ne_integ[3] *= 1.436

        so the toroidal channel's factor is the common one *scaled* by 1.436, not 1.436 on its
        own. Dropping the 6.71e15 put the T channel at ~1e4 m^-2 instead of ~1e20, where the
        signal-threshold filter silently discarded it.

        The factor 2 turns the single-pass calibration above into the double-pass value, which is
        what the line of sight of this IDS describes: first_point -> second_point -> third_point
        runs from Rout to Rin and back.
        """
        single_pass = self.RIP_PHASE_TO_DENSITY
        if channel == 'T':
            single_pass *= self.RIP_T_CHANNEL_SCALE
        return single_pass * 2.0

    # Compose functions - Channel metadata
    def _compose_channel_identifier(self, shot: int, raw_data: dict) -> np.ndarray:
        """Return array of channel identifiers for all systems."""
        identifiers = self.CO2_CHANNEL_NAMES.copy()

        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            for ch in rip_channels:
                identifiers.append(self._get_rip_identifier(ch, shot))

        return np.array(identifiers)

    def _compose_channel_name(self, shot: int, raw_data: dict) -> np.ndarray:
        """Return array of channel names for all systems."""
        names = self.CO2_CHANNEL_NAMES.copy()

        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            for ch in rip_channels:
                names.append(self._get_rip_identifier(ch, shot))

        return np.array(names)

    # Compose functions - Line of sight geometry
    def _compose_first_point_r(self, shot: int, raw_data: dict) -> np.ndarray:
        """Return array of first point R coordinates for all channels."""
        r_values = [self._get_co2_geometry(i)['first_point']['r'] for i in range(self.N_CO2_CHANNELS)]

        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            for ch in rip_channels:
                r_values.append(self._get_rip_geometry(ch, shot)['first_point']['r'])

        return np.array(r_values)

    def _compose_first_point_z(self, shot: int, raw_data: dict) -> np.ndarray:
        """Return array of first point Z coordinates for all channels."""
        z_values = [self._get_co2_geometry(i)['first_point']['z'] for i in range(self.N_CO2_CHANNELS)]

        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            for ch in rip_channels:
                z_values.append(self._get_rip_geometry(ch, shot)['first_point']['z'])

        return np.array(z_values)

    def _compose_first_point_phi(self, shot: int, raw_data: dict) -> np.ndarray:
        """Return array of first point phi coordinates for all channels."""
        phi_values = [self._get_co2_geometry(i)['first_point']['phi'] for i in range(self.N_CO2_CHANNELS)]

        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            for ch in rip_channels:
                phi_values.append(self._get_rip_geometry(ch, shot)['first_point']['phi'])

        return np.array(phi_values)

    def _compose_second_point_r(self, shot: int, raw_data: dict) -> np.ndarray:
        """Return array of second point R coordinates for all channels."""
        r_values = [self._get_co2_geometry(i)['second_point']['r'] for i in range(self.N_CO2_CHANNELS)]

        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            for ch in rip_channels:
                r_values.append(self._get_rip_geometry(ch, shot)['second_point']['r'])

        return np.array(r_values)

    def _compose_second_point_z(self, shot: int, raw_data: dict) -> np.ndarray:
        """Return array of second point Z coordinates for all channels."""
        z_values = [self._get_co2_geometry(i)['second_point']['z'] for i in range(self.N_CO2_CHANNELS)]

        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            for ch in rip_channels:
                z_values.append(self._get_rip_geometry(ch, shot)['second_point']['z'])

        return np.array(z_values)

    def _compose_second_point_phi(self, shot: int, raw_data: dict) -> np.ndarray:
        """Return array of second point phi coordinates for all channels."""
        phi_values = [self._get_co2_geometry(i)['second_point']['phi'] for i in range(self.N_CO2_CHANNELS)]

        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            for ch in rip_channels:
                phi_values.append(self._get_rip_geometry(ch, shot)['second_point']['phi'])

        return np.array(phi_values)

    def _compose_third_point_r(self, shot: int, raw_data: dict):
        """
        Return array of third point R coordinates.

        CO2: Same as first point (closed line of sight) - 4 values
        RIP: Same as first point (closed line of sight) - returns to Rout

        Returns awkward array with variable length per channel.
        """
        # CO2 channels: third_point exists (same as first_point)
        r_values = [self._get_co2_geometry(i)['first_point']['r'] for i in range(self.N_CO2_CHANNELS)]

        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            # RIP channels: third_point exists (same as first_point)
            for ch in rip_channels:
                r_values.append(self._get_rip_geometry(ch, shot)['first_point']['r'])

        return ak.Array(r_values)

    def _compose_third_point_z(self, shot: int, raw_data: dict):
        """
        Return array of third point Z coordinates.

        CO2: Same as first point (closed line of sight) - 4 values
        RIP: Same as first point (closed line of sight) - same z coordinate

        Returns awkward array with variable length per channel.
        """
        # CO2 channels: third_point exists (same as first_point)
        z_values = [self._get_co2_geometry(i)['first_point']['z'] for i in range(self.N_CO2_CHANNELS)]

        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            # RIP channels: third_point exists (same as first_point)
            for ch in rip_channels:
                z_values.append(self._get_rip_geometry(ch, shot)['first_point']['z'])

        return ak.Array(z_values)

    def _compose_third_point_phi(self, shot: int, raw_data: dict):
        """
        Return array of third point phi coordinates.

        CO2: Same as first point (closed line of sight) - 4 values
        RIP: Same as first point (closed line of sight) - same phi angle

        Returns awkward array with variable length per channel.
        """
        # CO2 channels: third_point exists (same as first_point)
        phi_values = [self._get_co2_geometry(i)['first_point']['phi'] for i in range(self.N_CO2_CHANNELS)]

        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            # RIP channels: third_point exists (same as first_point)
            for ch in rip_channels:
                phi_values.append(self._get_rip_geometry(ch, shot)['first_point']['phi'])

        return ak.Array(phi_values)

    def _compose_wavelength(self, shot: int, raw_data: dict):
        """
        Return array of wavelengths: CO2 = 10.6 μm, RIP = 461.5 μm.

        Since wavelength is an AOS (Array of Structures), we need to return
        an array per channel. Each channel has one wavelength measurement,
        so we return shape (n_channels, 1).

        Returns awkward array with shape (n_channels, 1).
        """
        # Each channel has one wavelength, but wavelength is an AOS
        # So we wrap each value in a list
        wavelengths = [[10.6e-6]] * self.N_CO2_CHANNELS  # CO2 laser

        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            wavelengths.extend([[461.5e-6]] * len(rip_channels))  # RIP laser

        return ak.Array(wavelengths)

    # Compose functions - Measurement data
    def _compose_n_e_line_time(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Return time array for all channels.

        CO2 channels share same time base. RIP channels share their own time base.

        Returns:
            Array of shape (n_channels, n_time) - note that time arrays may be ragged
        """
        bci_tree = self._get_bci_tree(shot)
        time_key = Requirement(f"dim_of(\\{bci_tree}.DENR0)", shot, 'BCI').as_key()
        co2_time_ms = raw_data[time_key]
        co2_time_s = co2_time_ms / 1.0e3  # Convert ms to seconds

        # All CO2 channels share the same time
        all_times = [co2_time_s] * self.N_CO2_CHANNELS

        if self.include_rip:
            # Each RIP channel brings its own time base. They agree in practice, but reading each
            # channel's own node keeps this correct when a channel is dropped as unusable.
            for ch in self._available_rip_channels(shot, raw_data):
                _, time_path = self._rip_signal_paths(ch, shot)
                rip_time_key = Requirement(f"dim_of({time_path})", shot, self.RIP_TREE).as_key()
                all_times.append(raw_data[rip_time_key] / 1.0e3)

        # Return as awkward array since time bases may differ
        return ak.Array(all_times)

    def _compose_n_e_line_data(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Return line-integrated density data for all channels.

        Returns:
            Array of shape (n_channels, n_time) or awkward array if time bases differ
        """
        bci_tree = self._get_bci_tree(shot)
        all_data = []

        # CO2 data
        for name in self.CO2_CHANNEL_NAMES:
            identifier = name.upper()
            density_key = Requirement(f"\\{bci_tree}.DEN{identifier}", shot, 'BCI').as_key()
            density = raw_data[density_key]
            all_data.append(density * 1e6)

        # RIP data (if enabled and available)
        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            if rip_channels:
                for ch in rip_channels:
                    # Process phase data using helper method
                    time_s, phase, phase_error = self._process_rip_phase_data(shot, raw_data, ch)

                    # Apply conversion factor (phase to density)
                    conv = self._get_rip_conversion_factor(ch)
                    all_data.append(phase * conv)

        # Return as awkward array if time bases differ
        
        return ak.Array(all_data)

    def _compose_n_e_line_error(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Return upper error estimate for line-integrated density data.

        For CO2 channels: Error = median of absolute values before t=0 (pre-shot noise)
        For RIP channels with shot >= 177052: Error from std of 4 measurements
        For RIP channels with shot < 177052: second-difference noise of the single node

        Returns:
            Awkward array with shape matching n_e_line.data
        """
        errors = []

        # CO2 channels: Error based on pre-shot noise level
        bci_tree = self._get_bci_tree(shot)

        # Get time array to find pre-shot region
        time_key = Requirement(f"dim_of(\\{bci_tree}.DENR0)", shot, 'BCI').as_key()
        time_ms = raw_data[time_key]
        time_s = time_ms / 1e3

        # Get validity for each CO2 channel
        time_valid_key = Requirement(f"dim_of(\\{bci_tree}.STATR0)", shot, 'BCI').as_key()
        time_valid_ms = raw_data[time_valid_key]
        for name in self.CO2_CHANNEL_NAMES:
            identifier = name.upper()
            density_key = Requirement(f"\\{bci_tree}.DEN{identifier}", shot, 'BCI').as_key()
            density = raw_data[density_key]

            # Get validity for this channel
            validity_key = Requirement(f"\\{bci_tree}.STAT{identifier}", shot, 'BCI').as_key()
            validity = raw_data[validity_key]

            # Interpolate validity to match data time base
            from scipy.interpolate import interp1d
            validity_interp = interp1d(
                time_valid_ms / 1.0e3,
                -validity,
                kind='nearest',
                bounds_error=False,
                fill_value='extrapolate',
                assume_sorted=True,
            )(time_s)

            # Calculate error as median of absolute values before t=0
            ne_stat_err = np.zeros(density.shape)
            ne_stat_err[:] = np.std(density[time_s < 0]) * 1e6

            # Set error to inf where validity is negative (invalid)
            ne_stat_err[validity_interp < 0] = np.inf
            ne_stat_err[density < 0] = np.inf
            ne_sys_err = np.zeros_like(density)
            ne_sys_err[:] = np.max(medfilt(np.abs(density[time_s < 0]), 5))* 1e6

            errors.append([ne_stat_err, ne_sys_err])

        # RIP data (if enabled and available)
        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            if rip_channels:
                for ch in rip_channels:
                    # Process phase data using helper method
                    time_s, phase, phase_error = self._process_rip_phase_data(shot, raw_data, ch)

                    conv = self._get_rip_conversion_factor(ch)
                    ne_line = phase * conv
                    pre_shot = ne_line[time_s < 0]

                    # Spread of the four measurements, or the second-difference noise of the
                    # single node, in both cases plus the uncertainty of the subtracted offset.
                    ne_stat_err = phase_error * conv

                    # Set error to inf where data is negative (invalid)
                    ne_stat_err[ne_line < 0] = np.inf

                    # ida_lite: "issue with old discharges (175492), wrong calibration of the edge
                    # channels??". A channel averaging below 1e18 m^-2 is not measuring this
                    # plasma, so it must not constrain the fit at any time.
                    if ne_line.mean() < self.RIP_MIN_MEAN_DENSITY:
                        ne_stat_err[:] = np.inf

                    sys_level = np.max(medfilt(np.abs(pre_shot), 5)) if pre_shot.size else 0.0
                    ne_sys_err = np.full_like(ne_line, sys_level)
                    errors.append([ne_stat_err, ne_sys_err])

        return ak.Array(errors)

    def _compose_n_e_line_data_error_upper(self, shot: int, raw_data: dict) -> ak.Array:
        """
        Return upper error estimate for line-integrated density data.

        This is the sum of statistical and systematic errors (axis=1) from n_e_line.error.

        Returns:
            Awkward array with shape matching n_e_line.data (one error value per time point per channel)
        """
        # Get the error array from the already-composed error field
        error_array = self._compose_n_e_line_error(shot, raw_data)

        # Sum across axis=1 (error components: statistical + systematic)
        return ak.sum(error_array, axis=1)

    def _compose_n_e_line_validity_timed(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Return interpolated validity data for all channels.

        Returns:
            Array of shape (n_channels, n_time) or awkward array if time bases differ
        """
        bci_tree = self._get_bci_tree(shot)

        # Get CO2 time bases
        time_key = Requirement(f"dim_of(\\{bci_tree}.DENR0)", shot, 'BCI').as_key()
        time_valid_key = Requirement(f"dim_of(\\{bci_tree}.STATR0)", shot, 'BCI').as_key()
        time_ms = raw_data[time_key]
        time_valid_ms = raw_data[time_valid_key]

        all_validity = []
        # CO2 validity
        for name in self.CO2_CHANNEL_NAMES:
            identifier = name.upper()
            validity_key = Requirement(f"\\{bci_tree}.STAT{identifier}", shot, 'BCI').as_key()
            validity = raw_data[validity_key]

            # Interpolate validity to match measurement time base
            # Note: OMAS uses negative validity
            validity_interp = interp1d(
                time_valid_ms / 1.0e3,
                -validity,
                kind='nearest',
                bounds_error=False,
                fill_value='extrapolate',
                assume_sorted=True,
            )(time_ms / 1.0e3)

            all_validity.append(validity_interp)

        # RIP validity (if enabled and available)
        if self.include_rip:
            rip_channels = self._available_rip_channels(shot, raw_data)
            if rip_channels:
                for ch in rip_channels:
                    # Process phase data using helper method
                    time_s, phase, phase_error = self._process_rip_phase_data(shot, raw_data, ch)

                    # Convert to density
                    conv = self._get_rip_conversion_factor(ch)
                    ne_line = phase * conv

                    # Compute validity based on ne_line values (matching OMAS logic)
                    n_time = len(ne_line)
                    valid = np.zeros(n_time, dtype=int)
                    if ne_line.mean() < self.RIP_MIN_MEAN_DENSITY:
                        # Issue with old discharges - wrong calibration
                        valid[:] = -1
                    else:
                        # Enforce positivity: mark negative values as invalid
                        valid[ne_line < 0] = -1

                    all_validity.append(valid)

        # Return as awkward array if time bases differ
        return ak.Array(all_validity)

    def _compose_interlock_signal_name(self, shot: int, raw_data: dict) -> np.ndarray:
        """Return 1D array of interlock signal names."""
        return np.array(["ECSDENSF"])

    def _compose_interlock_signal_time(self, shot: int, raw_data: dict) -> ak.Array:
        """Return 2D awkward array of interlock signal times, shape (1, n_time). Time in seconds."""
        key = Requirement("ECSDENSF", shot, "__ptdata__").as_key()
        time_ms = raw_data[key]['times']
        return ak.Array([time_ms / 1.0e3])

    def _compose_interlock_signal_data(self, shot: int, raw_data: dict) -> ak.Array:
        """Return 2D awkward array of interlock signal data, shape (1, n_time)."""
        key = Requirement("ECSDENSF", shot, "__ptdata__").as_key()
        return ak.Array([raw_data[key]['data']])

    def get_specs(self) -> Dict[str, IDSEntrySpec]:
        """Return all IDS entry specifications"""
        return self.specs
