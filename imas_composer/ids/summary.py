"""
Summary IDS Mapping for DIII-D


Maps the DIII-D one-line shot comment (\\D3D::TOP.COMMENTS:BRIEF) to the IMAS and
global scalar quantities from the DIII-D TRANSPORT MDSplus tree
to the IMAS summary IDS.

The TRANSPORT tree stores time-traced global quantities computed by
transport analysis codes (e.g. TRANSP, ONETWO).  The GLOBAL subtree
contains quantities derived from the full shot analysis, including
confinement times, stored energies, and power balance terms.

Currently implemented:
  - summary.global_quantities.tau_energy.value  ← TRANSPORT.GLOBAL.TIMES.TAUE
  - summary.global_quantities.tau_energy.time   ← dim_of(TRANSPORT.GLOBAL.TIMES.TAUE)

Power balance (see POWER_SIGNALS below for the nodes and the units they are
stored in).  Each term keeps its own time base, because the four signals come
from four trees digitised independently of each other; the DD's single
``summary.time`` would force a resampling choice onto every consumer, so the
per-quantity ``.time`` convention established by ``tau_energy`` is used instead:
  - summary.heating_current_drive.power_launched_nbi   ← NB PINJ
  - summary.heating_current_drive.power_launched_ec    ← RF ECH.TOTAL.ECHPWRC
  - summary.global_quantities.power_ohm                ← EFIT RESULTS.CONFINEMENT.POWER:POH
  - summary.global_quantities.power_radiated_inside_lcfs
                                                       ← SPECTROSCOPY bolometer BOLFIT01

Internal inductance and surface loop voltage, from the real-time EFIT (see
REALTIME_EFIT_TREE), each on its own ``.time`` like the power terms:
  - summary.global_quantities.li       ← EFITRT1 RESULTS.AEQDSK.LI3
  - summary.global_quantities.v_loop   ← d/dt of EFITRT1 RESULTS.GEQDSK.SSIBRY in COCOS 11
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from ..cocos import apply_cocos_transform
from ..core import IDSEntrySpec, Requirement, RequirementStage

from .base import IDSMapper


@dataclass(frozen=True)
class _PowerSignal:
    """One DIII-D power trace and what it takes to turn it into IMAS watts.

    Attributes:
        mds_path: MDSplus node, or the format string ``'\\{efit_tree}::...'`` when
            from_efit is True (the tree is only known at mapper construction).
        treename: MDSplus tree, or None for the configured EFIT tree.
        to_watts: Factor from the stored unit to W.  Only PINJ is not already in W.
        from_efit: Whether the node lives in the configured EFIT tree, which also
            means the requirement has to carry the EFIT run id in its shot number.
    """

    mds_path: str
    treename: str = None
    to_watts: float = 1.0
    from_efit: bool = False


# The real-time EFIT run of every shot. li_3 is taken from it rather than from the
# configured EFIT tree, so that a consumer can get the magnetic energy of the plasma
# current without depending on an offline reconstruction. It is keyed by the plain
# shot number, whatever EFIT run id is configured.
REALTIME_EFIT_TREE = "EFITRT1"
LI3_NODE = rf"\{REALTIME_EFIT_TREE}::TOP.RESULTS.AEQDSK.LI3"
LI3_TIME_NODE = rf"\{REALTIME_EFIT_TREE}::TOP.RESULTS.AEQDSK.ATIME"
# Boundary flux of the same reconstruction, its time base (ms) and the Bt and Ip that
# identify the COCOS it is stored in. EFITRT1 leaves its own AEQDSK.VSURF at zero, so
# the loop voltage is taken from the boundary flux.
BOUNDARY_FLUX_NODES = {
    name: rf"\{REALTIME_EFIT_TREE}::TOP.RESULTS.GEQDSK.{name}" for name in ("SSIBRY", "GTIME", "BCENTR", "CPASMA")
}
# The IDS path whose COCOS transform the boundary flux takes (PSI in cocos.yaml).
BOUNDARY_FLUX_COCOS_PATH = "equilibrium.time_slice.global_quantities.psi_boundary"


# Power balance terms, keyed by the IDS path they fill (without the .value/.time leaf).
POWER_SIGNALS = {
    # Total injected neutral beam power, summed over the beamlines by the NB tree.
    # Stored in kW.  This is power into the vessel, not power absorbed: shine-through
    # and orbit losses are not subtracted, which is why it maps onto power_launched_nbi
    # rather than power_nbi.
    "summary.heating_current_drive.power_launched_nbi": _PowerSignal(
        mds_path=r"\NB::TOP.PINJ", treename="NB", to_watts=1e3
    ),
    # Total gyrotron power at the launchers, already corrected ("C" suffix, the same
    # node family as ec_launchers.beam.power_launched).  Stored in W.
    "summary.heating_current_drive.power_launched_ec": _PowerSignal(
        mds_path=r"\RF::TOP.ECH.TOTAL.ECHPWRC", treename="RF"
    ),
    # Ohmic power from the EFIT power balance, in W.  It follows the configured EFIT
    # tree, so a run-id EFIT (CAKE) gets its ohmic power from the same reconstruction
    # as its equilibrium.
    "summary.global_quantities.power_ohm": _PowerSignal(
        mds_path=r"\{efit_tree}::TOP.RESULTS.CONFINEMENT.POWER:POH", from_efit=True
    ),
    # Core radiated power from the 1-D bolometer inversion, in W.  POWER_CORE is the
    # part of the inversion inside the separatrix, which is what
    # power_radiated_inside_lcfs asks for.  (OMAS instead maps this field from
    # \BOLOM::PRAD_TOT, which is the total including the divertor legs.)
    "summary.global_quantities.power_radiated_inside_lcfs": _PowerSignal(
        mds_path=r"\SPECTROSCOPY::TOP.PRAD.BOLOM.BOLFIT01.ONED.POWER_CORE",
        treename="SPECTROSCOPY",
    ),
}


class SummaryMapper(IDSMapper):
    """Maps DIII-D COMMENTS/TRANSPORT tree data to the IMAS summary IDS."""

    CONFIG_PATH = "summary.yaml"
    DOCS_PATH = "summary.yaml"

    def __init__(self, efit_tree: str = "EFIT01", efit_run_id: str = None, **kwargs):
        """Initialize Summary mapper.

        Args:
            efit_tree: EFIT tree the ohmic power is taken from (e.g. 'EFIT01', 'EFIT').
            efit_run_id: Run id appended to the shot number for the 'EFIT' tree, as in
                EquilibriumMapper.  Only the ohmic power uses it; the other power terms
                come from trees that are keyed by the plain shot number.
        """
        super().__init__()
        self.efit_tree = efit_tree
        self.efit_run_id = efit_run_id
        self._build_specs()

    def _build_specs(self):
        """Build all IDS entry specifications."""

        # --- internal: fetch TAUE signal from TRANSPORT tree ---
        self.specs["summary._taue"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[
                Requirement(r"\TRANSPORT::TOP.GLOBAL.TIMES.TAUE", 0, "TRANSPORT"),
            ],
            ids_path="summary._taue",
            docs_file=self.CONFIG_PATH,
        )
        
        self.specs["summary._taue_time"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[
                Requirement(
                    r"dim_of(\TRANSPORT::TOP.GLOBAL.TIMES.TAUE, 0)",
                    0,
                    "TRANSPORT",
                ),
            ],
            ids_path="summary._taue_time",
            docs_file=self.CONFIG_PATH,
        )

        # Internal dependency - fetch the brief shot comment
        self.specs["summary._description"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[
                Requirement('\\D3D::TOP.COMMENTS:BRIEF', 0, 'D3D')
            ],
            ids_path="summary._description",
            docs_file=self.DOCS_PATH
        )

        # --- public: summary.global_quantities.tau_energy.value ---
        self.specs["summary.global_quantities.tau_energy.value"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["summary._taue"],
            compose=self._compose_tau_energy_value,
            ids_path="summary.global_quantities.tau_energy.value",
            docs_file=self.CONFIG_PATH,
        )

        # --- public: summary.global_quantities.tau_energy.time ---
        # Depends on both _taue_time (for the raw time array) and _taue (for
        # the valid-point mask, so that value and time stay the same length).
        self.specs["summary.global_quantities.tau_energy.time"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["summary._taue_time", "summary._taue"],
            compose=self._compose_tau_energy_time,
            ids_path="summary.global_quantities.tau_energy.time",
            docs_file=self.CONFIG_PATH,
        )

        # Public summary IDS field
        self.specs["summary.description"] = IDSEntrySpec(
            stage=RequirementStage.COMPUTED,
            depends_on=["summary._description"],
            compose=self._compose_description,
            ids_path="summary.description",
            docs_file=self.DOCS_PATH
        )

        for ids_prefix, signal in POWER_SIGNALS.items():
            self._build_power_specs(ids_prefix, signal)

        # --- internal: li_3 of the real-time EFIT and its time base (ms) ---
        self.specs["summary._li3"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(LI3_NODE, 0, REALTIME_EFIT_TREE)],
            ids_path="summary._li3",
            docs_file=self.CONFIG_PATH,
        )
        self.specs["summary._li3_time"] = IDSEntrySpec(
            stage=RequirementStage.DIRECT,
            static_requirements=[Requirement(LI3_TIME_NODE, 0, REALTIME_EFIT_TREE)],
            ids_path="summary._li3_time",
            docs_file=self.CONFIG_PATH,
        )

        # --- public: summary.global_quantities.li.value / .time ---
        # Both leaves depend on both nodes, for the same reason as the power terms.
        for leaf, compose in (("value", self._compose_li_value), ("time", self._compose_li_time)):
            self.specs[f"summary.global_quantities.li.{leaf}"] = IDSEntrySpec(
                stage=RequirementStage.COMPUTED,
                depends_on=["summary._li3", "summary._li3_time"],
                compose=compose,
                ids_path=f"summary.global_quantities.li.{leaf}",
                docs_file=self.CONFIG_PATH,
            )

        # --- internal: boundary flux of the real-time EFIT, its time base, Bt and Ip ---
        for name, node in BOUNDARY_FLUX_NODES.items():
            self.specs[f"summary._efitrt_{name.lower()}"] = IDSEntrySpec(
                stage=RequirementStage.DIRECT,
                static_requirements=[Requirement(node, 0, REALTIME_EFIT_TREE)],
                ids_path=f"summary._efitrt_{name.lower()}",
                docs_file=self.CONFIG_PATH,
            )

        # --- public: summary.global_quantities.v_loop.value / .time ---
        for leaf, compose in (("value", self._compose_v_loop_value), ("time", self._compose_v_loop_time)):
            self.specs[f"summary.global_quantities.v_loop.{leaf}"] = IDSEntrySpec(
                stage=RequirementStage.COMPUTED,
                depends_on=[f"summary._efitrt_{name.lower()}" for name in BOUNDARY_FLUX_NODES],
                compose=compose,
                ids_path=f"summary.global_quantities.v_loop.{leaf}",
                docs_file=self.CONFIG_PATH,
            )

    def _build_power_specs(self, ids_prefix: str, signal: _PowerSignal):
        """Register the value/time pair of one power balance term.

        Args:
            ids_prefix: IDS path without the .value/.time leaf, e.g.
                'summary.global_quantities.power_ohm'.
            signal: Which MDSplus node fills it and in what unit.
        """
        # Auxiliary node names are the IDS leaf, which is unique across POWER_SIGNALS.
        name = ids_prefix.rsplit(".", 1)[-1]
        value_node = f"summary._{name}"
        time_node = f"summary._{name}_time"

        for node, build in ((value_node, self._power_requirement), (time_node, self._power_time_requirement)):
            if signal.from_efit:
                # The EFIT tree is keyed by shot + run id, which resolve_shot cannot
                # express here: it applies to every requirement of the mapper, and the
                # other three power terms come from trees keyed by the plain shot.
                # A DERIVED requirement is built at resolve time and carries its own
                # shot, so only this one is shifted.
                self.specs[node] = IDSEntrySpec(
                    stage=RequirementStage.DERIVED,
                    derive_requirements=(
                        lambda shot, raw_data, build=build: [build(signal, shot)]
                    ),
                    ids_path=node,
                    docs_file=self.CONFIG_PATH,
                )
            else:
                # Shot 0 is the resolve-time placeholder for a static requirement.
                self.specs[node] = IDSEntrySpec(
                    stage=RequirementStage.DIRECT,
                    static_requirements=[build(signal, 0)],
                    ids_path=node,
                    docs_file=self.CONFIG_PATH,
                )

        # Both leaves depend on both nodes: the time base is masked with the mask of
        # the values (see _finite_mask), and the values are only returned once the
        # time base has confirmed it has the same length.
        for leaf, compose in (("value", self._compose_power_value), ("time", self._compose_power_time)):
            self.specs[f"{ids_prefix}.{leaf}"] = IDSEntrySpec(
                stage=RequirementStage.COMPUTED,
                depends_on=[value_node, time_node],
                compose=(lambda shot, raw_data, compose=compose, signal=signal: compose(shot, raw_data, signal)),
                ids_path=f"{ids_prefix}.{leaf}",
                docs_file=self.CONFIG_PATH,
            )

    def _efit_shot(self, shot: int) -> int:
        """Shot number the configured EFIT tree is keyed by, as EquilibriumMapper resolves it."""
        if self.efit_run_id:
            return int(str(shot) + self.efit_run_id)
        return shot

    def _power_requirement(self, signal: _PowerSignal, shot: int) -> Requirement:
        """Requirement for the power trace itself."""
        if signal.from_efit:
            return Requirement(
                signal.mds_path.format(efit_tree=self.efit_tree), self._efit_shot(shot), self.efit_tree
            )
        return Requirement(signal.mds_path, shot, signal.treename)

    def _power_time_requirement(self, signal: _PowerSignal, shot: int) -> Requirement:
        """Requirement for the time base of a power trace.

        dim_of() fetches a different physical quantity rather than transforming the
        signal, so it is allowed in a TDI expression; the ms -> s conversion is not,
        and happens in _compose_power_time.
        """
        requirement = self._power_requirement(signal, shot)
        return Requirement(f"dim_of({requirement.mds_path}, 0)", requirement.shot, requirement.treename)

    def _finite_mask(self, shot: int, raw_data: dict, signal: _PowerSignal) -> np.ndarray:
        """Samples that both leaves keep: the finite ones.

        Unlike tau_energy, nothing is dropped for being non-positive.  Zero is the
        normal value of every heating term before the source turns on, and the
        bolometer inversion can return a slightly negative core power when its
        baseline is over-subtracted; discarding those would silently shorten the trace
        where it is least suspicious.

        Raises:
            ValueError: If the node and its time base have different lengths, which
                would otherwise misalign every sample after the first missing one.
        """
        values = np.asarray(raw_data[self._power_requirement(signal, shot).as_key()], dtype=float).reshape(-1)
        times = np.asarray(
            raw_data[self._power_time_requirement(signal, shot).as_key()], dtype=float
        ).reshape(-1)
        if values.shape != times.shape:
            raise ValueError(
                f"{signal.mds_path} has {values.size} samples but its time base has {times.size}. "
                f"The two cannot be paired, so the signal cannot be mapped for shot {shot}."
            )
        return np.isfinite(values) & np.isfinite(times)

    def _compose_power_value(self, shot: int, raw_data: dict, signal: _PowerSignal) -> np.ndarray:
        """Compose a power balance term in W, dropping the samples _finite_mask rejects."""
        values = np.asarray(raw_data[self._power_requirement(signal, shot).as_key()], dtype=float).reshape(-1)
        return values[self._finite_mask(shot, raw_data, signal)] * signal.to_watts

    def _compose_power_time(self, shot: int, raw_data: dict, signal: _PowerSignal) -> np.ndarray:
        """Compose the time base of a power balance term in s (MDSplus stores ms)."""
        times = np.asarray(
            raw_data[self._power_time_requirement(signal, shot).as_key()], dtype=float
        ).reshape(-1)
        return times[self._finite_mask(shot, raw_data, signal)] / 1e3

    def _li3_mask(self, shot: int, raw_data: dict) -> np.ndarray:
        """Samples of the real-time li_3 that both leaves keep.

        The real-time EFIT writes li_3 = 0 for a slice it did not reconstruct (before
        breakdown and after the plasma is gone), so non-positive values are dropped
        along with non-finite ones. Large values during the current quench are kept:
        they are the reconstruction's answer, not a missing one.

        Raises:
            ValueError: If li_3 and ATIME have different lengths.
        """
        li3 = np.asarray(raw_data[Requirement(LI3_NODE, shot, REALTIME_EFIT_TREE).as_key()], dtype=float)
        times = np.asarray(raw_data[Requirement(LI3_TIME_NODE, shot, REALTIME_EFIT_TREE).as_key()], dtype=float)
        li3, times = li3.reshape(-1), times.reshape(-1)
        if li3.shape != times.shape:
            raise ValueError(
                f"{LI3_NODE} has {li3.size} samples but its time base {LI3_TIME_NODE} has {times.size}. "
                f"The two cannot be paired, so li cannot be mapped for shot {shot}."
            )
        return np.isfinite(li3) & (li3 > 0) & np.isfinite(times)

    def _compose_li_value(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose the internal inductance li_3 (dimensionless) of the real-time EFIT."""
        li3 = np.asarray(raw_data[Requirement(LI3_NODE, shot, REALTIME_EFIT_TREE).as_key()], dtype=float)
        return li3.reshape(-1)[self._li3_mask(shot, raw_data)]

    def _compose_li_time(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose the time base of li_3 in s (ATIME is stored in ms)."""
        times = np.asarray(raw_data[Requirement(LI3_TIME_NODE, shot, REALTIME_EFIT_TREE).as_key()], dtype=float)
        return times.reshape(-1)[self._li3_mask(shot, raw_data)] / 1e3

    def _boundary_flux(self, shot: int, raw_data: dict) -> Tuple[np.ndarray, np.ndarray]:
        """Boundary flux of the real-time EFIT in COCOS 11 (Wb) and its time base (s).

        The real-time EFIT writes SSIBRY = 0 for a slice whose boundary it did not
        reconstruct (after the plasma is lost, while CPASMA is still non-zero), so
        exact zeros are dropped along with non-finite samples: a step to zero would
        turn into a loop voltage of tens of volts.

        EFIT stores the flux in COCOS 1, 3, 5 or 7 depending on the signs of Bt and Ip,
        which psi_boundary's PSI transform resolves: psi_boundary (COCOS 11) =
        2 pi sign(Ip) SSIBRY.

        Raises:
            ValueError: If SSIBRY and GTIME have different lengths, or the kept time
                base is not strictly increasing or has fewer than two samples.
        """
        raw = {
            name: np.asarray(raw_data[Requirement(node, shot, REALTIME_EFIT_TREE).as_key()], dtype=float).reshape(-1)
            for name, node in BOUNDARY_FLUX_NODES.items()
        }
        ssibry, gtime = raw["SSIBRY"], raw["GTIME"]
        if ssibry.shape != gtime.shape:
            raise ValueError(
                f"{BOUNDARY_FLUX_NODES['SSIBRY']} has {ssibry.size} samples but its time base "
                f"{BOUNDARY_FLUX_NODES['GTIME']} has {gtime.size}. The two cannot be paired, so v_loop "
                f"cannot be mapped for shot {shot}."
            )
        keep = np.isfinite(ssibry) & (ssibry != 0) & np.isfinite(gtime)
        time = gtime[keep] / 1e3
        if time.size < 2 or np.any(np.diff(time) <= 0):
            raise ValueError(
                f"The time base of the reconstructed boundary flux of shot {shot} has {time.size} samples "
                f"and is not strictly increasing with at least two of them, so it cannot be differentiated."
            )
        psi_boundary = apply_cocos_transform(ssibry[keep], raw["BCENTR"], raw["CPASMA"], BOUNDARY_FLUX_COCOS_PATH)
        return psi_boundary, time

    def _compose_v_loop_value(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose the surface loop voltage in V: the time derivative of the boundary flux.

        In COCOS 11 this is v_loop = d psi_boundary / dt, with the sign of Ip in a flat
        top, as the IMAS definition asks (positive drives positive current). EFIT01
        computes its AEQDSK.VSURF the same way. np.gradient takes second-order central
        differences on the uneven GTIME spacing; the result is noisy sample to sample,
        but its average over a window telescopes to the flux change across it.
        """
        psi_boundary, time = self._boundary_flux(shot, raw_data)
        return np.gradient(psi_boundary, time)

    def _compose_v_loop_time(self, shot: int, raw_data: dict) -> np.ndarray:
        """Compose the time base of v_loop in s (GTIME is stored in ms)."""
        return self._boundary_flux(shot, raw_data)[1]

    def _compose_tau_energy_value(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Compose energy confinement time values (seconds).

        TRANSPORT.GLOBAL.TIMES.TAUE is stored in seconds.  Non-positive,
        non-finite, and unphysically large values (> 5 s; near-zero-power
        artifacts near the L→H transition) are removed; the corresponding
        time points are also removed by _compose_tau_energy_time via the same
        mask stored on this array.
        """
        key = Requirement(
            r"\TRANSPORT::TOP.GLOBAL.TIMES.TAUE", shot, "TRANSPORT"
        ).as_key()
        tau_e = np.asarray(raw_data[key], dtype=float)
        mask = np.isfinite(tau_e) & (tau_e > 0) & (tau_e < 5.0)
        return tau_e[mask]

    def _compose_tau_energy_time(self, shot: int, raw_data: dict) -> np.ndarray:
        """
        Compose time base for tau_energy (seconds).

        dim_of(..., 0) returns milliseconds; divide by 1e3 to convert to seconds.
        Applies the same valid-point mask as _compose_tau_energy_value so that
        value and time arrays have the same length.
        """
        time_key = Requirement(
            r"dim_of(\TRANSPORT::TOP.GLOBAL.TIMES.TAUE, 0)",
            shot,
            "TRANSPORT",
        ).as_key()
        value_key = Requirement(
            r"\TRANSPORT::TOP.GLOBAL.TIMES.TAUE", shot, "TRANSPORT"
        ).as_key()
        tau_e = np.asarray(raw_data[value_key], dtype=float)
        mask = np.isfinite(tau_e) & (tau_e > 0) & (tau_e < 5.0)
        t = np.asarray(raw_data[time_key], dtype=float) / 1e3
        return t[mask]

    def _compose_description(self, shot: int, raw_data: dict) -> str:
        """Compose the brief shot comment as a string."""
        key = Requirement('\\D3D::TOP.COMMENTS:BRIEF', shot, 'D3D').as_key()
        value = raw_data[key]
        if isinstance(value, bytes):
            value = value.decode()
        return str(value)


    def get_specs(self) -> Dict[str, IDSEntrySpec]:
        return self.specs
