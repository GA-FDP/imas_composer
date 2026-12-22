"""
Base class for IDS mappers.

Provides common functionality shared across all IDS implementations.

IMPORTANT: All user-facing IDS fields must be RequirementStage.COMPUTED
-------------------------------------------------------------------
The ImasComposer.compose() method requires all fields to be COMPUTED stage.
Only internal dependency fields (conventionally prefixed with _) should be DIRECT.

Pattern for simple pass-through fields:
    # Internal dependency
    self.specs["ids._internal_field"] = IDSEntrySpec(
        stage=RequirementStage.DIRECT,
        static_requirements=[Requirement('path.to.data', 0, tree)],
        ids_path="ids._internal_field",
        docs_file=self.DOCS_PATH
    )

    # User-facing field (COMPUTED with passthrough lambda)
    self.specs["ids.user.field"] = IDSEntrySpec(
        stage=RequirementStage.COMPUTED,
        depends_on=["ids._internal_field"],
        compose=lambda shot, raw: raw[Requirement('path.to.data', shot, tree).as_key()],
        ids_path="ids.user.field",
        docs_file=self.DOCS_PATH
    )

Factory Pattern:
----------------
IDS mappers should use IDSFactory to create mapper instances.
This allows for tree-specific or configuration-specific mapper implementations.

"""

from typing import Dict, List
from pathlib import Path
import yaml


def efit_digitizer_counts(shot: int) -> int:
    """
    Number of digitizer counts in EFIT's uncertainty floor of the magnetics and coil currents (EFIT's vbit).

    EFIT sets vbit = 80 for shots after 152000 and keeps its default 10 before (setup_data_fetch.F90).
    The DIII-D magnetics digitizers moved from 12-bit to 16-bit words between shots 150000 and 151500,
    which made one count about 8x smaller in physical units (ptdata headers), so 80 counts after the
    upgrade are the floor of 10 counts before it.

    Args:
        shot: DIII-D shot number.

    Returns:
        Number of digitizer counts, multiplied by the physical unit of one count, header[3]*header[4].
    """
    return 80 if shot > 152000 else 10


class IDSMapper:
    """Base class for all IDS mappers."""

    # Subclasses should override these
    CONFIG_PATH: str = None  # e.g., "ece.yaml"
    DOCS_PATH: str = None    # e.g., "electron_cyclotron_emission.yaml"
    config: dict

    def __init__(self, **kwargs):
        """Initialize the IDS mapper."""
        # Load configuration (static values and field list)
        self.config = self._load_config()
        self.static_values = self.config.get('static_values', {})
        self.supported_fields = self.config.get('fields', [])

        # Subclasses should initialize self.specs
        self.specs: Dict = {}

    def _load_config(self) -> Dict:
        """
        Load IDS configuration from YAML file.

        Returns:
            Dict with 'static_values' and 'fields' keys
        """
        if not self.CONFIG_PATH:
            return {}

        yaml_path = Path(__file__).parent / self.CONFIG_PATH
        if yaml_path.exists():
            with open(yaml_path, 'r') as f:
                return yaml.safe_load(f) or {}
        return {}

    def get_supported_fields(self) -> List[str]:
        """
        Get list of all supported IDS fields.

        Returns:
            List of IMAS schema paths (e.g., ['channel.name', 'channel.t_e.data'])
        """
        return self.supported_fields

    def resolve_shot(self, shot: int) -> int:
        """
        Resolve shot number for this IDS.

        This method can be overridden by subclasses to modify the shot number
        before it's used in Requirements (e.g., to append run IDs).

        Args:
            shot: Base shot number

        Returns:
            Resolved shot number (default: unchanged)

        Example:
            # Default behavior (most IDS mappers)
            >>> mapper = IDSMapper()
            >>> mapper.resolve_shot(200000)
            200000

            # Equilibrium with run_id (overridden)
            >>> eq_mapper = EquilibriumMapper(efit_run_id='01')
            >>> eq_mapper.resolve_shot(200000)
            20000001
        """
        return shot
