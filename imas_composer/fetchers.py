"""
Fetchers - Data retrieval utilities for imas_composer.

This module provides concrete fetching implementations for use with ImasComposer.
It is intentionally separate from composer.py so that ImasComposer itself has no
dependency on any specific data backend (MDSplus, ptdata, etc.).

Public API:
    fetch_requirements: Fetch a list of Requirement objects from MDSplus via OMAS
    simple_load: Convenience wrapper that runs the full resolve-fetch-compose loop
"""

import re
from typing import Dict, List, Tuple, Any, Optional
from .core import Requirement, NoData
from .composer import ImasComposer
from .ids.charge_exchange import DEFAULT_CER_ANALYSIS_TYPE


# MDSplus status codes meaning the data does not exist for this shot.
# getMany reports a missing bare node as INVTREE instead of NNF.
_NO_DATA_PATTERN = re.compile(r"%TREE-[A-Z]-(FOPENR|NODATA|NNF|INVTREE)\b")


def _as_no_data(exc: Exception) -> Exception:
    """Convert an MDSplus "no data" error into NoData, pass other errors through."""
    if _NO_DATA_PATTERN.search(str(exc)):
        return NoData(str(exc))
    return exc


def fetch_requirements(requirements: List[Requirement]) -> Dict[Tuple[str, int, str], Any]:
    """
    Fetch a list of requirements from MDSplus via OMAS mdsvalue.

    Requirements are grouped by (treename, shot) for efficient batching.
    Requirements with isolated=True are fetched one by one instead of in the getMany batch.

    Requirements with treename == "__ptdata__" are treated as ptdata signals:
    the mds_path is used as the signal name and three TDI expressions are built
    (ptdata2 for data, dim_of for time, pthead2/__rarray for the header).  The
    result is stored as a dict with keys 'data', 'times' (ms), and 'rarray',
    matching the format expected by mapper compose functions.

    Args:
        requirements: List of Requirement objects to fetch.

    Returns:
        Dict mapping each requirement's as_key() tuple to its fetched value,
        or to the Exception if fetching failed. Errors caused by missing data
        (missing tree, empty node, node not found) are stored as NoData.

    Raises:
        RuntimeError: If OMAS is not installed.
    """
    if not requirements:
        return {}

    #make lazy import to load only if needed
    try:
        from omas import mdsvalue  #slow import
    except ImportError:
        raise RuntimeError(
            "OMAS is required for fetching requirements but is not installed."
        )

    ptdata_reqs = [r for r in requirements if r.treename == "__ptdata__"]
    mds_reqs = [r for r in requirements if r.treename != "__ptdata__"]

    raw_data = {}

    # --- __ptdata__ requirements: translate to ptdata2/pthead2 TDI via OMAS ---
    if ptdata_reqs:
        seen_keys = set()
        for req in ptdata_reqs:
            k = req.as_key()
            if k in seen_keys:
                continue
            seen_keys.add(k)
            sig = req.mds_path
            shot = req.shot
            tdi = {
                'data':   f'ptdata2("{sig}",{shot})',
                'times':  f'dim_of(ptdata2("{sig}",{shot}),0)',
                'rarray': f'pthead2("{sig}",{shot}), __rarray',
            }
            try:
                result = mdsvalue('d3d', treename=None, pulse=shot, TDI=tdi)
                tree_data = result.raw()
                raw_data[k] = {
                    'data':   tree_data['data'],
                    'times':  tree_data['times'],
                    'rarray': tree_data['rarray'],
                }
            except Exception as e:
                raw_data[k] = _as_no_data(e)

    # --- MDSplus requirements ---
    if mds_reqs:
        by_tree_shot = {}
        for req in mds_reqs:
            key = (req.treename, req.shot)
            if key not in by_tree_shot:
                by_tree_shot[key] = []
            by_tree_shot[key].append(req)

        for (treename, shot), reqs in by_tree_shot.items():
            # getMany truncates multi-dimensional string arrays to their first row; a plain TDI string uses get
            for req in [r for r in reqs if r.isolated]:
                try:
                    raw_data[req.as_key()] = mdsvalue('d3d', treename=treename, pulse=shot, TDI=req.mds_path).raw()
                except Exception as e:
                    raw_data[req.as_key()] = _as_no_data(e)

            batched = [r for r in reqs if not r.isolated]
            if not batched:
                continue
            tdi_query = {req.mds_path: req.mds_path for req in batched}
            try:
                result = mdsvalue('d3d', treename=treename, pulse=shot, TDI=tdi_query)
                tree_data = result.raw()
                for req in batched:
                    value = tree_data[req.mds_path]
                    raw_data[req.as_key()] = _as_no_data(value) if isinstance(value, Exception) else value
            except Exception as e:
                for req in batched:
                    raw_data[req.as_key()] = _as_no_data(e)

    return raw_data


def simple_load(
    ids_paths: List[str],
    shot: int,
    composer: Optional[ImasComposer] = None,
    efit_tree: str = "EFIT01",
    efit_run_id: str = "",
    profiles_tree: str = "ZIPFIT01",
    profiles_run_id: str = "",
    fast_ece: bool = False,
    include_rip: bool = False,
    crop_core_profiles: bool = False,
    cer_analysis_type: str = DEFAULT_CER_ANALYSIS_TYPE,
    max_iterations: int = 10
) -> Dict[str, Any]:
    """
    Simple utility function to resolve and compose IDS data in one call.

    Runs the full resolve-fetch-compose loop using fetch_requirements for data
    retrieval (MDSplus via OMAS and ptdata). Requires OMAS to be installed.

    Args:
        ids_paths: List of full IDS paths to compose (e.g., ['ece.channel.t_e.data'])
        shot: Shot number
        composer: Optional pre-configured ImasComposer instance. If None, creates new instance.
        efit_tree: EFIT tree (default: 'EFIT01', ignored if composer provided)
        efit_run_id: Run id appended to pulse for 'EFIT' tree (default: '')
        profiles_tree: Profiles tree (default: 'ZIPFIT01', ignored if composer provided)
        profiles_run_id: Run ID appended to pulse for OMFIT_PROFS tree (default: '')
        fast_ece: Whether to load fast_ece data (default: False)
        include_rip: Whether to include RIP data for interferometer IDS (default: False)
        crop_core_profiles: Whether to crop core_profiles to inside the separatrix (rho <= 1)
            (default: False, keeps scrape-off layer data)
        cer_analysis_type: CER analysis flavour the charge_exchange IDS is read from, one of
            CER_ANALYSIS_TYPES (default: 'CERAUTO', the only one filled for nearly every shot;
            'CERFIT' exists only where a dedicated fit was run and yields no channels elsewhere)
        max_iterations: Maximum resolve-fetch iterations (default: 10)

    Returns:
        Dict mapping each ids_path -> composed IDS data, or NoData if the
        data for that path is not available

    Raises:
        RuntimeError: If requirements cannot be resolved or a fetch fails
            for a reason other than missing data.

    Example:
        >>> result = simple_load(['equilibrium.time'], 200000)
        >>> result = simple_load(['ece.channel.t_e.data'], 180000, efit_tree='EFIT02')
    """
    if composer is None:
        composer = ImasComposer(
            efit_tree=efit_tree,
            efit_run_id=efit_run_id,
            profiles_tree=profiles_tree,
            profiles_run_id=profiles_run_id,
            fast_ece=fast_ece,
            include_rip=include_rip,
            crop_core_profiles=crop_core_profiles,
            cer_analysis_type=cer_analysis_type
        )

    raw_data = {}

    for _ in range(max_iterations):
        status, requirements = composer.resolve(ids_paths, shot, raw_data)

        if all(status.values()):
            break

        fetched = fetch_requirements(requirements)

        for key, value in fetched.items():
            if isinstance(value, Exception) and not isinstance(value, NoData):
                raise RuntimeError(
                    f"Failed to fetch requirement {key}: {value}"
                ) from value

        raw_data.update(fetched)
    else:
        unresolved = [path for path, resolved in status.items() if not resolved]
        raise RuntimeError(
            f"Could not resolve {unresolved} within {max_iterations} iterations"
        )

    return composer.compose(ids_paths, shot, raw_data)
