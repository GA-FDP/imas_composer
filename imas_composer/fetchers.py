"""
Fetchers - Data retrieval utilities for imas_composer.

This module provides concrete fetching implementations for use with ImasComposer.
It is intentionally separate from composer.py so that ImasComposer itself has no
dependency on any specific data backend (MDSplus, ptdata, etc.).

Public API:
    fetch_requirements: Fetch a list of Requirement objects via toksearch
    simple_load: Convenience wrapper that runs the full resolve-fetch-compose loop
    save_mapped_data: Write mapped IDS data, as returned by simple_load, to a file
    load_mapped_data: Read mapped IDS data written by save_mapped_data, like simple_load
"""

import re
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union

import awkward as ak
import numpy as np

from .core import Requirement, NoData
from .composer import ImasComposer

try:
    from toksearch.interfaces.req_interface import fetch_many_from_req
    # Patches the DIII-D servers and PTDATA support into toksearch's req_interface
    import toksearch_d3d
    TOKSEARCH_AVAILABLE = True
except ImportError:
    TOKSEARCH_AVAILABLE = False
    fetch_many_from_req = None

# MDSplus status codes meaning the data does not exist for this shot.
# getMany reports a missing bare node as INVTREE instead of NNF.
_NO_DATA_PATTERN = re.compile(r"%TREE-[A-Z]-(FOPENR|NODATA|NNF|INVTREE)\b")

# ImasComposer options that change the mapped data, stored with it by save_mapped_data
COMPOSER_OPTIONS = (
    "efit_tree", "efit_run_id", "profiles_tree", "profiles_run_id",
    "fast_ece", "include_rip", "crop_core_profiles",
)


def _as_no_data(exc: Exception) -> Exception:
    """Convert an MDSplus "no data" error into NoData, pass other errors through."""
    if _NO_DATA_PATTERN.search(str(exc)):
        return NoData(str(exc))
    return exc


def _is_missing_ptdata(value: dict) -> bool:
    """ptdata reports a point without data through an all-zero pthead2 header."""
    return not np.any(value['rarray'])


def _as_float64(value: Any) -> Any:
    """Cast floating-point data (array or numpy scalar) to float64, pass anything else through.

    MDSplus stores most signals as float32 and numpy >= 2 keeps float32 when it is
    combined with a Python float, so unit conversions downstream would lose precision.
    """
    if isinstance(value, (np.ndarray, np.floating)) and np.issubdtype(value.dtype, np.floating):
        return value.astype(np.float64, copy=False)
    return value


def fetch_requirements(
    requirements: List[Requirement],
) -> Dict[Tuple[str, int, str], Any]:
    """
    Fetch a list of requirements via toksearch.

    Requirements with treename == "__ptdata__" are batched into a single
    tree-less getMany() of ptdata2/dim_of/pthead2 TDI, returning a dict with
    keys 'data', 'times' (ms), and 'rarray'.  Everything else is batched per
    (treename, shot) and evaluated as TDI against an MDSplus tree; requirements
    with isolated=True are fetched one by one with get() instead of in the
    getMany() batch.  Every group is tried first against the FDP thin client
    and then atlas.

    Args:
        requirements: List of Requirement objects to fetch.

    Returns:
        Dict mapping each requirement's as_key() tuple to its fetched value,
        or to the Exception if fetching failed. Missing data (missing tree,
        empty node, node not found, ptdata point without data) is stored as NoData.
        Floating-point data (including ptdata 'data' and 'times') is cast to float64.

    Raises:
        RuntimeError: If toksearch is not installed.
    """
    if not requirements:
        return {}

    if not TOKSEARCH_AVAILABLE:
        raise RuntimeError(
            "toksearch and toksearch_d3d are required for fetching requirements "
            "but are not installed. Install them with: "
            "conda install -c ga-fdp toksearch toksearch_d3d"
        )

    unique_requirements = []
    seen_keys = set()
    for req in requirements:
        key = req.as_key()
        if key in seen_keys:
            continue
        seen_keys.add(key)
        unique_requirements.append(req)

    raw_data = fetch_many_from_req(unique_requirements)
    for req in unique_requirements:
        key = req.as_key()
        value = raw_data[key]
        if isinstance(value, Exception):
            raw_data[key] = _as_no_data(value)
        elif req.treename == "__ptdata__":
            if _is_missing_ptdata(value):
                raw_data[key] = NoData(
                    f"PTDATA point '{req.mds_path}' #{req.shot}: pthead2 returned an all-zero header (no data)"
                )
            else:
                value['data'] = _as_float64(value['data'])
                value['times'] = _as_float64(value['times'])
        else:
            raw_data[key] = _as_float64(value)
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
    max_iterations: int = 10,
) -> Dict[str, Any]:
    """
    Simple utility function to resolve and compose IDS data in one call.

    Runs the full resolve-fetch-compose loop, fetching through toksearch.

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
        max_iterations: Maximum resolve-fetch iterations (default: 10)

    Returns:
        Dict mapping each ids_path -> composed IDS data, or NoData if the
        data for that path is not available

    Raises:
        RuntimeError: If toksearch is not installed, or if requirements
            cannot be resolved or a fetch fails for a reason other than
            missing data.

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
            crop_core_profiles=crop_core_profiles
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


def _mapped_value_to_arrays(ids_path: str, value: Any) -> Dict[str, np.ndarray]:
    """Turn one mapped value into the npz arrays stored under '<ids_path>/'."""
    if isinstance(value, NoData):
        return {f"{ids_path}/kind": np.array("nodata"), f"{ids_path}/message": np.array(str(value))}
    if isinstance(value, ak.Array):
        form, length, buffers = ak.to_buffers(ak.to_packed(value))
        arrays = {
            f"{ids_path}/kind": np.array("awkward"),
            f"{ids_path}/form": np.array(form.to_json()),
            f"{ids_path}/length": np.array(length),
        }
        arrays.update({f"{ids_path}/buffers/{key}": buffer for key, buffer in buffers.items()})
        return arrays
    if isinstance(value, np.ndarray):
        kind = "array"
    elif isinstance(value, np.generic):
        kind = "numpy_scalar"
    elif isinstance(value, (bool, int, float, str)):
        kind = "python_scalar"
    else:
        raise TypeError(f"{ids_path}: cannot save a value of type {type(value).__name__}")
    data = np.asarray(value)
    if data.dtype.hasobject:
        raise TypeError(f"{ids_path}: cannot save an array of dtype object without pickle")
    return {f"{ids_path}/kind": np.array(kind), f"{ids_path}/data": data}


def _mapped_value_from_npz(npz: np.lib.npyio.NpzFile, ids_path: str) -> Any:
    """Rebuild the mapped value _mapped_value_to_arrays stored under '<ids_path>/'."""
    kind = npz[f"{ids_path}/kind"].item()
    if kind == "nodata":
        return NoData(npz[f"{ids_path}/message"].item())
    if kind == "awkward":
        prefix = f"{ids_path}/buffers/"
        buffers = {name[len(prefix):]: npz[name] for name in npz.files if name.startswith(prefix)}
        return ak.from_buffers(npz[f"{ids_path}/form"].item(), int(npz[f"{ids_path}/length"]), buffers)
    data = npz[f"{ids_path}/data"]
    if kind == "numpy_scalar":
        return data[()]
    if kind == "python_scalar":
        return data.item()
    return data


def save_mapped_data(
    data: Dict[str, Any],
    shot: int,
    path: Union[str, Path],
    composer: Optional[ImasComposer] = None,
) -> None:
    """
    Write mapped IDS data to an .npz file, as it is: no conversion to IDS structures.

    Awkward arrays are stored in awkward's buffer format (JSON form, length and flat
    buffers), so the file holds only plain numpy arrays and loads without pickle.
    The shot and the COMPOSER_OPTIONS of the composer are stored with the data.

    Args:
        data: Dict mapping each ids_path -> IDS data or NoData, as returned by simple_load
        shot: Shot number of the data
        path: File to write, used as given (no .npz is appended)
        composer: ImasComposer the data was composed with. If None, the default
            ImasComposer(), as in simple_load.

    Raises:
        TypeError: If a value is not an awkward array, a numpy array or scalar, a Python
            bool, int, float or str, or NoData, or is a numpy array of dtype object.
    """
    if composer is None:
        composer = ImasComposer()
    arrays = {"shot": np.array(shot)}
    for option in COMPOSER_OPTIONS:
        arrays[f"composer/{option}"] = np.array(getattr(composer, option))
    for ids_path, value in data.items():
        arrays.update(_mapped_value_to_arrays(ids_path, value))
    with open(path, "wb") as f:
        np.savez(f, **arrays)


def load_mapped_data(
    ids_paths: List[str],
    shot: int,
    path: Union[str, Path],
    composer: Optional[ImasComposer] = None,
) -> Dict[str, Any]:
    """
    Read mapped IDS data written by save_mapped_data, in place of fetching it with simple_load.

    Args:
        ids_paths: List of full IDS paths to load (e.g., ['ece.channel.t_e.data'])
        shot: Shot number; must be the shot the file was saved with
        path: File written by save_mapped_data
        composer: ImasComposer whose COMPOSER_OPTIONS the file must have been saved with.
            If None, the default ImasComposer(), as in simple_load.

    Returns:
        Dict mapping each ids_path -> IDS data, or NoData if the data was not available

    Raises:
        ValueError: If the file holds data of another shot, or composed with other options.
        KeyError: If the file holds no data for some of ids_paths.

    Example:
        >>> save_mapped_data(simple_load(['equilibrium.time'], 200000), 200000, 'eq_200000.npz')
        >>> result = load_mapped_data(['equilibrium.time'], 200000, 'eq_200000.npz')

        Data composed with other options needs a composer with the same options:
        >>> composer = ImasComposer(efit_tree='EFIT02')
        >>> save_mapped_data(simple_load(['equilibrium.time'], 200000, composer=composer),
        ...                  200000, 'eq02_200000.npz', composer=composer)
        >>> result = load_mapped_data(['equilibrium.time'], 200000, 'eq02_200000.npz', composer=composer)
    """
    if composer is None:
        composer = ImasComposer()
    with np.load(path, allow_pickle=False) as npz:
        saved_shot = int(npz["shot"])
        if saved_shot != shot:
            raise ValueError(f"{path} holds data of shot {saved_shot}, not {shot}")
        mismatched = {
            option: (npz[f"composer/{option}"].item(), getattr(composer, option))
            for option in COMPOSER_OPTIONS
            if npz[f"composer/{option}"].item() != getattr(composer, option)
        }
        if mismatched:
            raise ValueError(f"{path} was composed with other options, (saved, requested): {mismatched}")
        missing = [ids_path for ids_path in ids_paths if f"{ids_path}/kind" not in npz.files]
        if missing:
            raise KeyError(f"{path} holds no data for {missing}")
        return {ids_path: _mapped_value_from_npz(npz, ids_path) for ids_path in ids_paths}
