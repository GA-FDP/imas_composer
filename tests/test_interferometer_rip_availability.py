"""
Offline tests for dropping unusable RIP channels.

The RPI tree is empty for a large fraction of DIII-D shots. Before `_available_rip_channels`,
one missing node made `compose()` report `NoData` for the whole `interferometer.channel.n_e_line`,
so the CO2 chords were lost as well and the consumer crashed on a `NoData` where it expected an
array. These tests build `raw_data` by hand, so they never touch MDSplus.

The expected values are written out here from the MDSplus node layout, not taken from the mapper.
"""

import numpy as np
import pytest

from imas_composer.core import NoData, Requirement
from imas_composer.ids.interferometer import InterferometerMapper

# Shot numbers chosen for the two RIP node layouts. 203886 is past
# RIP_MULTI_MEASUREMENT_SHOT and past 202680, so it has Z, P, N and T; 174742 is before it, so
# it has the three single-node channels and no spread to build an error from.
NEW_FORMAT_SHOT = 203886
OLD_FORMAT_SHOT = 174742

# Enough samples that the pre-shot window clears RIP_MIN_PRE_SHOT_SAMPLES and is longer than
# both the width-5 median filter and the 20-sample noise block the error estimate runs over.
N_TIME = 2000

# Every per-channel field of the IDS. They must all agree on how many channels there are.
PER_CHANNEL_FIELDS = [
    "interferometer.channel.identifier",
    "interferometer.channel.name",
    "interferometer.channel.line_of_sight.first_point.r",
    "interferometer.channel.line_of_sight.first_point.z",
    "interferometer.channel.line_of_sight.first_point.phi",
    "interferometer.channel.line_of_sight.second_point.r",
    "interferometer.channel.line_of_sight.second_point.z",
    "interferometer.channel.line_of_sight.second_point.phi",
    "interferometer.channel.line_of_sight.third_point.r",
    "interferometer.channel.line_of_sight.third_point.z",
    "interferometer.channel.line_of_sight.third_point.phi",
    "interferometer.channel.wavelength.value",
    "interferometer.channel.n_e_line.time",
    "interferometer.channel.n_e_line.data",
    "interferometer.channel.n_e_line.error",
    "interferometer.channel.n_e_line.validity_timed",
]


@pytest.fixture
def mapper():
    """An interferometer mapper with RIP switched on."""
    return InterferometerMapper(include_rip=True)


def _time_ms(n=N_TIME):
    """A time base in ms straddling t = 0, so the pre-shot window is non-empty."""
    return np.linspace(-500.0, 5000.0, n)


def _noise(seed, n=N_TIME):
    """Deterministic pre-shot noise, so the error estimates come out finite and non-zero."""
    return np.random.default_rng(seed).normal(0.0, 1.0, n)


def _co2_raw_data(shot):
    """
    Hand-built CO2 half of raw_data: four chords on one time base.

    The BCI node names are spelled out here rather than taken from the mapper, so that a change
    of tree or node name shows up as a failure.
    """
    tree = "BCI::TOP.MAIN" if shot > 197528 else "BCI::TOP"
    time_ms = _time_ms()
    # A ramp in 1e13 cm^-2; the mapper multiplies by 1e6 to reach m^-2.
    density = (np.clip(np.linspace(-0.5, 3.0, N_TIME), 0.0, None) + 1e-3 * _noise(0)) * 1e13
    raw = {
        Requirement(f"dim_of(\\{tree}.DENR0)", shot, "BCI").as_key(): time_ms,
        Requirement(f"dim_of(\\{tree}.STATR0)", shot, "BCI").as_key(): time_ms,
    }
    for name in ["R0", "V1", "V2", "V3"]:
        raw[Requirement(f"\\{tree}.DEN{name}", shot, "BCI").as_key()] = density.copy()
        raw[Requirement(f"\\{tree}.STAT{name}", shot, "BCI").as_key()] = np.zeros(N_TIME)
    return raw


def _rip_raw_data(mapper, shot, channels, missing=(), identical=False):
    """
    Hand-built RIP half of raw_data.

    Parameters
    ----------
    mapper : InterferometerMapper
        Used only for the channel-name-to-node-path mapping.
    shot : int
        Shot number; selects the single-node or four-measurement layout.
    channels : list of str
        Channel names to write.
    missing : iterable of str
        Channels whose nodes are stored as `NoData`, as an empty RPI tree returns them.
    identical : bool
        Give every channel the same phase trace, so that only the calibration distinguishes them.
    """
    time_ms = _time_ms()
    # Phase in degrees, rising with the plasma. Each measurement differs slightly, which is what
    # the four-measurement error estimate is built from.
    phase = np.clip(np.linspace(-20.0, 900.0, N_TIME), 0.0, None) + _noise(1)
    raw = {}
    for i, channel in enumerate(channels):
        signal_paths, time_path = mapper._rip_signal_paths(channel, shot)
        absent = channel in missing
        no_data = NoData("%TREE-E-NODATA, No data available for this node")
        for j, path in enumerate(signal_paths):
            offset = 0.0 if identical else i
            spread = 1.0 if identical else 1.0 + 0.01 * j
            raw[Requirement(path, shot, "RPI").as_key()] = (
                no_data if absent else phase * spread + offset
            )
        raw[Requirement(f"dim_of({time_path})", shot, "RPI").as_key()] = (
            no_data if absent else time_ms
        )
    return raw


def _compose(mapper, shot, raw_data, fields=PER_CHANNEL_FIELDS):
    """Call each field's compose function directly, bypassing fetching."""
    return {field: mapper.specs[field].compose(shot, raw_data) for field in fields}


def test_all_rip_channels_present(mapper):
    """With every RIP node filled, the IDS has the four CO2 chords plus Z, P, N and T."""
    channels = mapper._get_rip_channel_names(NEW_FORMAT_SHOT)
    assert channels == ["Z", "P", "N", "T"], "203886 is past 202680, so T exists"

    raw = _co2_raw_data(NEW_FORMAT_SHOT)
    raw.update(_rip_raw_data(mapper, NEW_FORMAT_SHOT, channels))
    composed = _compose(mapper, NEW_FORMAT_SHOT, raw)

    identifiers = list(composed["interferometer.channel.identifier"])
    assert identifiers == ["r0", "v1", "v2", "v3", "RIPZ", "RIPP", "RIPN", "RIPT"]
    for field, value in composed.items():
        assert len(value) == 8, f"{field} has {len(value)} channels, expected 8"


def test_a_dead_rip_channel_is_dropped_everywhere(mapper):
    """
    A RIP channel whose nodes are NoData disappears from every per-channel field at once.

    A field that kept it would make the IDS ragged: the geometry would describe a channel the
    measurements do not have.
    """
    channels = mapper._get_rip_channel_names(NEW_FORMAT_SHOT)
    raw = _co2_raw_data(NEW_FORMAT_SHOT)
    raw.update(_rip_raw_data(mapper, NEW_FORMAT_SHOT, channels, missing=["P"]))
    composed = _compose(mapper, NEW_FORMAT_SHOT, raw)

    identifiers = list(composed["interferometer.channel.identifier"])
    assert identifiers == ["r0", "v1", "v2", "v3", "RIPZ", "RIPN", "RIPT"]
    for field, value in composed.items():
        assert len(value) == 7, f"{field} has {len(value)} channels, expected 7"

    # The wavelengths still identify which channel is which system.
    wavelengths = [w[0] for w in composed["interferometer.channel.wavelength.value"]]
    assert wavelengths == [10.6e-6] * 4 + [461.5e-6] * 3


def test_an_empty_rpi_tree_keeps_the_co2_chords(mapper):
    """
    This is the regression. An empty RPI tree used to take the CO2 chords with it.
    """
    channels = mapper._get_rip_channel_names(NEW_FORMAT_SHOT)
    raw = _co2_raw_data(NEW_FORMAT_SHOT)
    raw.update(_rip_raw_data(mapper, NEW_FORMAT_SHOT, channels, missing=channels))
    composed = _compose(mapper, NEW_FORMAT_SHOT, raw)

    assert list(composed["interferometer.channel.identifier"]) == ["r0", "v1", "v2", "v3"]
    for field, value in composed.items():
        assert len(value) == 4, f"{field} has {len(value)} channels, expected 4"

    data = composed["interferometer.channel.n_e_line.data"]
    assert np.all(np.isfinite(np.asarray(data))), "the CO2 data must survive untouched"
    assert np.max(np.asarray(data)) == pytest.approx(3.0e19, rel=1e-2), (
        "the ramp peaks at 3e13 cm^-2, i.e. 3e19 m^-2"
    )


def test_an_empty_node_counts_as_missing(mapper):
    """A node that is present but holds no samples is as unusable as a NoData."""
    channels = mapper._get_rip_channel_names(NEW_FORMAT_SHOT)
    raw = _co2_raw_data(NEW_FORMAT_SHOT)
    raw.update(_rip_raw_data(mapper, NEW_FORMAT_SHOT, channels))
    signal_paths, _ = mapper._rip_signal_paths("N", NEW_FORMAT_SHOT)
    raw[Requirement(signal_paths[0], NEW_FORMAT_SHOT, "RPI").as_key()] = np.array([])

    assert mapper._available_rip_channels(NEW_FORMAT_SHOT, raw) == ["Z", "P", "T"]


def test_unfetched_rip_requirement_is_an_explicit_error(mapper):
    """
    Dropping a RIP requirement from a spec's depends_on must fail loudly, not silently drop the
    channel: a silently missing channel is exactly the failure mode this change is fixing.
    """
    channels = mapper._get_rip_channel_names(NEW_FORMAT_SHOT)
    raw = _co2_raw_data(NEW_FORMAT_SHOT)
    raw.update(_rip_raw_data(mapper, NEW_FORMAT_SHOT, channels))
    signal_paths, _ = mapper._rip_signal_paths("Z", NEW_FORMAT_SHOT)
    del raw[Requirement(signal_paths[0], NEW_FORMAT_SHOT, "RPI").as_key()]

    with pytest.raises(KeyError, match="was never fetched"):
        mapper._available_rip_channels(NEW_FORMAT_SHOT, raw)


def test_every_per_channel_field_declares_the_rip_dependency(mapper):
    """
    Each per-channel spec must declare the RIP requirements, otherwise it cannot know which
    channels survived and `_available_rip_channels` raises.
    """
    for field in PER_CHANNEL_FIELDS:
        depends_on = mapper.specs[field].depends_on
        assert "interferometer._rip_data" in depends_on, field
        assert "interferometer._rip_time" in depends_on, field


def test_old_format_channels_get_a_finite_error(mapper):
    """
    Before RIP_MULTI_MEASUREMENT_SHOT there is one node per channel and no spread to take. The
    error used to be an empty array, which left `data_error_upper` ragged and broke every
    consumer; it is now the channel's own pre-shot noise, as for CO2.
    """
    channels = mapper._get_rip_channel_names(OLD_FORMAT_SHOT)
    assert channels == ["Z", "P", "N"], "174742 is below 202680, so there is no T channel"
    signal_paths, _ = mapper._rip_signal_paths("Z", OLD_FORMAT_SHOT)
    assert len(signal_paths) == 1, "the old layout is a single node per channel"

    raw = _co2_raw_data(OLD_FORMAT_SHOT)
    raw.update(_rip_raw_data(mapper, OLD_FORMAT_SHOT, channels))
    composed = _compose(
        mapper,
        OLD_FORMAT_SHOT,
        raw,
        ["interferometer.channel.n_e_line.data", "interferometer.channel.n_e_line.error"],
    )
    data = composed["interferometer.channel.n_e_line.data"]
    error = composed["interferometer.channel.n_e_line.error"]
    assert len(error) == 7

    for channel in range(4, 7):
        stat, sys_err = error[channel][0], error[channel][1]
        assert len(stat) == len(data[channel]), "the error must cover every sample"
        assert len(sys_err) == len(data[channel])
        finite = np.asarray(stat)[np.isfinite(np.asarray(stat))]
        assert finite.size, "the statistical error must not be all inf"
        assert np.all(finite > 0.0), "a zero error would pin the fit to this chord"

    # data_error_upper is the sum of the two components and must stay rectangular per channel.
    upper = mapper.specs["interferometer.channel.n_e_line.data_error_upper"].compose(
        OLD_FORMAT_SHOT, raw
    )
    assert [len(row) for row in upper] == [len(row) for row in data]


# Calibration constants as ida_lite's D3D/synt_diags/RIP.py spells them, written out here so a
# change to either side of the port shows up as a failure.
IDA_LITE_PHASE_TO_DENSITY = 6.71e15  # m^-2 per degree, single pass
IDA_LITE_T_SCALE = 1.436
IDA_LITE_WAVELENGTH = 461.5e-6  # lam_laser = 461.5 um


def test_conversion_factor_matches_ida_lite(mapper):
    """
    The toroidal channel is the common calibration scaled by 1.436, not 1.436 on its own.

        ne_integ = ne_phase * 6.71e15
        if 'T' in channels:
            ne_integ[3] *= 1.436

    Returning 1.436 alone put the T channel at ~1e4 m^-2 instead of ~1e20, where the
    signal-threshold filter in IDA silently discarded it.
    """
    for channel in ["Z", "P", "N"]:
        assert mapper._get_rip_conversion_factor(channel) == pytest.approx(
            IDA_LITE_PHASE_TO_DENSITY * 2.0
        )
    assert mapper._get_rip_conversion_factor("T") == pytest.approx(
        IDA_LITE_PHASE_TO_DENSITY * IDA_LITE_T_SCALE * 2.0
    )


def test_rip_wavelength_matches_ida_lite(mapper):
    """Every RIP channel is written at the RIP laser wavelength; IDA tells the systems apart by it."""
    channels = mapper._get_rip_channel_names(NEW_FORMAT_SHOT)
    raw = _co2_raw_data(NEW_FORMAT_SHOT)
    raw.update(_rip_raw_data(mapper, NEW_FORMAT_SHOT, channels))

    wavelengths = mapper.specs["interferometer.channel.wavelength.value"].compose(
        NEW_FORMAT_SHOT, raw
    )
    assert [w[0] for w in wavelengths][4:] == [IDA_LITE_WAVELENGTH] * 4


def test_t_channel_lands_in_the_same_range_as_the_other_chords(mapper):
    """
    With the calibration fixed, a given phase gives the T channel a density of the same order as
    the radial channels, differing only by the 1.436 scale.
    """
    channels = mapper._get_rip_channel_names(NEW_FORMAT_SHOT)
    raw = _co2_raw_data(NEW_FORMAT_SHOT)
    # All four channels given the identical phase trace, so only the calibration differs.
    raw.update(_rip_raw_data(mapper, NEW_FORMAT_SHOT, channels, identical=True))

    data = mapper.specs["interferometer.channel.n_e_line.data"].compose(NEW_FORMAT_SHOT, raw)
    peaks = [np.max(np.asarray(data[i])) for i in range(4, 8)]
    assert peaks[0] == pytest.approx(peaks[1]) == pytest.approx(peaks[2])
    assert peaks[3] == pytest.approx(peaks[0] * IDA_LITE_T_SCALE, rel=1e-6)


def test_a_channel_starting_too_late_is_dropped(mapper):
    """
    The offset subtraction and the noise estimate both live on the samples before t = 0, so a
    channel with almost none of them is unusable. ida_lite raises on fewer than 100 (#204441).
    """
    channels = mapper._get_rip_channel_names(NEW_FORMAT_SHOT)
    raw = _co2_raw_data(NEW_FORMAT_SHOT)
    raw.update(_rip_raw_data(mapper, NEW_FORMAT_SHOT, channels))

    _, time_path = mapper._rip_signal_paths("P", NEW_FORMAT_SHOT)
    late = np.linspace(-1.0, 5000.0, N_TIME)  # a single sample before t = 0
    raw[Requirement(f"dim_of({time_path})", NEW_FORMAT_SHOT, "RPI").as_key()] = late

    assert mapper._available_rip_channels(NEW_FORMAT_SHOT, raw) == ["Z", "N", "T"]


def test_noise_estimate_follows_ida_lites_second_difference(mapper):
    """
    `_phase_noise` reproduces ida_lite's block-wise second-difference estimate.

    Checked against the formula evaluated here independently of the implementation.
    """
    rng = np.random.default_rng(7)
    phase = np.linspace(0.0, 500.0, 205) + rng.normal(0.0, 2.0, 205)

    noise = mapper._phase_noise(phase)
    assert len(noise) == len(phase)

    block = mapper.RIP_NOISE_BLOCK
    n_blocks = len(phase) // block
    expected = np.diff(phase[: n_blocks * block].reshape(n_blocks, block), n=2, axis=1).std(axis=1)
    np.testing.assert_allclose(noise[:block], expected[0])
    np.testing.assert_allclose(noise[block : 2 * block], expected[1])
    # the five samples past the last whole block carry the last block's value
    np.testing.assert_allclose(noise[n_blocks * block :], expected[-1])

    # The second difference of white noise has std sqrt(6) sigma, so this conservative estimate
    # sits well above the 2.0 the trace was built with.
    assert 2.0 < noise.mean() < 2.0 * np.sqrt(6) * 1.3


def test_a_miscalibrated_channel_is_switched_off(mapper):
    """
    A channel averaging under 1e18 m^-2 is not measuring the plasma, so its error is inf at every
    sample rather than a small number that would pin the fit to it.
    """
    channels = mapper._get_rip_channel_names(NEW_FORMAT_SHOT)
    raw = _co2_raw_data(NEW_FORMAT_SHOT)
    raw.update(_rip_raw_data(mapper, NEW_FORMAT_SHOT, channels))

    # Scale channel N down by 1e6, far under the threshold, leaving the others alone.
    signal_paths, _ = mapper._rip_signal_paths("N", NEW_FORMAT_SHOT)
    for path in signal_paths:
        key = Requirement(path, NEW_FORMAT_SHOT, "RPI").as_key()
        raw[key] = raw[key] * 1e-6

    error = mapper.specs["interferometer.channel.n_e_line.error"].compose(NEW_FORMAT_SHOT, raw)
    assert np.all(np.isinf(np.asarray(error[6][0]))), "channel N must carry no information"
    assert np.isfinite(np.asarray(error[4][0])).any(), "channel Z must be unaffected"
