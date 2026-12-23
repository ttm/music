"""Reading head-related impulse responses out of the KEMAR measurements.

The measurements are Gardner and Martin's, made on a KEMAR mannequin at
MIT. The package does not ship them, so most of these build a synthetic
dataset in the same layout: that covers the reading, the two azimuth
conventions and the nearest-angle search without a download, and it is
what runs in CI.

The ones that need the real measurements are marked, and skip when they
are absent -- the same arrangement as the tests that sing. They are the
ones that check the claim the whole feature exists for: that a source in
front and one behind no longer reach the ears identically.

References
----------
.. [1] Gardner, W. G., and Martin, K. D. "HRTF measurements of a KEMAR
       dummy-head microphone." MIT Media Lab TR #280 (1994).
"""

import math

import numpy as np
import pytest

import music
from music import hrtf

#: How many azimuths MIT measured at each elevation. They thin towards the
#: pole, from 72 at the horizon to one at the top, and the spacing is not
#: a clean divisor of 360 at every elevation -- there are 56 at -40, not
#: the 60 that a uniform six-degree step would give -- so this is the
#: measured count rather than an arithmetic model of it.
MEASURED = {-40: 56, -30: 60, -20: 72, -10: 72, 0: 72, 10: 72, 20: 72,
            30: 60, 40: 56, 50: 45, 60: 36, 70: 24, 80: 12, 90: 1}

#: A step per elevation for the synthetic dataset below. It only has to
#: be a plausible grid, not MIT's exact one.
GRID = {-40: 6, -30: 6, -20: 5, -10: 5, 0: 5, 10: 5, 20: 5, 30: 6,
        40: 6, 50: 8, 60: 10, 70: 15, 80: 30, 90: 360}


def _write_dataset(root, elevations=hrtf.ELEVATIONS, length=512):
    """A dataset in MIT's layout, with a recognisable response per file.

    Each response is a single impulse whose position encodes the angle it
    was written for, so a test can tell which file was read rather than
    only that some file was.
    """
    for elevation in elevations:
        directory = root / "full" / f"elev{elevation}"
        directory.mkdir(parents=True)
        step = GRID[elevation]
        for mit in range(0, 360, step):
            for ear, offset in (("L", 0), ("R", 1)):
                samples = np.zeros(length, dtype=">i2")
                samples[(mit // 5 + offset) % length] = 2 ** 14
                path = directory / f"{ear}{elevation}e{mit:03d}a.dat"
                path.write_bytes(samples.tobytes())
    return root


@pytest.fixture
def dataset(tmp_path):
    return _write_dataset(tmp_path / "kemar")


# --------------------------------------------------------------------------
# The two conventions
# --------------------------------------------------------------------------

@pytest.mark.parametrize("package_azimuth, mit_azimuth", [
    (0, 90),      # this package: 0 is to the right. MIT: 90 is.
    (90, 0),      # straight ahead
    (180, 270),   # to the left
    (270, 180),   # behind
])
def test_the_two_azimuth_conventions_convert_both_ways(
        package_azimuth, mit_azimuth):
    """MIT measures from the front, clockwise; this package from the ear
    axis, counter-clockwise. Forgetting it puts every source on the wrong
    side, so the conversion is checked at the four cardinal directions."""
    assert hrtf._to_mit(package_azimuth) == mit_azimuth
    assert hrtf._from_mit(mit_azimuth) == package_azimuth
    assert hrtf._from_mit(hrtf._to_mit(package_azimuth)) == package_azimuth


def test_the_conversion_is_its_own_inverse():
    for azimuth in range(0, 360, 7):
        assert hrtf._from_mit(hrtf._to_mit(azimuth)) == azimuth


# --------------------------------------------------------------------------
# Finding the nearest measurement
# --------------------------------------------------------------------------

@pytest.mark.parametrize("asked, expected", [
    (0, 0), (4, 0), (12, 10), (-14, -10), (88, 90), (-40, -40),
    # Exactly halfway goes to the lower elevation, above and below.
    (5, 0), (-5, -10), (85, 80), (-35, -40),
])
def test_an_elevation_is_rounded_to_one_that_was_measured(asked, expected):
    assert hrtf._nearest_elevation(asked) == expected


@pytest.mark.parametrize("elevation", [-46, 96, 200, -90])
def test_an_elevation_outside_the_measured_range_is_refused(elevation):
    with pytest.raises(ValueError, match="outside the measured elevations"):
        hrtf._nearest_elevation(elevation)


def test_an_azimuth_is_rounded_to_the_nearest_measured_one(dataset):
    """And around the wrap, where 358 degrees is nearer 0 than 355.

    Taking the nearest by plain subtraction sends anything just below a
    full turn to the other end of the circle.
    """
    # Straight ahead is MIT's zero, and comes back as itself.
    _, at_zero, _, _ = music.hrir(0, 90, directory=dataset)
    assert at_zero == 90

    # Two degrees short of a full turn from it. In MIT's convention that
    # is 358, whose nearest measurement is 0 -- two degrees away -- and
    # not 355, which is three. Subtracting without wrapping picks 355,
    # and this comes back as 95 instead of 90.
    _, wrapped, _, _ = music.hrir(0, 90 - 358, directory=dataset)
    assert wrapped == 90
    assert wrapped != 95


def test_the_direction_actually_measured_comes_back(dataset):
    """A caller must be able to tell what they got, not what they asked."""
    elevation, azimuth, _, _ = music.hrir(33, 47, directory=dataset)
    assert elevation == 30
    assert azimuth in music.available_azimuths(30, directory=dataset)


def test_the_azimuths_available_are_reported_in_this_package_s_convention(
        dataset):
    azimuths = music.available_azimuths(0, directory=dataset)
    assert len(azimuths) == 72
    assert list(azimuths) == sorted(azimuths)
    assert all(0 <= azimuth < 360 for azimuth in azimuths)
    # Every one of them can be asked for and comes back unchanged.
    for azimuth in azimuths[::12]:
        _, got, _, _ = music.hrir(0, azimuth, directory=dataset)
        assert got == azimuth


def test_an_elevation_that_was_not_measured_is_refused(dataset):
    with pytest.raises(ValueError, match="not a measured elevation"):
        music.available_azimuths(15, directory=dataset)


# --------------------------------------------------------------------------
# Reading the files
# --------------------------------------------------------------------------

def test_the_responses_are_read_as_the_big_endian_they_are(dataset):
    """Read the other way round they are noise that clips.

    The files are 16-bit, most significant byte first. Byte order is the
    kind of thing that produces a plausible-looking array rather than an
    error, so this asserts the shape of what a correct read gives: one
    impulse, at the amplitude it was written with.
    """
    _, _, left, right = music.hrir(0, 90, directory=dataset)

    assert left.shape == right.shape == (512,)
    assert left.dtype == np.float64
    assert np.count_nonzero(left) == 1
    assert left.max() == pytest.approx(2 ** 14 / 2 ** 15)
    assert np.abs(left).max() <= 1.0


def test_the_two_ears_get_different_files(dataset):
    """L and R, which is the whole point of a pair."""
    _, _, left, right = music.hrir(0, 45, directory=dataset)
    assert not np.array_equal(left, right)
    assert int(np.argmax(right)) == int(np.argmax(left)) + 1


def test_a_missing_dataset_says_how_to_get_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="setup_hrtf"):
        music.hrir(0, 90, directory=tmp_path / "nothing")


def test_a_half_finished_dataset_is_not_taken_for_a_whole_one(tmp_path):
    """An interrupted download leaves some elevations, not none."""
    partial = _write_dataset(tmp_path / "partial", elevations=(0, 10))
    assert not hrtf.is_dataset(partial)
    assert hrtf.is_dataset(_write_dataset(tmp_path / "whole"))


def test_where_the_measurements_go_can_be_overridden(tmp_path, monkeypatch):
    monkeypatch.setenv(hrtf.ENV_VAR, str(tmp_path))
    assert music.hrtf_dir() == tmp_path
    monkeypatch.delenv(hrtf.ENV_VAR)
    assert music.hrtf_dir() == music.utils.cache_root() / "music" / "kemar"


# --------------------------------------------------------------------------
# Fetching them
# --------------------------------------------------------------------------

def test_setup_returns_the_directory_it_already_has(dataset):
    """Fetching twice does not fetch twice."""
    assert hrtf.setup_hrtf(directory=dataset) == dataset


def test_setup_unpacks_an_archive_into_place(tmp_path, dataset):
    """The whole path, from an archive to a dataset, without the network."""
    import subprocess
    import tarfile

    archive = tmp_path / "full.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(dataset / "full", arcname="full")
    subprocess.run(("gzip", "-f", str(archive)), check=True)

    target = tmp_path / "target"
    result = hrtf.setup_hrtf(directory=target,
                             url=(tmp_path / "full.tar.gz").as_uri())

    assert result == target
    assert hrtf.is_dataset(target)
    _, _, left, _ = music.hrir(0, 90, directory=target)
    assert np.count_nonzero(left) == 1


def test_an_archive_of_the_wrong_shape_is_refused(tmp_path):
    """And leaves nothing behind that would look like a dataset."""
    import tarfile

    stray = tmp_path / "stray.txt"
    stray.write_text("not impulse responses")
    archive = tmp_path / "wrong.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(stray, arcname="stray.txt")

    target = tmp_path / "target"
    with pytest.raises(OSError, match="expected layout"):
        hrtf.setup_hrtf(directory=target, url=archive.as_uri())
    assert not hrtf.is_dataset(target)


def test_setup_says_so_when_gzip_is_missing(tmp_path, monkeypatch):
    """The archive is in the compress format, which tarfile does not read."""
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="gzip is needed"):
        hrtf.setup_hrtf(directory=tmp_path / "target")


# --------------------------------------------------------------------------
# The measurements themselves, when they are here
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# At the rate in use, which need not be the one they were measured at
# --------------------------------------------------------------------------

def _write_response(root, left, right, elevation=0, mit=0):
    """One direction's responses, in the files `hrir` reads them from."""
    for ear, response in (("L", left), ("R", right)):
        path = (root / "full" / f"elev{elevation}"
                / f"{ear}{elevation}e{mit:03d}a.dat")
        path.write_bytes(np.round(response * 2 ** 15).astype(">i2").tobytes())


def _a_response(seed):
    """Noise that sets in after a millisecond and dies away, on the grid
    of 16-bit samples: broadband, as a measured response is."""
    noise = np.random.default_rng(seed).uniform(-1, 1, 512)
    noise *= np.exp(-np.arange(512) / 40)
    noise = np.concatenate([np.zeros(44), noise[:-44]])
    return np.round(0.9 * noise * 2 ** 15) / 2 ** 15


def test_at_44100_hz_a_response_is_the_measurement_as_it_is(dataset):
    left, right = _a_response(1), _a_response(2)
    _write_response(dataset, left, right)
    for given in ({}, {"sample_rate": 44100}):
        _, _, read_left, read_right = music.hrir(
            0, 90, directory=dataset, **given)
        assert np.array_equal(read_left, left)
        assert np.array_equal(read_right, right)


@pytest.mark.parametrize("rate, length", [
    (22050, 256), (48000, 558), (96000, 1115)])
def test_at_another_rate_a_response_is_the_equation_its_notes_give(
        dataset, rate, length):
    """h'_k = b/r sum_n h_n w(x) sinc(x), x = b (k/r - n/44100), written
    out here term by term: b the lower rate, w Kaiser's window."""
    left, right = _a_response(1), _a_response(2)
    _write_response(dataset, left, right)
    band = min(rate, 44100)

    def term(k, n):
        x = band * (k / rate - n / 44100)
        if abs(x) >= 24:
            return 0.0
        window = np.i0(8 * math.sqrt(1 - (x / 24) ** 2)) / np.i0(8)
        return window * (math.sin(math.pi * x) / (math.pi * x) if x else 1)

    _, _, *found = music.hrir(0, 90, directory=dataset, sample_rate=rate)
    for response, measured in zip(found, (left, right)):
        assert response.shape == (length,)
        for k in (0, 1, 30, 47, 48, 100, length // 2, length - 1):
            assert response[k] == pytest.approx(
                band / rate * sum(measured[n] * term(k, n)
                                  for n in range(512)), abs=1e-12)


@pytest.mark.parametrize("rate", [22050, 48000, 96000])
def test_at_another_rate_a_response_is_the_same_filter(dataset, rate):
    """Gain and phase, at frequencies both rates hold: what a rate may
    not change, and what 44.1 kHz's samples taken as another rate's do."""
    measured = _a_response(3)
    _write_response(dataset, measured, measured)
    freqs = np.linspace(100, 0.9 * min(rate, 44100) / 2, 200)

    def filtering(response, at):
        return np.exp(-2j * np.pi * np.outer(
            freqs, np.arange(len(response))) / at) @ response

    _, _, response, _ = music.hrir(0, 90, directory=dataset,
                                   sample_rate=rate)
    wanted = filtering(measured, 44100)
    largest = np.abs(wanted).max()
    assert np.abs(filtering(response, rate) - wanted).max() < 0.005 * largest
    assert np.abs(filtering(measured, rate) - wanted).max() > 0.5 * largest


@pytest.mark.parametrize("rate", [22050, 48000, 96000])
def test_a_click_reaches_each_ear_when_it_did_at_the_rate_measured(
        dataset, rate):
    """The synthetic responses of the left are clicks at samples 54 and 55
    of 44.1 kHz. Under another default rate the two ears hear them at
    those times still, in seconds, with nothing said of the rate."""
    click = np.zeros(8)
    click[0] = 1
    with music.set_sample_rate(rate):
        _, _, left, right = music.hrir(0, 180, directory=dataset)
        heard = music.localize_hrtf(click, left, right)
    energy = heard ** 2
    arrivals = energy @ np.arange(heard.shape[1]) / energy.sum(axis=1) / rate
    np.testing.assert_allclose(arrivals, np.array([54, 55]) / 44100,
                               atol=1e-6)


@pytest.mark.parametrize("rate", [0, -44100, 48000.0, True, "48000"])
def test_a_rate_that_is_no_whole_number_of_samples_is_refused(dataset, rate):
    with pytest.raises(ValueError, match="^sample_rate must be a positive "
                       f"whole number of samples per second; got {rate!r}$"):
        music.hrir(0, 90, directory=dataset, sample_rate=rate)


def test_a_rate_of_one_sample_a_second_is_a_rate(dataset):
    """The least there is: 512 samples at 44.1 kHz are part of one."""
    _, _, left, right = music.hrir(0, 90, directory=dataset, sample_rate=1)
    assert left.shape == right.shape == (1,)
    assert np.isfinite([left, right]).all()


real = pytest.mark.skipif(
    not hrtf.is_dataset(hrtf.hrtf_dir()),
    reason="the KEMAR measurements are not installed; run music.setup_hrtf()")


@real
def test_a_source_in_front_and_one_behind_no_longer_sound_the_same():
    """The gap this feature exists to close.

    `localize` measures azimuth from the ear axis and so cannot tell them
    apart: ahead and behind give identical channels, and a test in
    test_hrtf.py asserts that it still does. A measured response does not
    have that symmetry, because an ear does not.
    """
    _, _, front_left, front_right = music.hrir(0, 90)
    _, _, back_left, back_right = music.hrir(0, 270)

    assert not np.array_equal(front_left, back_left)
    assert not np.array_equal(front_right, back_right)
    # The figure ASSESSMENT.md gives, and the next test's.
    assert np.abs(front_left - back_left).max() == pytest.approx(
        0.37, abs=0.005)


@real
def test_elevation_changes_the_response():
    """The other cue the geometric routines do not carry."""
    _, _, horizon, _ = music.hrir(0, 90)
    _, _, above, _ = music.hrir(40, 90)
    assert np.abs(horizon - above).max() == pytest.approx(0.54, abs=0.005)


@real
def test_a_source_to_the_right_is_louder_in_the_right_ear():
    """The convention check that matters: which side is which.

    This package puts azimuth 0 to the right. If the conversion into MIT's
    convention were wrong, this is what would show it.
    """
    _, _, left, right = music.hrir(0, 0)
    assert np.sqrt(np.mean(right ** 2)) > 2 * np.sqrt(np.mean(left ** 2))

    _, _, left, right = music.hrir(0, 180)
    assert np.sqrt(np.mean(left ** 2)) > 2 * np.sqrt(np.mean(right ** 2))


@real
def test_the_measurements_are_the_grid_the_documentation_describes():
    for elevation in music.ELEVATIONS:
        azimuths = music.available_azimuths(elevation)
        assert len(azimuths) == MEASURED[elevation]
        assert len(set(azimuths)) == len(azimuths)
    _, _, left, _ = music.hrir(0, 90)
    assert left.shape == (512,)


@real
def test_a_measured_response_places_a_sound_through_localize_hrtf():
    """The two halves together: a direction, and a sound put in it."""
    tone = music.note(freq=440, duration=0.1)
    _, _, left, right = music.hrir(elevation=0, azimuth=0)

    placed = music.localize_hrtf(tone, left, right)

    assert placed.shape == (2, len(tone) + 511)
    assert np.isfinite(placed).all()
    # Placed to the right, so the right channel carries more of it.
    assert np.sqrt(np.mean(placed[1] ** 2)) > np.sqrt(np.mean(placed[0] ** 2))


@real
@pytest.mark.parametrize("rate", [48000, 96000])
def test_a_measured_source_stays_where_it_is_at_another_rate(rate):
    """From the right, a click is heard by the left ear 0.73 ms after the
    right one, whatever the rate. The samples of 44.1 kHz, taken as they
    are, made that 0.67 ms at 48 kHz and 0.33 at 96."""
    click = np.zeros(8)
    click[0] = 1
    _, _, left, right = music.hrir(0, 0, sample_rate=rate)
    heard = np.abs(music.localize_hrtf(click, left, right))
    late = (heard[0].argmax() - heard[1].argmax()) / rate
    assert late == pytest.approx(32 / 44100, abs=1 / rate)


@real
def test_every_measured_response_is_the_same_filter_at_48_khz():
    """The bound `hrir`'s notes give, on what was measured."""
    freqs = np.linspace(100, 0.9 * 22050, 100)
    at = {rate: np.exp(-2j * np.pi * np.outer(freqs, np.arange(length)) / rate)
          for rate, length in ((44100, 512), (48000, 558))}
    for elevation in music.ELEVATIONS:
        for azimuth in music.available_azimuths(elevation)[::8]:
            for measured, response in zip(
                    music.hrir(elevation, azimuth, sample_rate=44100)[2:],
                    music.hrir(elevation, azimuth, sample_rate=48000)[2:]):
                wanted = at[44100] @ measured
                off = np.abs(at[48000] @ response - wanted).max()
                assert off < 0.005 * np.abs(wanted).max()


def test_a_download_that_is_not_an_archive_is_reported_as_that(tmp_path):
    """gzip's own complaint, rather than a traceback from tarfile."""
    not_an_archive = tmp_path / "notes.txt"
    not_an_archive.write_text("this is not a compressed tar")

    with pytest.raises(OSError, match="could not decompress"):
        hrtf.setup_hrtf(directory=tmp_path / "target",
                        url=not_an_archive.as_uri())


def test_fetching_over_a_half_finished_directory_replaces_it(tmp_path,
                                                             dataset):
    """An interrupted fetch leaves some elevations; the next one clears them.

    Unpacking into a directory that already holds part of a dataset would
    otherwise leave whichever files the new archive did not overwrite, and
    a mixture of two datasets is worse than either.
    """
    import subprocess
    import tarfile

    archive = tmp_path / "full.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(dataset / "full", arcname="full")
    subprocess.run(("gzip", "-f", str(archive)), check=True)

    target = _write_dataset(tmp_path / "target", elevations=(0, 10))
    stray = target / "full" / "elev0" / "leftover.dat"
    stray.write_bytes(b"\x00\x00")
    assert not hrtf.is_dataset(target)

    hrtf.setup_hrtf(directory=target, url=(tmp_path / "full.tar.gz").as_uri())

    assert hrtf.is_dataset(target)
    assert not stray.exists()
