"""Contract tests for the public API surface.

Every name re-exported from ``music`` is documented as callable with its
default arguments.  Several were not: ``stretches`` and ``trill`` raised
unconditionally, and ``localize_linear`` crashed on its own defaults.  The
sweep below fails if any exported function stops honouring its own
signature again.
"""

import inspect
import warnings

import numpy as np
import pytest

import music

#: Exports whose defaults touch the filesystem, an audio device, the network
#: or an external binary, and so cannot run unattended.
#:
#: `setup_hrtf` earned its place the expensive way. It has a default for
#: every argument, so the sweep below called it on six CI runners, each of
#: which quietly downloaded the KEMAR measurements from MIT. It passed --
#: it returns a path -- and only `hrir` failing on the runner that had not
#: got there yet made any of it visible. Anything added here that reaches
#: the network or the filesystem on its defaults belongs in this set.
SIDE_EFFECTING = {
    "write_audio",
    "read_audio",
    "write_wav_mono",
    "write_wav_stereo",
    "read_wav",
    "play_audio",
    "get_engine",
    "setup_engine",
    "make_test_song",
    # Runs espeak-ng and Praat on its defaults, or the eCantorix engine.
    "sing",
    "print_peal",
    # Downloads about 1.3 MB from MIT.
    "setup_hrtf",
    # Reads a dataset that is not shipped and may not be installed.
    "hrir",
}


def _callable_with_defaults(name):
    """Return the export ``name`` if it can be called with no arguments."""
    obj = getattr(music, name)
    if not callable(obj) or inspect.isclass(obj) or name in SIDE_EFFECTING:
        return None
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return None
    defaulted = 0
    for parameter in signature.parameters.values():
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if parameter.default is inspect.Parameter.empty:
            return None
        defaulted += 1
    # Variadic collectors such as horizontal_stack(*arrays) document no
    # defaults at all, so calling them with nothing is not a documented use.
    return obj if defaulted else None


ZERO_ARG_EXPORTS = sorted(
    name for name in music.__all__ if _callable_with_defaults(name)
)


def test_zero_arg_exports_are_discovered():
    """Guard the sweep itself: it must actually be exercising the API."""
    assert len(ZERO_ARG_EXPORTS) >= 25


@pytest.mark.parametrize("name", ZERO_ARG_EXPORTS)
def test_export_runs_with_its_documented_defaults(name):
    """Every exported function works when called the way its docs show."""
    result = _callable_with_defaults(name)()
    assert result is not None

    # A filter design returns the two coefficient arrays as a pair, and they
    # are of different lengths, so check the parts rather than the whole.
    parts = result if isinstance(result, tuple) else (result,)
    for part in parts:
        array = np.asarray(part)
        if array.dtype.kind == "f":
            assert array.size > 0, f"{name} returned an empty result"
            assert np.isfinite(array).all(), f"{name} returned NaN or infinity"


def test_every_exported_function_names_its_types():
    """The package says that it is typed, so to a caller's type checker a
    parameter or a result without a type is `Any`, which checks nothing."""
    untyped = {}
    for name in music.__all__:
        function = getattr(music, name)
        if inspect.isfunction(function):
            signature = inspect.signature(function)
            bare = [parameter.name
                    for parameter in signature.parameters.values()
                    if parameter.annotation is inspect.Parameter.empty]
            if signature.return_annotation is inspect.Signature.empty:
                bare.append("return")
            if bare:
                untyped[name] = bare
    assert not untyped


def test_every_export_resolves_to_a_function_not_a_module():
    """`music.core.filters` has submodules named after the functions it
    re-exports (adsr, fade, loud, reverb, stretches).  When the import cycle
    between filters and synths bound the module instead of the function,
    ``trill`` raised "'module' object is not callable" at runtime.
    """
    import types

    for name in music.__all__:
        obj = getattr(music, name)
        assert not isinstance(obj, types.ModuleType), (
            f"music.{name} is a module, not the {name} function"
        )

    from music.core.synths import notes

    assert not isinstance(notes.adsr, types.ModuleType)


def test_the_wavetables_named_in_the_signatures_are_reachable():
    """`note` documents `waveform_table=WAVEFORM_TRIANGULAR`, so that is
    the name a reader meets first. It used to live only in
    `music.utils`, which made the one family of names appearing in every
    synthesis signature the one family the flat API did not carry."""
    from music import utils

    for name in ("WAVEFORM_SINE", "WAVEFORM_TRIANGULAR",
                 "WAVEFORM_SQUARE", "WAVEFORM_SAWTOOTH", "WAVEFORMS"):
        assert name in music.__all__
        assert getattr(music, name) is getattr(utils, name)

    assert music.waveform_table is utils.waveform_table
    rendered = music.note(freq=440, duration=0.01,
                          waveform_table=music.WAVEFORM_SINE)
    assert rendered.shape[0] > 0


def test_trill_renders_audio():
    """Regression: trill() raised TypeError via the filters import cycle."""
    trill = music.trill(duration=0.2)
    assert trill.shape[0] > 0
    assert np.isfinite(trill).all()


def test_stretches_resamples_to_the_requested_durations():
    """Regression: stretches() raised AttributeError on abandoned scratch
    code, and rounding could index one sample past the fragment."""
    fragment = music.note(220, 1)
    durations = (1, 2, 0.5)
    out = music.stretches(fragment, durations=durations)
    assert abs(out.shape[0] - sum(durations) * 44100) <= len(durations)

    stereo = music.stretches(
        music.note_with_doppler(number_of_samples=44100), durations=durations
    )
    assert stereo.shape[0] == 2
    assert abs(stereo.shape[1] - sum(durations) * 44100) <= len(durations)


def test_louds_pads_the_envelope_to_the_signal():
    """Regression: louds() assigned the padded envelope to the wrong name
    and then raised a broadcasting ValueError."""
    signal = np.ones(44100 * 3)
    out = music.louds(
        durations=(1, 1), trans_devs=(-10, -20), alpha=(1, 1),
        sonic_vector=signal,
    )
    assert out.shape == signal.shape

    short = np.ones(4410)
    assert music.louds(
        durations=(1, 1), trans_devs=(-10, -20), alpha=(1, 1),
        sonic_vector=short,
    ).shape[0] >= short.shape[0]


def test_localize_linear_is_exported_and_works():
    """It used to crash on its own defaults, and was withheld from the
    public namespace while it was unimplemented."""
    assert "localize_linear" in music.__all__

    out = music.localize_linear()

    assert out.shape[0] == 2
    assert np.isfinite(out).all()


@pytest.mark.parametrize("length", [1, 2, 3, 5, 10, 441, 2205])
def test_adsr_envelope_matches_the_signal_length(length):
    """Regression: the sustain stage got a negative length when attack,
    decay and release together outlasted the sound, and single-sample
    stages produced NaN from a 0/0 in the transition builder."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = music.adsr(sonic_vector=np.ones(length))
    assert out.shape[0] == length
    assert np.isfinite(out).all()


@pytest.mark.parametrize(
    "stage",
    ["attack_ms", "decay_ms", "release_ms"],
)
def test_adsr_accepts_a_zero_length_stage(stage):
    """A zero stage used to divide by zero, and once guarded it made the
    envelope longer than requested because fade() reads 0 as 'unset'."""
    envelope = music.adsr(**{stage: 0})
    assert envelope.shape[0] == music.adsr().shape[0]
    assert np.isfinite(envelope).all()


class _SubArray(np.ndarray):
    """An ndarray subclass, of the kind a units or masked-array library
    hands back."""


@pytest.mark.parametrize(
    "name", ["adsr", "fade", "loud", "tremolo", "am", "reverb"],
)
def test_sonic_vector_accepts_any_array_like(name):
    """Regression: these routines detected a supplied sonic vector with
    ``type(x) in (np.ndarray, list)``, so a tuple or an ndarray subclass was
    silently discarded and the caller got a default-duration envelope back
    instead of their own audio.
    """
    function = getattr(music, name)
    samples = np.ones(4410)

    results = []
    for variant in (samples, list(samples), tuple(samples),
                    samples.view(_SubArray)):
        np.random.seed(0)  # reverb convolves with a noise tail
        results.append(np.asarray(function(sonic_vector=variant)))

    reference = results[0]
    assert reference.shape[-1] != len(music.adsr()), (
        f"{name} fell back to a default-length envelope"
    )
    for other in results[1:]:
        assert other.shape == reference.shape
        assert np.allclose(other, reference)


@pytest.mark.parametrize("name", ["adsr", "loud", "tremolo", "am"])
def test_absent_sonic_vector_still_yields_a_bare_envelope(name):
    """The historical scalar ``0`` sentinel must keep meaning "not supplied",
    alongside None and the parameter being omitted entirely."""
    function = getattr(music, name)
    omitted = np.asarray(function())
    assert np.asarray(function(sonic_vector=0)).shape == omitted.shape
    assert np.asarray(function(sonic_vector=None)).shape == omitted.shape


# --------------------------------------------------------------------------
# Non-default branches
# --------------------------------------------------------------------------

# The sweep above calls each export with its documented defaults, which left
# whole branches untested: the mono path of a function that defaults to
# stereo, and the alternative of a `method` parameter. Each of the cases
# below was broken.

@pytest.mark.parametrize("stereo", [True, False])
def test_note_with_vibrato_seq_localization_renders_both_channel_modes(
        stereo):
    """Regression: the mono branch raised AttributeError, having assigned a
    per-segment value over the accumulator it then appended to. Two further
    faults sat behind it -- the `durations` parameter clobbered by a local,
    and `extend` where the stereo branch appends."""
    out = music.note_with_vibrato_seq_localization(stereo=stereo)
    assert out.ndim == (2 if stereo else 1)
    assert np.isfinite(out).all()
    assert out.size > 0


@pytest.mark.parametrize("method", ["ifft", "brute"])
def test_localize2_supports_both_documented_methods(method):
    """Regression: 'brute' computed its buffer size as a float and np.zeros
    refused it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = music.localize2(method=method)
    assert out.shape[0] == 2
    assert np.isfinite(out).all()


def test_localize2_rejects_an_unknown_method():
    with pytest.raises(ValueError, match="only methods implemented"):
        music.localize2(method="telepathy")


@pytest.mark.parametrize("stereo", [True, False])
def test_note_with_doppler_renders_both_channel_modes(stereo):
    out = music.note_with_doppler(stereo=stereo, number_of_samples=2000)
    assert out.ndim == (2 if stereo else 1)
    assert np.isfinite(out).all()


def test_noise_accepts_a_numeric_gain_per_octave():
    """The docstring documents noise_type=3.5 as 3.5 dB per octave."""
    np.random.seed(0)
    out = music.noise(3.5, duration=0.5)
    assert out.size > 0
    assert np.isfinite(out).all()


def test_the_flat_namespace_holds_only_the_api_and_the_submodules():
    """Nothing reaches `music.` except what `__all__` names, or a submodule.

    `typing.Any`, `typing.TYPE_CHECKING` and
    `importlib.metadata.PackageNotFoundError` were all imported unaliased
    into `music/__init__.py` and so were reachable as `music.Any`,
    `music.TYPE_CHECKING` and `music.PackageNotFoundError` -- three names
    the package neither documents nor owns, in an API it describes as
    curated. They are private aliases now.

    The submodules are a different thing: `music.core.io` is how a caller
    reaches the writers, and one docstring example uses exactly that. They
    stay reachable, and this asserts they are the only exception.
    """
    import importlib
    import pkgutil

    submodules = {name for _finder, name, _pkg
                  in pkgutil.iter_modules(music.__path__)}
    public = {name for name in dir(music) if not name.startswith('_')}
    unexpected = public - set(music.__all__) - submodules

    assert not unexpected, (
        f'{sorted(unexpected)} reach the `music` namespace without being in '
        f'__all__ and without being submodules. Import them under a private '
        f'alias, or export them deliberately.')

    # And every export really exists, so __all__ cannot rot the other way.
    missing = [name for name in music.__all__ if not hasattr(music, name)]
    assert not missing, f'__all__ names {missing}, which do not exist'
    assert importlib.import_module('music.core') is music.core


def _autosummary_entries():
    """The names docs/api.rst actually lists, not words in its prose.

    A substring search over the file would count `scale` as documented
    because the word "Scales" heads a section, so the entries are parsed.
    """
    import pathlib
    import re

    reference = pathlib.Path(music.__file__).parent.parent / "docs" / "api.rst"
    if not reference.is_file():   # pragma: no cover - a source checkout only
        return None

    entries, in_summary = [], False
    for line in reference.read_text().splitlines():
        if line.strip().startswith(".. autosummary::"):
            in_summary = True
            continue
        if not in_summary:
            continue
        if line.strip().startswith(":") or not line.strip():
            continue
        if re.fullmatch(r"\s{3}[A-Za-z_][A-Za-z0-9_]*", line):
            entries.append(line.strip())
        else:
            in_summary = False
    return entries


def test_every_export_appears_in_the_published_api_reference():
    """A routine nobody can find in the docs is undocumented in practice.

    `docs/api.rst` is a hand-written `autosummary` listing, and Sphinx does
    not complain about an export it was never told to include: the docs
    build clean under `-W` while four modules' worth of routines are
    missing from the reference at <https://ttm.github.io/music/>. That is
    the same silent staleness `tools/assessment_figures.py` exists to stop,
    so this is the check for it.
    """
    listed = _autosummary_entries()
    if listed is None:            # pragma: no cover - a source checkout only
        pytest.skip("docs/api.rst is missing")

    # `__version__` is a string. The tables were named in prose rather than
    # given pages of their own, so a reader who followed `scale`'s "one of
    # SCALES" found no list of the scales; they are listed like the rest.
    undocumented = [name for name in music.__all__
                    if name != "__version__" and name not in listed]

    assert not undocumented, (
        f"{undocumented} are exported but absent from docs/api.rst, so they "
        f"do not appear in the published reference. Add them to the section "
        f"they belong in.")


def test_the_api_reference_lists_nothing_the_package_does_not_export():
    """And the other way, so a removed export takes its page with it."""
    entries = _autosummary_entries()
    if entries is None:           # pragma: no cover - a source checkout only
        pytest.skip("docs/api.rst is missing")
    assert entries, "no autosummary entries found; has api.rst changed shape?"
    stale = sorted({name for name in entries} - set(music.__all__))
    assert not stale, (
        f"docs/api.rst lists {stale}, which the package does not export; "
        f"Sphinx will fail to document them or will document nothing.")


def test_no_export_reaches_the_network_on_its_own_defaults():
    """The sweep above must stay unattended, and this is what proves it.

    `setup_hrtf` has a default for every argument, so it was swept, and
    six CI runners downloaded the KEMAR measurements before anyone noticed
    -- the call succeeds, so only a *different* test failing made it
    visible. `conftest.py` refuses any non-local URL for the whole suite
    now; this asserts the refusal is in force here, where the sweep runs.
    """
    import urllib.request

    with pytest.raises(AssertionError, match="does not use the network"):
        urllib.request.urlopen("https://example.invalid/")


def test_the_side_effecting_set_names_things_that_exist():
    """A stale exclusion silently stops testing an export."""
    unknown = sorted(name for name in SIDE_EFFECTING
                     if name not in music.__all__)
    assert not unknown, (
        f"{unknown} are excluded from the zero-argument sweep but are not "
        f"exported; the exclusion no longer excludes anything")


def test_nothing_binds_urlopen_at_import_time():
    """The network guard patches an attribute, so this must stay true.

    `conftest.py` refuses network access by replacing
    `urllib.request.urlopen`. A module that did
    `from urllib.request import urlopen` would hold the real function and
    the guard would not see it -- silently, and only when something
    downloaded. Every caller in this repository goes through the attribute,
    and this is what says so.
    """
    import ast
    import pathlib

    root = pathlib.Path(music.__file__).parent.parent
    offenders = []
    for path in list((root / "music").rglob("*.py")) + \
            list((root / "tools").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and \
                    (node.module or "").startswith("urllib"):
                offenders.append(f"{path.relative_to(root)}: "
                                 f"{[a.name for a in node.names]}")

    assert not offenders, (
        f"{offenders} import from urllib directly, which the network guard "
        f"in conftest.py cannot see. Use `import urllib.request` and call "
        f"`urllib.request.urlopen`.")
