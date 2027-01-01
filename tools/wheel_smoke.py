"""Isolated child process for check_wheel.py; no checkout imports allowed."""
from __future__ import annotations

import argparse
import contextlib
from importlib import metadata
import importlib.util
import io
import os
from pathlib import Path
import re
import sys
import wave

#: What the README's first block, the first code PyPI shows, writes:
#: thirteen notes of a quarter second, mono, at the default 44.1 kHz.
#: Change these with that block.
QUICKSTART_WAV = 'scale.wav'
QUICKSTART_NOTES = 13
QUICKSTART_SECONDS = QUICKSTART_NOTES * 0.25

#: The commands ``[project.scripts]`` in pyproject.toml declares, which a
#: test holds this to.
COMMANDS = [('music', 'music.__main__:main'),
            ('music-mcp', 'music.mcp:main'),
            ('music-sonify', 'music.sonify:main')]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _check_origins(target: Path) -> None:
    for name, module in list(sys.modules.items()):
        if name == 'music' or name.startswith('music.'):
            location = getattr(module, '__file__', None)
            inside = (bool(location)
                      and Path(location).resolve().is_relative_to(target))
            _require(inside,
                     f'{name} came from outside the wheel: {location}')


def _run_the_quickstart(metadata_path: Path) -> None:
    """Run the quickstart as a newcomer would, and check what it wrote.

    The block is read from the installed metadata, whose description is
    the README PyPI shows for this release, and runs in an empty folder
    with no audio device or optional extra. The standard library, not
    the library that wrote it, reads the WAV back.
    """
    import numpy as np

    blocks = re.findall(r'```python\n(.*?)```',
                        metadata_path.read_text(encoding='utf-8'), re.S)
    _require(bool(blocks), 'the wheel description has no Python quickstart')
    folder = Path('quickstart').resolve()
    folder.mkdir()
    previous = Path.cwd()
    os.chdir(folder)
    try:
        exec(compile(blocks[0], 'the quickstart PyPI shows', 'exec'), {})
    finally:
        os.chdir(previous)
    written = sorted(path.name for path in folder.iterdir())
    _require(written == [QUICKSTART_WAV],
             f'the quickstart wrote {written}, not {QUICKSTART_WAV}')
    with wave.open(str(folder / QUICKSTART_WAV)) as reader:
        layout = (reader.getnchannels(), reader.getsampwidth(),
                  reader.getframerate())
        frames = reader.readframes(reader.getnframes())
    _require(layout == (1, 2, 44100),
             f'{QUICKSTART_WAV} is not mono 16-bit at 44.1 kHz: {layout}')
    samples = np.frombuffer(frames, dtype='<i2') / 32768
    seconds = samples.size / 44100
    _require(abs(seconds - QUICKSTART_SECONDS) < 0.01 * QUICKSTART_SECONDS,
             f'{QUICKSTART_WAV} lasts {seconds:.3f} s, '
             f'not about {QUICKSTART_SECONDS} s')
    notes = samples[:samples.size - samples.size % QUICKSTART_NOTES]
    loudness = np.sqrt(np.mean(
        notes.reshape(QUICKSTART_NOTES, -1) ** 2, axis=1))
    _require(loudness.min() > 0.01,
             f'{QUICKSTART_WAV} has a silent note: '
             f'RMS {loudness.min():.2g}')


def _run_the_command(distribution: metadata.Distribution,
                     version: str) -> None:
    """Run the command the wheel declares, as an installer would.

    The tests import the server from the checkout, so a wheel whose entry
    point named nothing, or that declared none, would pass every one of
    them. ``--version`` answers without the ``mcp`` extra, which this
    check does not install.
    """
    commands = [entry for entry in distribution.entry_points
                if entry.group == 'console_scripts']
    declared = [(entry.name, entry.value) for entry in commands]
    _require(declared == COMMANDS,
             f'the wheel declares the commands {declared}, not {COMMANDS}')
    named = {entry.name: entry for entry in commands}
    # The MCP Registry's clients start the server by the second.
    for name, before in (('music-mcp', []), ('music', ['mcp'])):
        answer = io.StringIO()
        with contextlib.redirect_stdout(answer):
            try:
                named[name].load()([*before, '--version'])
            except SystemExit as stop:
                _require(stop.code in (0, None),
                         f'{name} --version exited with {stop.code}')
        _require(answer.getvalue().strip() == f'music-mcp {version}',
                 f'{name} --version said {answer.getvalue()!r}')


def _check_sound_files(distribution: metadata.Distribution) -> None:
    """Run ``music check`` on a folder, as an experiment's tests would.

    The suite runs on Linux alone, and the command reads a folder, matches
    names and prints to a console, which systems do differently.
    """
    import music
    import numpy as np

    command, = distribution.entry_points.select(
        group='console_scripts', name='music')
    folder = Path('stimuli')
    folder.mkdir()
    (folder / 'asked.csv').write_text(
        'file,seconds,tone_left_hz,tone_right_hz\n*.wav,2,200,210\n',
        encoding='utf-8')
    t = np.arange(2 * 44100) / 44100
    ears = np.array([0.1 * np.sin(2 * np.pi * hertz * t)
                     for hertz in (200, 210)])
    expected = []
    for name, sound, status, says in (
            ('Right.WAV', ears, 0, 'as asked'),
            ('swapped.wav', ears[::-1], 1,
             'NOT AS ASKED: the ears are swapped;')):
        music.write_wav_stereo(sound, str(folder / name), sample_rate=44100,
                               normalize=False)
        expected.append(f'{name}: {says}')
        answer, code = io.StringIO(), None
        with contextlib.redirect_stdout(answer):
            try:
                command.load()(['check', str(folder), '--report',
                                'report.csv'])
            except SystemExit as stop:
                code = stop.code
        _require(code == status, f'music check exited with {code}, not '
                                 f'{status}: {answer.getvalue()}')
        for line in expected:
            _require(line in answer.getvalue(),
                     f'music check did not say {line!r}: {answer.getvalue()}')
    rows = Path('report.csv').read_text(encoding='utf-8').splitlines()
    _require(len(rows) == 3, f'the report has {len(rows)} lines, not 3')


def smoke(target: Path, version: str) -> None:
    """Check artifact provenance before exercising representative behavior."""
    target = target.resolve()
    package = target / 'music'
    _require((package / '__init__.py').is_file(),
             f'the installed wheel has no music package in {target}')
    checkout = Path(__file__).resolve().parent.parent
    sys.path[:] = [str(target)] + [
        entry for entry in sys.path
        if entry and Path(entry).resolve() not in
        (target, checkout, checkout / 'tools')]
    spec = importlib.util.find_spec('music')
    _require(spec is not None and spec.origin is not None
             and Path(spec.origin).resolve().is_relative_to(package),
             f'music does not resolve to the installed wheel: {spec}')
    distribution = metadata.distribution('music')
    metadata_files = [item for item in distribution.files or ()
                      if str(item).endswith('.dist-info/METADATA')]
    _require(len(metadata_files) == 1,
             'installed music distribution has no unique METADATA file')
    metadata_path = Path(distribution.locate_file(metadata_files[0])).resolve()
    _require(metadata_path.is_relative_to(target) and metadata_path.is_file(),
             f'music metadata came from outside the wheel: {metadata_path}')
    _require(distribution.version == version,
             f'installed version {distribution.version} != wheel {version}')
    _require((package / 'py.typed').is_file(),
             'the installed wheel is missing music/py.typed')

    import music
    import numpy as np
    import soundfile as sf

    _check_origins(target)
    _require(music.__version__ == version,
             f'imported version {music.__version__} != wheel {version}')
    _run_the_quickstart(metadata_path)
    _run_the_command(distribution, version)
    _check_sound_files(distribution)
    np.testing.assert_allclose(
        music.normalize_stereo([[0, 1], [1, 2]], remove_bias=False),
        [[-1, 0], [0, 1]], rtol=0, atol=1e-15)

    for sample_rate in (8000, 48000):
        tone = np.tile([-1.0, 1.0], sample_rate * 3 // 4)
        for stereo in (False, True):
            signal = np.vstack((tone, tone * 0.25)) if stereo else tone
            for extension in ('wav', 'flac'):
                path = Path(f'fade-{sample_rate}-{stereo}.{extension}')
                music.write_audio(signal, str(path), sample_rate=sample_rate,
                                  fades_ms=np.array([100, 150]))
                restored, rate = music.read_audio(str(path),
                                                  return_sample_rate=True)
                _require(restored.shape == signal.shape,
                         f'{path}: writing changed the signal shape')
                _require(sf.info(str(path)).samplerate == sample_rate,
                         f'{path}: wrong output sample rate')
                _require(rate == sample_rate,
                         f'{path}: read_audio reports the wrong rate')
                channel = restored[0] if stereo else restored
                full = np.flatnonzero(np.abs(channel) > 0.9999)
                _require(full.size > 0, f'{path}: no full-level plateau')
                _require(full[0] == sample_rate // 10 - 1,
                         f'{path}: attack duration is not 100 ms')
                _require(full[-1] == len(tone) - sample_rate * 150 // 1000,
                         f'{path}: release duration is not 150 ms')
                plateau = slice(sample_rate // 10,
                                len(tone) - sample_rate * 150 // 1000)
                np.testing.assert_allclose(channel[plateau], tone[plateau],
                                           rtol=0, atol=1 / 32768)
                if stereo:
                    np.testing.assert_allclose(
                        restored[1], restored[0] * 0.25,
                        rtol=0, atol=1 / 32768)

    def constant(number_of_samples, sample_rate):
        return np.ones(number_of_samples)

    for durations in ((0.1, 0.1), (1.0, 0.1, 1.0)):
        session = music.StimulationSession(sample_rate=1000,
                                           ramp_shape='linear')
        for index, duration in enumerate(durations):
            session.add(constant, duration=duration, ramp=1 if index else 0)
        expected = np.ones(round(sum(durations) * 1000))
        np.testing.assert_allclose(session.render(), expected,
                                   rtol=0, atol=1e-15)
    session = music.StimulationSession(sample_rate=1000, end_ramp=1)
    session.add(constant, duration=0.1, ramp=1)
    rendered = session.render()
    _require(rendered.shape == (100,) and rendered[0] == 0
             and rendered[-1] < 0.04 and rendered.max() > 0.98,
             'competing session ramps lost a fade or changed duration')
    _check_origins(target)
    print(f'installed music {version} from {package}')
    print(f'distribution metadata: {metadata_path}')
    print('wheel smoke passed: the quickstart PyPI shows, music-mcp '
          '--version, music check, py.typed, normalization, mono/stereo '
          'WAV/FLAC fades at 8/48 kHz, and short session ramps')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    smoke(args.target, args.version)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
