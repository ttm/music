"""``music check``: whether sound files are what was asked for.

Each file is measured -- its length, level and peak, the silence at its
ends, each channel's tone and modulation, and what differs between the ears
-- and compared with the values somebody asked a program, a colleague or an
AI assistant for. The usual mistakes are named: the ears swapped, one sound
in both, half or twice a rate, samples computed for one rate and saved as
another.

The documentation's sound checker shows this code whole and runs it in the
browser, where it says what each value is and how close is close enough.
``tests/test_check.py`` keeps the two the same.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any
from unicodedata import normalize

import numpy as np
import soundfile
from numpy.typing import NDArray

import music
import music.mcp

_Sound = NDArray[np.float64]
#: The report: each file's values by their names.
_Rows = list[dict[str, Any]]
#: What was asked for: a file's name or a pattern, and the values.
_Table = list[tuple[str, dict[str, Any]]]


def _rms(sound: _Sound) -> float:
    return np.sqrt(np.mean(sound ** 2))


def _tone(channel: _Sound, strongest: float) -> float | None:
    """The strongest frequency, if a tenth of the power is within three
    bins of it; None for a noise or a sweep, whose power goes on beyond."""
    power = np.abs(np.fft.rfft(channel * np.hanning(len(channel)))) ** 2
    power[:2] = 0
    peak = int(power.argmax())
    near = power[max(0, peak - 3):peak + 4].sum()
    around = power[max(0, peak - 12):peak + 13].sum()
    alone = near > power.sum() / 10 and near > 0.4 * around
    return round(strongest, 2) if alone else None


def _modulation(channel: _Sound, rate: int, about: float
               ) -> tuple[float | None, float | None]:
    """The rate at which the loudness swells, and the depth, up to 100 %,
    of the sine that fits it best; None if less than a third of what
    moves below 200 Hz moves at that rate, or for under four cycles. In a
    short sound few rates can be told apart, and more than a third must."""
    half = np.fft.fft(channel - channel.mean())
    half[len(half) // 2 + 1:] = 0
    loudness = 2 * np.abs(np.fft.ifft(half))
    window = np.hanning(len(loudness))
    moves = np.abs(np.fft.rfft((loudness - loudness.mean()) * window)) ** 2
    hertz = np.fft.rfftfreq(len(loudness), 1 / rate)
    moves[(hertz < 0.5) | (hertz > 200)] = 0
    bin_width = rate / len(loudness)
    near = np.abs(hertz - about) < 3.5 * bin_width
    least = 1 / 3 + 2 / 3 * min(1, 7 * bin_width / 200)
    if about < 4 * bin_width or moves[near].sum() < least * moves.sum():
        return None, None
    exact = music.mcp.measure(loudness, rate)["channels"][0]["strongest_hz"]
    if abs(exact - about) > bin_width:
        exact = about
    turns = np.arange(len(loudness)) / rate * exact
    window *= loudness
    swell = 2 * np.abs((window * np.exp(-2j * np.pi * turns)).sum())
    percent = min(100.0, 100 * float(swell / window.sum()))
    return round(exact, 2), round(percent, 1)


def _fit(left: _Sound, right: _Sound, lag: float) -> tuple[float, float]:
    """The delay in samples that fits best near `lag`, and the share of the
    power that it leaves unexplained, away from the sound's ends."""
    turn = 2 * np.pi * np.fft.rfftfreq(len(left))
    other = np.fft.rfft(right)
    cross = np.fft.rfft(left) * np.conj(other)
    weight = np.abs(cross) * turn
    phase = np.angle(cross * np.exp(-1j * turn * lag))
    lag = lag + (weight * phase).sum() / (weight * turn).sum()
    inner = slice(len(left) // 10, len(left) - len(left) // 10)
    moved = np.fft.irfft(other * np.exp(1j * turn * lag), len(left))[inner]
    kept = (left[inner] @ moved) ** 2
    whole = (left[inner] @ left[inner]) * (moved @ moved)
    return lag, float(1 - kept / whole) if whole else 0.0


def _delay(left: _Sound, right: _Sound, rate: int) -> float | None:
    """How many microseconds later the right channel is, if a delay of up
    to a millisecond, and a level, are all that differ; otherwise None."""
    size = 2 * len(left)
    cross = np.fft.rfft(left, size) * np.conj(np.fft.rfft(right, size))
    reach = min(rate // 1000, len(left) - 1)
    lags = np.arange(-reach, reach + 1)
    alike = np.fft.irfft(cross, size)[-lags]
    # A tone's peaks, a cycle apart, are nearly alike. Which is the delay
    # shows in what the tone does more slowly, so each is tried on the middle
    # of the sound. If it does nothing, all fit, and the shortest is taken.
    beside = np.pad(alike, 1, constant_values=-np.inf)
    peaks = lags[(alike >= np.maximum(beside[:-2], beside[2:]))
                 & (alike >= alike.max() - 0.3 * abs(alike.max()))]
    cut = max(0, len(left) - 2 ** 16) // 2
    middle = slice(cut, len(left) - cut)
    fits = [_fit(left[middle], right[middle], lag) for lag in peaks]
    least = 2 * min(rest for _, rest in fits) + 1e-8
    lag = min((lag for lag, rest in fits if rest <= least), key=abs)
    # To a sample from the correlation, and within it from the phases.
    turn = 2 * np.pi * np.fft.rfftfreq(size)
    weight = np.abs(cross) * turn
    phase = np.angle(cross * np.exp(-1j * turn * lag))
    lag = lag + (weight * phase).sum() / (weight * turn).sum()
    together = (cross * np.exp(-1j * turn * lag)).real.sum()
    if together < 0.99 * np.abs(cross).sum():
        return None
    return round(float(lag) / rate * 1e6, 1) + 0.0


def _ears(left: _Sound, right: _Sound, rate: int) -> dict[str, Any]:
    """What the right channel does that the left one does not."""
    if np.array_equal(left, right):
        return {"ears": "identical"}
    if not (left.any() and right.any()):
        return {"ears": "one silent"}
    if np.allclose(left, -right, rtol=0, atol=2 ** -15):
        return {"ears": "opposite in sign"}
    # The band that holds 98 % of the difference between the two.
    power = np.cumsum(np.abs(np.fft.rfft(left - right)) ** 2)
    edges = np.searchsorted(power, power[-1] * np.array([0.01, 0.99]))
    low, high = edges * (rate / len(left))
    louder = 20 * np.log10(_rms(left) / _rms(right))
    return {"ears": "different",
            "left_louder_db": round(float(louder), 2) + 0.0,
            "right_later_us": _delay(left, right, rate),
            "differ_from_hz": round(float(low), 1),
            "differ_to_hz": round(float(high), 1)}


def _notes(sound: _Sound, form: str, rate: int) -> Iterator[str]:
    """What may not be meant to be there."""
    top = np.abs(sound) >= 1 - 2 ** -15
    if (top[:, 2:] & top[:, 1:-1] & top[:, :-2]).any():
        yield "at full scale for three samples in a row: clipped?"
    # A fade leaves the first and the last millisecond far below the rest.
    edge = max(1, rate // 1000)
    if _rms(sound[:, :edge]) > 0.3 * _rms(sound):
        yield "no fade in"
    if _rms(sound[:, -edge:]) > 0.3 * _rms(sound):
        yield "no fade out"
    offset = np.abs(sound.mean(axis=1)).max()
    if offset > 0.05 * _rms(sound):
        yield f"an offset of {100 * offset:.1f} % of full scale"
    if form in ("MP3", "OGG"):
        yield "a lossy format, which may change what each ear gets"


def check(path: Path) -> dict[str, Any]:
    """Measure one sound file.

    Parameters
    ----------
    path : pathlib.Path
        A file that libsndfile reads, up to two minutes long.

    Returns
    -------
    dict
        Its row in the report: the values the page's table explains, by
        their names. A value the sound does not have, such as the tone of a
        noise, is None or is not there.

    Raises
    ------
    ValueError
        If the file is silent, or longer than two minutes.
    """
    info = soundfile.info(path)
    if info.duration > 120:
        raise ValueError("it is longer than two minutes")
    sound, rate = soundfile.read(path, always_2d=True)
    sound = sound.T
    row = {"file": path.name, "format": info.format,
           "samples": info.subtype_info, "sample_rate": rate,
           "channels": len(sound), "seconds": round(info.duration, 6)}
    peak = np.abs(sound).max(initial=0)
    if not peak > 0:
        raise ValueError("it is silent")
    # A millisecond or more at 80 dB below the peak, before the sound or
    # after it, is silence, and the rest is measured without it.
    heard = np.flatnonzero(np.abs(sound).max(axis=0) > peak / 10000)
    before, after = int(heard[0]), sound.shape[1] - int(heard[-1]) - 1
    before, after = (n if n >= rate / 1000 else 0 for n in (before, after))
    row["silence_before_ms"] = round(before / rate * 1000, 2)
    row["silence_after_ms"] = round(after / rate * 1000, 2)
    sound = sound[:, before:sound.shape[1] - after]
    # Parts are what a fifth of a second of silence, or more, separates.
    row["parts"] = 1 + int((np.diff(heard) > rate / 5).sum())
    found = music.mcp.measure(sound, rate)
    row["rms_dbfs"] = found["rms_dbfs"]
    row["peak_dbfs"] = found["peak_dbfs"]
    # In several parts, the parts' own rhythm would pass for a modulation.
    for side, channel, one in zip(("left", "right"), sound,
                                  found["channels"] * (row["parts"] == 1)):
        if one["strongest_hz"]:
            row[f"tone_{side}_hz"] = _tone(channel, one["strongest_hz"])
        if one["loudness_moves_hz"]:
            row[f"swells_{side}_hz"], row[f"swells_{side}_percent"] = \
                _modulation(channel, rate, one["loudness_moves_hz"])
    if len(sound) == 2:
        row.update(_ears(sound[0], sound[1], rate))
    row["look_at"] = "; ".join(_notes(sound, info.format, rate))
    return row


def _span(rows: _Rows, name: str, digits: int, unit: str) -> str:
    """A column in words: its one value, or its lowest to its highest."""
    values = sorted({round(row[name], digits) + 0.0 for row in rows})
    ends = [f"{value:.{digits}f}" for value in values[:1] + values[1:][-1:]]
    return f"{' to '.join(ends)} {unit}".replace("-", "\N{MINUS SIGN}")


def differences(rows: _Rows) -> Iterator[str]:
    """What is not the same in every file of a set.

    Parameters
    ----------
    rows : list of dict
        The files' rows, from :func:`examine`.

    Yields
    ------
    str
        A sentence for each of the format's values that differs, and for
        RMS levels more than half a decibel apart.
    """
    for name, what in (("sample_rate", "sample rates"),
                       ("samples", "sample formats"),
                       ("channels", "numbers of channels")):
        kinds = sorted({row[name] for row in rows})
        if len(kinds) > 1:
            yield f"The {what} differ: {', '.join(map(str, kinds))}."
    levels = [row["rms_dbfs"] for row in rows]
    if max(levels, default=0) - min(levels, default=0) > 0.5:
        yield f"The RMS levels go from {_span(rows, 'rms_dbfs', 1, 'dB')}."


def methods(rows: _Rows) -> str:
    """The files in words, for a methods section.

    Parameters
    ----------
    rows : list of dict
        The files' rows, from :func:`examine`.

    Returns
    -------
    str
        A paragraph, empty if there are no files.
    """
    if not rows:
        return ""
    many = len(rows) > 1
    text = (f"The stimuli were {len(rows)} sound files" if many
            else "The stimulus was a sound file")
    kinds = {(row["channels"], row["format"], row["samples"],
              row["sample_rate"]) for row in rows}
    if len(kinds) == 1:
        channels, form, samples, rate = kinds.pop()
        text += (f" ({channels} channel{'s' * (channels > 1)}, {form}, "
                 f"{samples}, {rate} samples per second)")
    text += (f", {_span(rows, 'seconds', 3, 's')} long, with an RMS level "
             f"of {_span(rows, 'rms_dbfs', 1, 'dB')} and a peak of "
             f"{_span(rows, 'peak_dbfs', 1, 'dB')} re full scale, where a "
             "full-scale sine has an RMS level of \N{MINUS SIGN}3.0 dB.")
    if all(row.get("tone_left_hz") for row in rows):
        where = " in the left channel" * (rows[0]["channels"] == 2)
        text += (f" The strongest component{where} was at "
                 f"{_span(rows, 'tone_left_hz', 1, 'Hz')}")
        if all(row.get("tone_right_hz") for row in rows):
            text += (" and in the right at "
                     f"{_span(rows, 'tone_right_hz', 1, 'Hz')}")
        text += "."
    if len({row.get("swells_left_hz") or 0 for row in rows}) == 1 and \
            rows[0].get("swells_left_hz"):
        text += (" The loudness rose and fell at "
                 f"{_span(rows, 'swells_left_hz', 1, 'Hz')}.")
    if all(row.get("ears") == "identical" for row in rows):
        text += " Both channels were identical."
    return text + (" These values were measured in the files with the "
                   f"Python package music {music.__version__} (Fabbri et "
                   "al., 2017).")


# What can be asked for: its name in words, its unit, and how far from it a
# file may be. The names in EXACT can be asked for too, and are met or not.
ASKED = {
    "seconds": ("length", "s", 0.001),
    "silence_before_ms": ("silence before", "ms", 1),
    "silence_after_ms": ("silence after", "ms", 1),
    "rms_dbfs": ("RMS level", "dB", 0.5),
    "peak_dbfs": ("peak", "dB", 0.5),
    "tone_left_hz": ("left tone", "Hz", 0.1),
    "tone_right_hz": ("right tone", "Hz", 0.1),
    "swells_left_hz": ("left loudness rate", "Hz", 0.1),
    "swells_right_hz": ("right loudness rate", "Hz", 0.1),
    "swells_left_percent": ("left loudness depth", "%", 2),
    "swells_right_percent": ("right loudness depth", "%", 2),
    "left_louder_db": ("left over right level", "dB", 0.5),
    "right_later_us": ("right ear's delay", "\N{MICRO SIGN}s", 10),
    "differ_from_hz": ("ears differ from", "Hz", 10),
    "differ_to_hz": ("ears differ up to", "Hz", 10),
}
EXACT = ("format", "samples", "sample_rate", "channels", "parts", "ears")


def asked_for(values: Mapping[str, Any]) -> dict[str, Any]:
    """The values of a request, numbers as numbers.

    Parameters
    ----------
    values : mapping of str to object
        The values asked for by their names in the report, such as
        ``tone_left_hz``. ``tone_hz``, without a side, is asked of every
        channel. Empty values ask for nothing.

    Returns
    -------
    dict
        The request, as :func:`compare` takes it.

    Raises
    ------
    ValueError
        If the report has no such value, or a number is not one.
    """
    wanted: dict[str, Any] = {}
    for name, value in values.items():
        value = "" if value is None else str(value).strip()
        # A name without a side, such as tone_hz, is asked of both.
        if {name, name.replace("_", "_left_", 1)} & set(ASKED) and value:
            wanted[name] = float(value.replace(",", "."))
            if not np.isfinite(wanted[name]):
                raise ValueError(f"{name} cannot be {value}")
        elif name in EXACT and value:
            wanted[name] = value
        elif value and name not in ("file", "look_at", "asked"):
            raise ValueError(f"the report has no {name!r} to ask for")
    return wanted


def read_asked(text: str) -> _Table:
    """Read a table of requests.

    Parameters
    ----------
    text : str
        A CSV table, whose columns are any of the report's. ``file`` holds
        a name or a pattern such as ``beat_*.wav``; without it, a line is
        asked of every file.

    Returns
    -------
    list of tuple
        Each line's pattern and its values, from :func:`asked_for`.
    """
    # Where a comma is the decimal sign, spreadsheets put semicolons.
    comma = ";" if ";" in text.partition("\n")[0] else ","
    lines = csv.DictReader(text.splitlines(), delimiter=comma,
                           restkey="value without a name")
    return [((line.get("file") or "").strip() or "*", asked_for(line))
            for line in lines]


def _misses(row: dict[str, Any], wanted: dict[str, Any]) -> Iterator[str]:
    """The values that are not the ones asked for, in words."""
    for name, value in wanted.items():
        found = row.get(name)
        if name in EXACT:
            if str(found) != value:
                yield f"{name.replace('_', ' ')}: {found}, not {value}"
            continue
        words, unit, near = ASKED[name]
        if unit == "Hz":
            # A thousandth, or what so short a sound leaves undecided.
            near = max(near, value / 1000, 0.1 / row["seconds"])
        off = 0 if found is None else found - value
        if name == "right_later_us" and row.get("tone_left_hz") and \
                not row.get("swells_left_hz"):
            # A steady tone that is later by a whole cycle is the same.
            off = math.remainder(off, 1e6 / row["tone_left_hz"])
        if found is None:
            yield f"{words}: none found, not {value:g} {unit}"
        elif abs(off) > near + 1e-9:
            times = {0.5: " (half)", 2: " (twice)"}.get(
                round(found / value, 2) if unit == "Hz" and value else 0, "")
            if name == "rms_dbfs" and abs(value - found - 3.01) < 0.1:
                times = " (3 dB: counted from a full-scale sine?)"
            yield f"{words}: {found:g} {unit}, not {value:g} {unit}{times}"


def compare(row: dict[str, Any], wanted: dict[str, Any]) -> str:
    """Say what differs from what was asked for.

    Parameters
    ----------
    row : dict
        A file's row, from :func:`check`.
    wanted : dict
        The request, from :func:`asked_for`.

    Returns
    -------
    str
        ``as asked``, or the values that differ, after the mistake they
        look like where the numbers fit one.
    """
    if row.get("ears") == "identical":
        row = {**row, "left_louder_db": 0.0, "right_later_us": 0.0}
    sides = ("left", "right")[:row["channels"]]
    wanted = {one: value for name, value in wanted.items() for one in (
        [name] if name in ASKED or name in EXACT
        else [name.replace("_", f"_{side}_", 1) for side in sides])}
    differ = list(_misses(row, wanted))
    # The same request with the ears exchanged.
    sided, turned = {}, {}
    for name, value in wanted.items():
        if name in ("left_louder_db", "right_later_us"):
            sided[name], turned[name] = value, -value
        elif "_left_" in name:
            sided[name], turned[name.replace("left", "right")] = value, value
        elif "_right_" in name:
            sided[name], turned[name.replace("right", "left")] = value, value
    if row["channels"] == 2 and any(_misses(row, sided)):
        if not any(_misses(row, turned)):
            differ.insert(0, "the ears are swapped")
        elif row.get("ears") == "identical" and any(
                wanted.get(name, value) != value
                for name, value in turned.items()):
            differ.insert(0, "both ears have the same sound")
    # Samples computed for one rate and saved as another change every value.
    paces = [row[name] / value for name, value in wanted.items()
             if name.endswith("_hz") and value and row.get(name)]
    if paces and wanted.get("seconds"):
        pace = wanted["seconds"] / row["seconds"]
        if abs(pace - 1) > 0.005 and all(
                abs(one / pace - 1) < 0.002 for one in paces):
            differ.insert(0, "as if computed for "
                          f"{row['sample_rate'] / pace:.0f} samples a "
                          f"second, not {row['sample_rate']}")
    return "; ".join(differ) or "as asked"


def _names(pattern: str, file: str) -> bool:
    """Whether a request names a file, in capitals or not. Systems differ on
    both, and macOS may keep an accent apart from its letter."""
    pattern, file = (normalize("NFC", one).lower() for one in (pattern, file))
    return fnmatchcase(file, pattern)


def examine(paths: Iterable[Path], table: _Table | tuple[()] = ()
            ) -> tuple[_Rows, list[str]]:
    """Measure files, and compare each with what was asked for.

    Parameters
    ----------
    paths : iterable of pathlib.Path
        The files.
    table : list of tuple, optional
        The requests, from :func:`read_asked`. Every line whose pattern
        names a file counts, the last one first. Capitals do not matter.

    Returns
    -------
    rows : list of dict
        Each file's row, with ``asked`` from :func:`compare` where the
        table names the file.
    problems : list of str
        The files that could not be measured, and those asked for that are
        not there.
    """
    rows, problems = [], []
    for path in paths:
        try:
            rows.append(check(path))
        except Exception as error:
            problems.append(f"{path.name} was not measured: {error}")
    for row in rows:
        # Every line that names the file counts, the last one first.
        wanted = {name: value for pattern, values in table
                  if _names(pattern, row["file"])
                  for name, value in values.items()}
        if wanted:
            row["asked"] = compare(row, wanted)
    for pattern, _ in table:
        if not any(_names(pattern, row["file"]) for row in rows):
            problems.append(f"{pattern} was asked for, and is not here")
    return rows, problems


def write_report(rows: _Rows, path: str | Path) -> None:
    """Write every value of every file as a CSV table.

    Parameters
    ----------
    rows : list of dict
        The files' rows, from :func:`examine`.
    path : str or pathlib.Path
        The file to write.
    """
    names = list(dict.fromkeys(name for row in rows for name in row))
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, names)
        writer.writeheader()
        writer.writerows(rows)


def _described(row: dict[str, Any]) -> str:
    """The numbers a request can name, for a file nobody asked about."""
    return ", ".join(
        f"{words} {row[name] + 0.0:g} {unit}"
        for name, (words, unit, _) in ASKED.items() if row.get(name)
        or name in ("rms_dbfs", "peak_dbfs"))


def main(argv: Sequence[str] | None = None) -> int:
    """Check sound files from the command line.

    Parameters
    ----------
    argv : list of str, optional
        The arguments, as ``sys.argv[2:]`` holds them after ``check``.

    Returns
    -------
    int
        0 if every file was measured and is what was asked for, and 1
        otherwise. What is only worth a look does not count.
    """
    parser = argparse.ArgumentParser(
        prog="music check",
        description="Measure sound files, and say whether they are what was "
                    "asked for.",
        epilog="The names and how close is close enough: "
               "https://ttm.github.io/music/sound_checker.html")
    parser.add_argument(
        "paths", nargs="+", type=Path, metavar="path",
        help="a sound file, or a folder of them; its asked.csv is read")
    parser.add_argument(
        "--asked", type=Path, metavar="TABLE",
        help="a CSV table of what was asked for, a line for each file or "
             "pattern of names, in place of a folder's asked.csv")
    parser.add_argument(
        "--ask", action="append", default=[], metavar="NAME=VALUE",
        help="ask this of every file, such as tone_hz=1000; can be repeated")
    parser.add_argument(
        "--report", type=Path, metavar="CSV",
        help="write every value measured to this file")
    parser.add_argument(
        "--methods", action="store_true",
        help="add a paragraph for a methods section")
    options = parser.parse_args(argv)
    paths: list[Path] = []
    tables = [options.asked] if options.asked else []
    for path in options.paths:
        if not path.is_dir():
            paths.append(path)
            continue
        paths += sorted(one for one in path.iterdir() if one.suffix.lower()
                        in (".wav", ".flac", ".aif", ".aiff", ".ogg", ".mp3"))
        if not options.asked and (path / "asked.csv").exists():
            tables.append(path / "asked.csv")
    try:
        table = [line for one in tables for line in read_asked(
            one.read_text(encoding="utf-8-sig"))]
        if options.ask:
            table.append(("*", asked_for(dict(
                pair.partition("=")[::2] for pair in options.ask))))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    rows, problems = examine(paths, table)
    if not rows and not problems:
        problems = ["there are no sound files here"]
    lines = []
    for row in rows:
        asked = row.get("asked")
        lines.append(f"{row['file']}: " + (
            _described(row) if asked is None else asked
            if asked == "as asked" else f"NOT AS ASKED: {asked}"))
        if row["look_at"]:
            lines.append(f"  to look at: {row['look_at']}")
    lines += [*problems, *differences(rows)]
    if options.methods and rows:
        lines += ["", methods(rows)]
    if options.report:
        write_report(rows, options.report)
    # A Windows console's or a pipe's encoding may lack the minus sign, or a
    # letter of a file's name, which is then written as its number.
    encoding = sys.stdout.encoding or "utf-8"
    print("\n".join(lines).replace("\N{MINUS SIGN}", "-")
          .encode(encoding, "backslashreplace").decode(encoding))
    return int(bool(problems) or any(
        row.get("asked", "as asked") != "as asked" for row in rows))
