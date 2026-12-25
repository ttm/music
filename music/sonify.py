"""A command line: one CSV column as a melody.

``music-sonify data.csv --column temperature --out data.wav`` turns a
column of numbers into a note each, at the pitch
:class:`music.mcp.Tools.sonify` maps them to, and writes the sound to a
WAV file. It prints the mapping it used, so the sound can be read back
as data: a value's pitch is ``reference_hz`` times two to the power of
``semitones_per_unit`` times the value's distance from
``reference_value``, all over twelve.

Only the standard library reads the spreadsheet; nothing else is needed.
"""

import argparse
import csv
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from music.mcp import Tools


def _column(path: str | Path, name: str) -> list[float]:
    """The finite numbers under `name` in the CSV at `path`.

    Blank cells are skipped; anything else that is not a number is
    refused, because a mistyped cell would silently become a wrong note.
    """
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or name not in reader.fieldnames:
            listed = ", ".join(map(repr, reader.fieldnames or []))
            raise ValueError(f"no column {name!r}; there are {listed}")
        values = []
        for row in reader:
            cell = row[name]
            if cell == "":
                continue
            try:
                values.append(float(cell))
            except ValueError as error:
                raise ValueError(
                    f"column {name!r} holds {cell!r}, not a number") from error
    if not values:
        raise ValueError(f"column {name!r} holds no numbers")
    return values


def main(argv: Sequence[str] | None = None) -> int:
    """Turn one CSV column into a melody and write it to a WAV file.

    Parameters
    ----------
    argv : list of str, optional
        The command line's arguments, as ``sys.argv[1:]`` holds them.

    Returns
    -------
    int
        Zero when the file was written.

    Raises
    ------
    SystemExit
        With status 2 and a line on standard error, as argparse exits on
        a bad option, when the file cannot be read, the column is missing
        or holds anything but numbers, or the mapping asked for is
        refused.
    """
    parser = argparse.ArgumentParser(
        prog="music-sonify",
        description="one CSV column as a melody: a note a value, at the "
                    "pitch its mapping gives")
    parser.add_argument("csv", help="the spreadsheet")
    parser.add_argument("--column", required=True,
                        help="the column to sonify, by name")
    parser.add_argument("--out", default="data.wav",
                        help="the WAV file to write (default: data.wav)")
    parser.add_argument("--seconds-per-value", type=float, default=0.1,
                        help="each note's length, at least 0.05")
    parser.add_argument("--reference-value", type=float, default=None,
                        help="the value heard at --reference-hz; the "
                             "column's mean unless given")
    parser.add_argument("--reference-hz", type=float, default=440.0,
                        help="in hertz")
    parser.add_argument("--semitones-per-unit", type=float, default=None,
                        help="each unit moves the pitch this far; without "
                             "it, the furthest value lies an octave away")
    parser.add_argument("--scale", default=None,
                        help="move each note to the nearest degree of a "
                             "scale, such as 'major'")
    parser.add_argument("--sample-rate", type=int, default=None,
                        help="in hertz; 44,100 unless given")
    options = parser.parse_args(argv)

    # Reported as argparse reports a bad option, in one line and with
    # status 2: the command is for whoever has a spreadsheet, and a
    # traceback would bury the one sentence that says what to fix.
    try:
        values = _column(options.csv, options.column)
        tools = Tools(out=Path(options.out).parent)
        found = tools.sonify(values,
                             seconds_per_value=options.seconds_per_value,
                             reference_value=options.reference_value,
                             reference_hz=options.reference_hz,
                             semitones_per_unit=options.semitones_per_unit,
                             scale=options.scale,
                             sample_rate=options.sample_rate)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    shutil.move(found["file"], options.out)
    print(json.dumps(found["mapping"], indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - a manual smoke run
    sys.exit(main())
