#!/usr/bin/env python3
"""Render another tool's SSTIM description, given what SSTIM cannot say.

Example:
  python tools/sstim_interop_check.py \
      tests/fixtures/sstim_third_party_am.ttl \
      tests/fixtures/sstim_third_party_am.render.json

The JSON holds render_sstim's keyword arguments: the sample rate and the
controls SSTIM has no term for; a duration, if the description's channels
state none; or a profile, to render a beat by a named convention. All
input is local. Validation against SSTIM's Full profile is opt-in, and
fetches the release's modules on a first run. The SHA-256 identifies this
installation's float64 render, not the samples another engine makes.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from rdflib import Graph

import music
from music.stimulation.sstim import (
    SSTIM_VERSION, SstimBeat, SstimStimulus, from_sstim_graph, render_sstim,
    validate_sstim,
)
from music.stimulation.sstim._vocabulary import MAX_TURTLE_BYTES, read_graph

_KEYS = {"sample_rate", "duration", "controls", "profile"}


def check(turtle, arguments, *, official=False, wav=None,
          official_version=None):
    """Report on rendering a local description with the given arguments."""
    path = Path(arguments)
    if not path.is_file() or path.stat().st_size > 8192:
        raise ValueError(
            "the arguments must be an existing local JSON file under 8 KiB")
    try:
        given = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise ValueError("the arguments are not valid JSON") from exc
    if (not isinstance(given, dict) or not set(given) <= _KEYS
            or not isinstance(given.get("controls", {}), dict)):
        raise ValueError(
            "the arguments must be an object of sample_rate, duration, "
            "controls and profile, its controls an object")
    if official_version is not None and not official:
        raise ValueError("official_version requires official validation")
    validation_version = ((official_version or SSTIM_VERSION)
                          if official else None)
    # Hash and parse the same bounded input snapshot that both validation
    # and rendering consume, rather than reopening a mutable path.
    turtle_path = Path(turtle)
    if not turtle_path.is_file():
        raise ValueError("expected an existing local Turtle file")
    try:
        with turtle_path.open("rb") as stream:
            source = stream.read(MAX_TURTLE_BYTES + 1)
        if len(source) > MAX_TURTLE_BYTES:
            raise ValueError("Turtle input exceeds byte budget")
        text = source.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError("cannot read local Turtle file") from exc
    graph = read_graph(Graph().parse(data=text, format="turtle"))
    conforms = None
    if official:
        conforms = bool(validate_sstim(graph, version=validation_version).ok)
        if not conforms:
            raise ValueError(f"the description does not conform to SSTIM "
                             f"{validation_version}'s Full profile")
    described = from_sstim_graph(graph, **given)
    if not isinstance(described, (SstimStimulus, SstimBeat)):
        raise ValueError("the tool renders a single stimulus, not a session")
    samples = np.asarray(render_sstim(graph, **given), dtype=float)
    if samples.ndim not in (1, 2) or not np.isfinite(samples).all():
        raise ValueError("the render returned invalid samples")
    canonical = np.ascontiguousarray(samples, dtype="<f8")
    result = {
        "sstim_version": SSTIM_VERSION,
        "validation_sstim_version": validation_version,
        "source_sha256": sha256(source).hexdigest(),
        "sstim_full_profile_conforms": conforms,
        "engine": "music",
        "music_version": music.__version__,
        "generator": described.generator,
        "rendered_by": ("profile " + given["profile"]
                        if isinstance(described, SstimBeat)
                        else "music." + described.generator),
        "sample_rate_hz": described.sample_rate,
        "shape": list(samples.shape),
        "sample_dtype": "little-endian float64",
        "render_sha256": sha256(canonical.tobytes()).hexdigest(),
        "arguments_sha256": sha256(
            json.dumps(given, sort_keys=True, separators=(",", ":"))
            .encode("utf-8")).hexdigest(),
        "rms": float(np.sqrt(np.mean(samples**2))),
        "peak": float(np.max(np.abs(samples))),
        "exact_pcm_cross_vendor": False,
    }
    if wav:
        import soundfile as sf
        output = samples.T if samples.ndim == 2 else samples
        sf.write(str(wav), output, described.sample_rate, subtype="PCM_24")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("turtle", help="A local SSTIM description, in Turtle")
    parser.add_argument("arguments",
                        help="render_sstim's keyword arguments, in JSON")
    parser.add_argument("--official", action="store_true",
                        help="Validate against SSTIM's Full profile first")
    parser.add_argument("--sstim-version",
                        help="Frozen release to validate with --official")
    parser.add_argument("--wav", help="Also write the render, as PCM24 WAV")
    parser.add_argument("--json", help="Also write the report to this path")
    args = parser.parse_args(argv)
    if args.sstim_version is not None and not args.official:
        parser.error("--sstim-version requires --official")
    result = check(args.turtle, args.arguments,
                   official=args.official, wav=args.wav,
                   official_version=args.sstim_version)
    encoded = json.dumps(result, indent=2) + "\n"
    print(encoded, end="")
    if args.json:
        Path(args.json).write_text(encoded, encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
