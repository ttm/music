"""Download and configure the eCantorix engine."""

import re
import subprocess
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .paths import engine_dir, is_engine, require_system_dependencies
from .perform import sing

REPO_URLS = {
    "http": "https://github.com/ttm/ecantorix",
    "ssh": "git@github.com:ttm/ecantorix.git",
}

#: The eCantorix revision this package sings with: a tag of ttm/ecantorix,
#: so that every clone is the same engine. ``music-2`` reads its control
#: files on Perl 5.26 and later, runs with the ``perl`` on PATH, finds
#: espeak's data where espeak says it is, and keeps flite's renders out of
#: espeak's cache. ``music-3`` sings in tune the notes a syllable is held
#: over, and gives espeak-ng its data under the name it looks for.
#: ``music-4`` never sings the labels abc2midi writes beside the words.
ENGINE_REVISION = "music-4"


def get_engine() -> str:
    """Return the path to the local eCantorix engine.

    Returns
    -------
    str
        The engine directory.

    Raises
    ------
    RuntimeError
        If the engine has not been cloned yet.

    See Also
    --------
    setup_engine : clones the engine.

    Examples
    --------
    >>> get_engine()                        # doctest: +SKIP
    '.../music/ecantorix'
    """
    directory = engine_dir()
    if not is_engine(directory):
        raise RuntimeError(
            f"no usable eCantorix engine at {directory}. "
            "Run 'setup_engine()' to install it."
        )
    return str(directory)


def setup_engine(method: str = "http") -> str:
    """Clone the eCantorix engine into the user's cache, or update it there.

    The engine is a Perl program driving espeak through a Makefile, so it is
    cloned rather than installed from PyPI, and it needs git, make, perl,
    espeak, abc2midi and sox on the system, and the Perl modules
    ``MIDI``, ``Math::FFT``, ``URI::Escape`` and ``Digest::SHA``. Set
    ``$MUSIC_ECANTORIX_DIR`` to choose a different location.

    Parameters
    ----------
    method : {'http', 'ssh'}
        How to reach GitHub.

    Returns
    -------
    str
        The engine directory, whether it was just cloned or already present.
        A clone is of the revision the package pins, and one that another
        version of the package made at its own is brought to it. An engine
        at any other revision is taken for a checkout of somebody's own,
        and used as it is.

    Raises
    ------
    ValueError
        If `method` is not 'http' or 'ssh'.
    RuntimeError
        If a required external program is missing, the clone or the update
        fails, or the directory already holds something that is not the
        engine.
        git refuses to clone into a directory that is not empty, and said
        so as an exit status; this says which directory, and leaves what
        is in it alone.

    See Also
    --------
    sing : sings with it, as its second backend.
    get_engine : the path of the one already cloned.
    make_test_song : a short phrase, to check that it works.

    Examples
    --------
    >>> setup_engine()                      # doctest: +SKIP
    '.../music/ecantorix'
    """
    directory = engine_dir()
    if is_engine(directory):
        _bring_to_the_pin(directory)
        return str(directory)
    if directory.is_dir() and any(directory.iterdir()):
        raise RuntimeError(
            f"{directory} is not empty but holds no eCantorix engine; "
            "move it aside, or set $MUSIC_ECANTORIX_DIR to install the "
            "engine somewhere else")

    if method not in REPO_URLS:
        raise ValueError(
            f"method not understood: {method!r}; "
            f"expected one of {sorted(REPO_URLS)}"
        )
    require_system_dependencies()

    directory.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["git", "clone", "--branch", ENGINE_REVISION, REPO_URLS[method],
             str(directory)], check=True
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to clone repository: {exc}") from exc
    return str(directory)


def _bring_to_the_pin(directory: Path) -> None:
    """Update an engine that another version of the package cloned.

    Such a one is at a ``music-N`` tag, as nobody's own work on the engine
    is. What singing left in its cache is not git's, and stays.
    """
    git = ["git", "-C", str(directory)]
    try:
        tags = subprocess.run([*git, "tag", "--points-at", "HEAD"],
                              capture_output=True, text=True).stdout.split()
    except FileNotFoundError:       # no git, so nothing to update it with
        return
    if ENGINE_REVISION in tags or not any(
            re.fullmatch(r"music-\d+", tag) for tag in tags):
        return
    try:
        subprocess.run([*git, "fetch", "--quiet", "origin", "tag",
                        ENGINE_REVISION], check=True)
        subprocess.run([*git, "checkout", "--quiet", ENGINE_REVISION],
                       check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Failed to update the engine at {directory} to "
            f"{ENGINE_REVISION}: {exc}. Move it aside, and run this again "
            f"to clone it anew") from exc


def make_test_song() -> NDArray[np.float64]:
    """Sing a short phrase with eCantorix, to check the engine works.

    Returns
    -------
    ndarray
        The PCM samples of the sung phrase.

    See Also
    --------
    setup_engine : clones the engine this sings with.
    sing : sings a lyric of your own.

    Examples
    --------
    >>> make_test_song()                    # doctest: +SKIP
    """
    whole = 1
    half = .5
    quarter = .25
    text = "hey ma bro, why fly while dive?"
    # One note and one duration per syllable of `text`; zip would silently
    # drop a surplus note.
    notes = 7, 0, 5, 7, 11, 12, 7
    durs = half, half, quarter, quarter, whole, quarter, half
    return sing(text, notes, durs, backend="ecantorix")
