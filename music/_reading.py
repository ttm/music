r"""How a waveform table is read between its entries.

Every oscillator here keeps a position in its table, which moves at each
sample by as much as the frequency sets and seldom falls on an entry. MASS
takes the entry before it, the floor of the position, and so does the
package, which is how :func:`music.note` is the article's ``eq:lut`` and
the reference's samples to the bit. What it costs is measured: a sine read
that way is 79 dB above its own error, where a 16-bit file holds 98.

`set_table_reading` changes how every one of them reads, as
`set_sample_rate` changes the rate, and like it is a
`contextvars.ContextVar`: it belongs to the thread or the asyncio task that
made it. It is a setting rather than an argument because a piece is read
one way or the other. A vibrato reads two tables for one note, a trill
calls :func:`music.note`, and a session renders seven stimuli, so an
argument would have to be handed down through each.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from ._setting import Setting

#: The entry before the position, as MASS reads a table, and the straight
#: line between the two entries around it.
READINGS = ("floor", "linear")

#: The reading every routine starts with.
DEFAULT_READING = "floor"

_reading: ContextVar[str] = ContextVar("music_table_reading",
                                       default=DEFAULT_READING)


def get_table_reading() -> str:
    """How routines read a waveform table between its entries.

    Returns
    -------
    str
        ``"floor"``, unless :func:`set_table_reading` has changed it in
        this thread or task.

    See Also
    --------
    set_table_reading : change it, for a script or for one block.

    Examples
    --------
    >>> get_table_reading()
    'floor'
    """
    return _reading.get()


def set_table_reading(reading: str) -> Setting[str]:
    r"""Set how routines read a waveform table between its entries.

    Every note, envelope and stimulus that reads a table reads it so,
    those of its vibratos, its modulators and its tremolos included.
    Called on its own line, the setting lasts for the rest of the thread or
    asyncio task; as the subject of a ``with`` statement, it lasts for the
    block, and the reading before it comes back when the block ends,
    however it ends.

    An object that renders later -- a :class:`Sequencer`, a
    :class:`StimulationSession` -- keeps the reading that was in effect
    when it was made. The band-limited routines interpolate already, and
    the classes of ``music.legacy`` read as MASS does; neither follows
    this.

    Parameters
    ----------
    reading : {'floor', 'linear'}
        ``"floor"``, the default, takes the entry before the position, as
        MASS does. ``"linear"`` takes the straight line between the two
        entries around it.

    Returns
    -------
    context manager
        The setting, which a ``with`` statement undoes on exit; ``as``
        binds the reading. Use it in one ``with`` statement at most.

    Raises
    ------
    ValueError
        If ``reading`` is neither name.

    See Also
    --------
    get_table_reading : the reading in effect.
    note : the table read at the rate its frequency sets.
    bandlimited_note : a note without the partials that fold.

    Notes
    -----
    Each routine's equation gives the position :math:`p_i` in the table at
    sample :math:`i` inside its floor: :math:`i f \tilde{\Lambda} / f_s`
    for :func:`note`, and a sum of frequencies where they move. With
    ``"floor"`` the sample is the equation as written:

    .. math::

        t_i = \tilde{l}_{\gamma_i \bmod \tilde{\Lambda}}, \qquad
        \gamma_i = \lfloor p_i \rfloor,

    and with ``"linear"``, for :math:`u_i = p_i - \gamma_i`, the fraction
    of an entry past it,

    .. math::

        t_i = (1 - u_i) \, \tilde{l}_{\gamma_i \bmod \tilde{\Lambda}}
        + u_i \, \tilde{l}_{(\gamma_i + 1) \bmod \tilde{\Lambda}}.

    A table twice as long halves the error of the first and quarters the
    second's. On the package's 16,384 entries, what a sine strays from its
    frequency goes from 79 dB below it to 165, further than a 24-bit file
    holds, and a triangle becomes exact, for its entries lie on straight
    lines. A sawtooth jumps between two entries, and a square twice, and a
    sample that falls there is part of the way across. Neither reading
    keeps a table's high partials from folding: :func:`bandlimited_note`
    and :func:`render_oversampled` do.

    Examples
    --------
    A second of a sine, against the sine itself:

    >>> exact = np.sin(2 * np.pi * 443 * np.arange(44100) / 44100)
    >>> tone = note(443, 1, waveform_table=WAVEFORM_SINE)
    >>> bool(np.abs(tone - exact).max() > 3e-4)
    True
    >>> with set_table_reading("linear"):
    ...     tone = note(443, 1, waveform_table=WAVEFORM_SINE)
    >>> bool(np.abs(tone - exact).max() < 2e-8)
    True
    """
    return Setting(_reading, known_reading(reading))


def known_reading(reading: Any) -> str:
    """`reading`, or a refusal that names the two there are."""
    if reading not in READINGS:
        raise ValueError(
            f"a table is read by 'floor' or 'linear'; got {reading!r}")
    return reading
