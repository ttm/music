:og:description: An MCP server for sound synthesis: AI agents such as Claude, Codex and Copilot render notes, noise, stimuli, sessions, SSTIM descriptions, songs and sonifications with music, and measure what they rendered.
:og:title: An MCP server for sound synthesis, for AI agents

AI agents
=========

An agent cannot listen. The package's MCP server gives one the
package's synthesis as tools, and answers every render with a WAV file
and measurements of it: its length and level, each channel's strongest
frequency, and how fast and how deeply its loudness moves. An agent
asked for a 10 Hz binaural beat can check, before it says so, that the
left ear has 195 Hz and the right 205 Hz.

It works with any client that runs an MCP server: Claude Code, Claude
Desktop, Codex, VS Code with Copilot, Cursor and others.

Installing it
-------------

The server comes with music 2.3.1 and later, as an extra:

.. code-block:: console

   pip install 'music[mcp]'
   music-mcp --version

With `uv <https://docs.astral.sh/uv/>`_, a client can start it without
an install: ``uvx --from 'music[mcp]' music-mcp``. The server writes
its files to ``--out``, or to the folder ``MUSIC_MCP_OUT`` names, or to
``music-renders`` in the folder it was started in. A desktop app starts
it in a folder of its own choosing, so give it ``--out`` there.

Clients that take their servers from the `MCP Registry
<https://registry.modelcontextprotocol.io>`_ find it as
``io.github.ttm/music``, in releases after 2.5.0.

Claude Code:

.. code-block:: console

   claude mcp add music -- uvx --from 'music[mcp]' music-mcp

Claude Desktop, Cursor and other clients that read ``mcpServers``:

.. code-block:: json

   {
     "mcpServers": {
       "music": {
         "command": "uvx",
         "args": ["--from", "music[mcp]", "music-mcp",
                  "--out", "/Users/you/Music/renders"]
       }
     }
   }

VS Code, in ``.vscode/mcp.json``:

.. code-block:: json

   {
     "servers": {
       "music": {
         "type": "stdio",
         "command": "uvx",
         "args": ["--from", "music[mcp]", "music-mcp"]
       }
     }
   }

Codex, in ``~/.codex/config.toml``:

.. code-block:: toml

   [mcp_servers.music]
   command = "uvx"
   args = ["--from", "music[mcp]", "music-mcp"]

On an Intel Mac, or under Rosetta, ``mcp`` needs ``cryptography``,
whose releases from 49 on have no wheel for that machine, and building
one needs Rust. Use an ARM Python, or install ``'cryptography<49'``
first.

For Claude Code there is also a plugin, which adds the server and a
skill that tells the agent how the package works:

.. code-block:: console

   claude plugin marketplace add ttm/music
   claude plugin install music@music

The tools
---------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Tool
     - What it does
   * - ``render_notes``
     - Notes, a melody or chords, in any of the four waveforms: each a
       frequency and a length, with a start, a vibrato and a gain if
       wanted. A note at one pitch is band-limited
   * - ``render_noise``
     - Noise of a colour, named or as a slope in dB per octave, in a band
       of frequencies if wanted
   * - ``render_stimulus``
     - One of the seven auditory stimuli SSTIM names: binaural, monaural
       and isochronic beats, amplitude and frequency modulation,
       modulated noise and spatial motion
   * - ``render_session``
     - A protocol of stimuli, in order, crossfaded
   * - ``render_sstim``
     - An SSTIM description another tool wrote, in Turtle
   * - ``sing``
     - A lyric sung to a score, in any language espeak-ng speaks
   * - ``sonify``
     - A series of numbers as a melody, a note a value, answering with
       the mapping it used
   * - ``music_theory``
     - The semitones and frequencies of a scale or a chord
   * - ``measure_audio``
     - The measurements above, of a sound file, one channel or two. In
       releases after 2.6.1, given what was asked for, it says whether the
       file is that

The two that write nothing, ``music_theory`` and ``measure_audio``, say
so to the client, which may then run them without asking. A render is
brought to an RMS of −20 dBFS, its peak kept below −1 dBFS, written in
16 bits and named for what was asked, so asking twice for the same
sound gives the same file. A sound longer than ten minutes is refused,
and so is a parameter out of range, with a message that says which and
why.

Asked for a 10 Hz binaural beat on a 200 Hz carrier, for ten seconds,
the server answers:

.. code-block:: json

   {
     "file": "/Users/you/Music/renders/stimulus-593c904e5d55.wav",
     "seconds": 10.0,
     "sample_rate": 44100,
     "peak_dbfs": -16.99,
     "rms_dbfs": -20.0,
     "channels": [
       {"strongest_hz": 195.0, "loudness_moves_hz": null,
        "loudness_depth": 0.0},
       {"strongest_hz": 205.0, "loudness_moves_hz": null,
        "loudness_depth": 0.0}
     ]
   }

Checking code the agent wrote
-----------------------------

An agent often writes a script for another tool, such as PsychoPy or a
browser experiment, and the sound comes from there. The script can run
without an error and make another sound. In releases after 2.6.1,
``measure_audio`` takes the file and what was asked for, and names what
differs. For a file whose ears were exchanged:

.. code-block:: json

   {
     "path": "beat.wav",
     "asked": {"seconds": 2, "tone_left_hz": 200, "tone_right_hz": 210}
   }

the answer has, beside the measurements:

.. code-block:: json

   {
     "asked": "the ears are swapped; left tone: 210 Hz, not 200 Hz; right tone: 200 Hz, not 210 Hz"
   }

An agent with a command line can do the same without the server:
:ref:`music check <music-check>`.

The same tools in Python
------------------------

The tools are the methods of :class:`music.mcp.Tools`, which a program can
use without a client, and without the ``mcp`` extra:

.. code-block:: python

   from music.mcp import Tools

   tools = Tools(out="renders")
   answer = tools.render_stimulus(
       "binaural_beats", duration=10,
       parameters={"carrier_freq": 200, "beat_freq": 10})
   assert [channel["strongest_hz"] for channel in answer["channels"]] == [
       195.0, 205.0]
   chord = tools.music_theory("chord", "major", tonic_hz=220)
   assert chord["semitones"] == [0, 4, 7]

:func:`music.mcp.measure` measures a sound that is an array rather than a
file, whatever made it:

.. code-block:: python

   import music
   from music.mcp import measure

   pulses = music.isochronic_tones(carrier_freq=200, pulse_rate=4,
                                   duration=4)
   (channel,) = measure(pulses, 44100)["channels"]
   assert channel["loudness_moves_hz"] == 4

With SSTIM's server
-------------------

`SSTIM <https://w3id.org/sstim>`_'s own MCP server looks up its terms,
compares its releases and validates descriptions; this one renders
them. Together an agent can find the term for a stimulus, render it,
write its description with ``describe=True`` and have SSTIM's server
validate it. SSTIM's server needs no install:

.. code-block:: console

   claude mcp add --transport http sstim https://sstim-mcp.netlify.app/mcp

SSTIM's `guide for agents <https://w3c-cg.github.io/sstim/agents/>`_
says what else it offers, and :doc:`sstim` what a description holds.

Things to ask
-------------

- "Render a 10 Hz binaural beat on a 200 Hz carrier for a minute, and
  check each ear's frequency."
- "Make a session: five minutes of pink noise at 4 Hz, then a 6 Hz
  isochronic tone, crossfaded over ten seconds, and describe it in
  SSTIM."
- "Sonify this year's monthly rainfall, a note a month, in D dorian."
- "Sing 'Frère Jacques' in French."
- "Measure this file: does its loudness move, and how fast?"

A stimulus is described, not prescribed. The server tells the agent to
make no claim about what a sound does to a listener, and the package
makes none: it is not a medical device.

Reference
---------

.. currentmodule:: music.mcp

None of these is exported at the top level: import them from
``music.mcp``.

.. autoclass:: Tools
   :members:

.. autofunction:: measure

.. autofunction:: level

Limits and levels
~~~~~~~~~~~~~~~~~

.. autodata:: MAX_SECONDS

.. autodata:: MAX_EVENTS

.. autodata:: RMS_DB

.. autodata:: PEAK_DB

.. autodata:: DEFAULT_FOLDER
