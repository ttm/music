:og:description: Synthesize a test signal in the browser with music, a Python package for sound synthesis: set a glide and a vibrato, hear the sound, see its pitch and its spectrum, and take the code, the WAV file and the pitch at every sample.
:og:title: Synthesize a sound in the browser with Python

Playground
==========

A sound whose pitch is known at every sample, computed here, in the
browser, by the package itself. Set the glide and the vibrato, and the
code below takes the numbers. What runs is that code, as it is shown, so
a copy of it computes the same sound on your machine after ``pip install
music``.

.. raw:: html

   <form class="playground" data-worker="_static/playground-worker.js">
     <div class="playground-controls">
       <label>Start <output></output>
         <input type="range" name="start" min="55" max="880" step="1" value="220" data-unit="Hz"></label>
       <label>End <output></output>
         <input type="range" name="end" min="55" max="880" step="1" value="330" data-unit="Hz"></label>
       <label>Duration <output></output>
         <input type="range" name="seconds" min="1" max="4" step="0.5" value="4" data-unit="s"></label>
       <label>Vibrato rate <output></output>
         <input type="range" name="vibrato_rate" min="0.5" max="12" step="0.5" value="5" data-unit="Hz"></label>
       <label>Vibrato depth <output></output>
         <input type="range" name="vibrato_depth" min="0" max="3" step="0.1" value="0.5" data-sign="±" data-unit="semitones"></label>
       <label>Waveform
         <select name="waveform">
           <option selected>sawtooth</option><option>square</option>
           <option>triangle</option><option>sine</option>
         </select></label>
     </div>
     <p class="playground-actions">
       <button type="submit">Compute the sound</button>
       <button type="button" name="copy">Copy the code</button>
       <span role="status" class="playground-status">The first run downloads Python for the browser, about 10 MB, from jsDelivr, and music from PyPI.</span>
     </p>
     <div class="playground-result" hidden>
       <audio class="sound" controls aria-label="the sound computed"></audio>
       <figure>
         <figcaption>Pitch at every sample: hertz against seconds</figcaption>
         <canvas data-plot="pitch" role="img"></canvas>
       </figure>
       <figure>
         <figcaption>Spectrum of the whole sound: decibels, from its strongest partial, against hertz</figcaption>
         <canvas data-plot="spectrum" role="img"></canvas>
       </figure>
       <p>Download <a data-file="test_signal.wav" download="test_signal.wav">the sound (WAV)</a>
          or <a data-file="test_signal_f0.csv" download="test_signal_f0.csv">its pitch at every sample (CSV)</a>.</p>
     </div>
   </form>
   <noscript><p>The controls need JavaScript. The code below runs without them.</p></noscript>
   <script src="_static/playground.js" defer></script>

The code
--------

.. code-block:: python

   import numpy as np
   import music
   from music.core.synths.frequency_path import bandlimited_frequency_path

   start = 220
   end = 330
   seconds = 4
   vibrato_rate = 5
   vibrato_depth = 0.5
   waveform = "sawtooth"

   rate = music.get_sample_rate()
   t = np.arange(int(seconds * rate)) / rate
   glide = start * (end / start) ** (t / seconds)
   vibrato = vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t)
   path = glide * 2 ** (vibrato / 12)
   sound = bandlimited_frequency_path(path, waveform=waveform)

   music.write_wav_mono(sound / 2, "test_signal.wav", normalize=False)
   np.savetxt("test_signal_f0.csv", np.column_stack([t, path]), fmt="%.9f",
              delimiter=",", header="time_s,f0_hz", comments="")

The equation
------------

With :math:`f_0` the start, :math:`f_1` the end, :math:`T` the duration,
:math:`r` the vibrato's rate and :math:`d` its depth in semitones, the
pitch is

.. math::

   f(t) = f_0 \left(\frac{f_1}{f_0}\right)^{t/T}
          2^{\,d \sin(2 \pi r t) / 12}

and the sound is the waveform's harmonics on the phase that pitch
integrates to, each fading out as it nears the Nyquist frequency:

.. math::

   \varphi(t) = 2 \pi \int_0^t f(\tau) \, d\tau, \qquad
   s(t) = \sum_k a_k \, w\big(k f(t)\big) \sin\big(k \varphi(t)\big)

The sound is halved before it is written, since a band-limited sawtooth or
square rings past ±1 where it jumps. The CSV file holds the truth to check
a pitch tracker against, a row a sample: :doc:`recipes/test_signals` goes
on from there.

Nothing you set here leaves your browser. It fetches Python, as
`Pyodide <https://pyodide.org/>`_, from jsDelivr and the package from
PyPI, and only when you ask for a sound.
