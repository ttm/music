"""A bell that sounds like a bell: the Twenty All Over on struck bells.

A note on a sine or triangle table sounds like an organ, because its
partials are the harmonics of one fundamental and keep one envelope.
A struck bell is neither. Each of its partials is a mode of the bell
shell, at its own frequency, and each dies away at its own rate.

The partials stand at the ideal tuning Lehr gives [1]_, the ratios
5:10:12:15:20 from the hum to the nominal, here as ratios to the
strike note (the prime). The decay times are this example's choice,
not a measurement of one bell: they let the hum, the prime and the
tierce ring on for many seconds after the blow, as [2]_ describes
them doing, while the quint and the nominal fade within a few. Each
is a T60, the time for that partial to fall by 60 dB, a factor of
1000 in amplitude, so its envelope is ``exp(-ln(1000) * t / T60)``.

=============  ======  ==============
partial        ratio   decay time (s)
=============  ======  ==============
hum            0.5     52
prime          1.0     16
tierce         1.2     16
quint          1.5     6
nominal        2.0     3
=============  ======  ==============

The partials are taken at equal amplitude, scaled by their number:
what separates them in time is the decay, not a chosen level. The
last tenth of a rendered strike is tapered to zero with a raised
cosine, so a tail can be overlapped or joined without a click at
its end; the exponential decay comes before that.

The bells are tuned by ``music.bell_tuning``, the rule of
*Tintinnalogia*, with the tenor's prime at E4. The peal is the
Twenty All Over on five bells, rung from rounds and back into
rounds, with 0.45 s between blows and each strike's tail ringing on
under the next. This writes bells.wav.

References
----------
.. [1] Lehr, A. (1986). Partial groups in the bell sound. *The
       Journal of the Acoustical Society of America*, 79(6),
       2000-2011. Reproduced at https://www.hibberts.co.uk/?p=1841
.. [2] Hibbert, W. (2022). Basic principles of bell tuning. *The
       Sound of Bells*. https://hibberts.co.uk/?p=657
"""

import numpy as np

import music

#: (name, ratio to the strike note, T60 in seconds): the ratios Lehr's
#: [1]_, the decay times chosen.
PARTIALS = (
    ("hum", 0.5, 52.0),
    ("prime", 1.0, 16.0),
    ("tierce", 1.2, 16.0),
    ("quint", 1.5, 6.0),
    ("nominal", 2.0, 3.0),
)

def strike(strike_freq, duration=3.0, sample_rate=None):
    """One struck bell, at the given strike note (its prime).

    The sound is the five partials of ``PARTIALS``, each a sine at
    ``ratio * strike_freq`` under ``exp(-ln(1000) * t / T60)``, at
    equal amplitude scaled by their number, tapered to zero over
    the last tenth so the rendered tail ends cleanly.
    """
    rate = (music.get_sample_rate() if sample_rate is None
            else sample_rate)
    partials = [
        music.note(strike_freq * ratio, duration=duration,
                   waveform_table=music.WAVEFORM_SINE,
                   sample_rate=rate)
        for _name, ratio, _t60 in PARTIALS
    ]
    n = len(partials[0])
    t = np.arange(n) / rate
    sound = np.zeros(n)
    for partial, (_name, _ratio, t60) in zip(partials, PARTIALS):
        sound += partial * np.exp(-np.log(1000.0) * t / t60)
    sound /= len(PARTIALS)
    if n:
        taper = max(1, n // 10)
        sound[-taper:] *= 0.5 * (
            1 + np.cos(np.pi * np.arange(taper) / taper))
    return sound


TENOR = 329.63                      # E4, the tenor's prime, in hertz
BELLS = music.bell_tuning(5, tenor=TENOR)  # treble to tenor
BLOW = 0.45                         # seconds between blows
TAIL = 4.0                          # seconds of each strike rendered

peals = music.Peals(nelements=5)
peals.twenty_all_over()
rows = peals.act("twenty_all_over", BELLS)
rows.append(rows[0])                # and back into rounds

# A bell is restruck once a row, so its five strikes are rendered
# once each and rung from the cache at every blow.
rate = music.get_sample_rate()
strikes = {freq: strike(freq, duration=TAIL, sample_rate=rate)
           for freq in BELLS}
blows = [freq for row in rows for freq in row]
tail_samples = len(strikes[BELLS[0]])
step = int(round(BLOW * rate))
sound = np.zeros((len(blows) - 1) * step + tail_samples)
for index, freq in enumerate(blows):
    start = index * step
    sound[start:start + tail_samples] += strikes[freq]
sound = music.normalize_mono(sound)

music.write_wav_mono(sound, "bells.wav")
print(f"bells.wav: the Twenty All Over on five bells, "
      f"{len(rows)} rows, {len(sound) / rate:.1f} s")
