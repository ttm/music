"""The package's mark is the knot of its equation, and a sound draws it."""

import itertools
import pathlib
import re

import numpy as np
import pytest

import music

LOGO = pathlib.Path(__file__).parent.parent / "docs/_static/logo.svg"

#: The middle of the disc, the size of the knot, half the width of its
#: strand, and the gap beside a part that passes over another, in the units
#: of the SVG, whose y grows downwards. Points are complex numbers, x + iy.
MIDDLE, SIZE, HALF, GAP = 256 + 256j, 69, 27, 13

THIRD = 2 * np.pi / 3

#: x is sin t (1 + 4 cos t), so the strand meets itself on the axis at plus
#: and minus this. The other two crossings are this one, turned.
CROSSING = np.arccos(-1 / 4)


def _strand(t):
    """The middle of the strand, from the first two partials."""
    x = np.sin(t) + 2 * np.sin(2 * t)
    y = 2 * np.cos(2 * t) - np.cos(t)
    return MIDDLE + SIZE * (x - 1j * y)


def _near(points, t):
    """How far each point is from the part of the strand at the times t."""
    return np.abs(points[:, None] - _strand(t)).min(axis=1)


def _drawn(points, logo):
    """Whether each point is inside an outline: it then turns around it."""
    inside = np.zeros(len(points), dtype=bool)
    paths = re.findall(r'<path d="M([-C\d. ]+)Z"'
                       r'(?: transform="rotate\((\d+) 256 256\)")?/>', logo)
    assert len(paths) == logo.count("<path") == 3
    s = np.linspace(0, 1, 10, endpoint=False)
    for path, turn in paths:
        numbers = np.array(re.findall(r"-?[\d.]+", path), dtype=float)
        pen = numbers[::2] + 1j * numbers[1::2]
        a, b, c, d = (pen[k:len(pen) - 3 + k:3, None] for k in range(4))
        outline = ((1 - s)**3 * a + 3 * (1 - s)**2 * s * b
                   + 3 * (1 - s) * s**2 * c + s**3 * d).ravel()
        outline = MIDDLE + (outline - MIDDLE) * np.exp(
            1j * np.radians(float(turn or 0)))
        seen = outline - points[:, None]
        turned = np.angle(np.roll(seen, -1, axis=1) / seen).sum(axis=1)
        inside |= np.abs(turned) > np.pi
    return inside


@pytest.fixture
def logo():
    if not LOGO.exists():
        pytest.skip("the source distribution does not carry the images")
    return LOGO.read_text()


def test_the_ink_of_the_mark_is_where_its_equation_puts_the_strand(logo):
    # The third partial is the height of the strand. Where it meets itself,
    # the part at plus CROSSING is the higher, and passes over.
    assert -np.sin(3 * CROSSING) > 0 > -np.sin(-3 * CROSSING)
    grid = np.arange(2.5, 512, 5)
    points = (grid + 1j * grid[:, None]).ravel()
    ink = np.zeros(len(points), dtype=bool)
    edge = np.zeros(len(points), dtype=bool)
    for start in -CROSSING + THIRD * np.arange(3):
        # From one crossing where it passes under to the next, less the gap
        # beside the part that passes over it at either end.
        strand = _near(points, start + np.linspace(0, THIRD, 301))
        over = _near(points, start + 2 * CROSSING + np.append(
            np.linspace(-.3, .3, 101), THIRD + np.linspace(-.3, .3, 101)))
        ink |= (strand < HALF) & (over > HALF + GAP)
        # A quarter of a unit is 1/2000 of the mark's width.
        edge |= (np.abs(strand - HALF) < .25) | (
            np.abs(over - HALF - GAP) < .25)
    assert ink.sum() > 2000
    np.testing.assert_array_equal(_drawn(points, logo)[~edge], ink[~edge])


def test_a_stereo_sound_draws_the_strand():
    def partial(k, phase=0.):
        return music.note_with_phase(100 * k, .01, phase, music.WAVEFORM_SINE,
                                     sample_rate=48000)

    left = partial(1) + 2 * partial(2)
    right = 2 * partial(2, np.pi / 2) - partial(1, np.pi / 2)
    turn = 2 * np.pi * np.arange(480) / 480
    np.testing.assert_allclose(MIDDLE + SIZE * (left - 1j * right),
                               _strand(turn), atol=.25)


def test_the_picture_of_a_link_shows_the_mark_as_it_is(logo):
    image = pytest.importorskip("PIL.Image")
    from tools.social_preview import MARK

    left, top, width = MARK
    with image.open(LOGO.with_name("social-preview.png")) as picture:
        shown = np.asarray(picture.convert("RGB"))
    shown = shown[top:top + width, left:left + width]
    # The middle of each pixel, in the units of the SVG.
    y, x = (np.mgrid[:width, :width] + .5) * 512 / width
    points = (x + 1j * y).ravel()
    ground, ink = (list(bytes.fromhex(colour))
                   for colour in re.findall(r'fill="#(\w{6})"', logo))
    for colour, inside in (
            (ink, _drawn(points, logo)),
            (ground, (np.abs(points - MIDDLE) < 256) & ~_drawn(points, logo))):
        # A pixel on an edge mixes two colours: leave out those with a
        # neighbour on the other side, or none.
        inside = np.pad(inside.reshape(width, width), 1)
        clear = np.all([np.roll(inside, step, (0, 1)) for step in
                        itertools.product((-1, 0, 1), repeat=2)], axis=0)
        clear = clear[1:-1, 1:-1]
        assert clear.sum() > 1000
        assert (shown[clear] == colour).all(), (
            "the mark has changed: run tools/social_preview.py, and upload "
            "its picture again as the repository's social preview")
