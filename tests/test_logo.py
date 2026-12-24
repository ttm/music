"""The package's mark is drawn from an equation, and its samples lie on it."""

import pathlib
import re

import numpy as np
import pytest

LOGO = pathlib.Path(__file__).parent.parent / "docs/_static/logo.svg"

#: Where the drawing puts the equation: its first zero, its period and its
#: amplitude, in the units of the SVG, whose y grows downwards.
LEFT, BASE, PERIOD, AMPLITUDE = 100, 272, 156, 148


def _drawn(x):
    """BASE - AMPLITUDE * |sin(pi * (x - LEFT) / PERIOD)|"""
    return BASE - AMPLITUDE * np.abs(np.sin(np.pi * (x - LEFT) / PERIOD))


@pytest.fixture
def logo():
    if not LOGO.exists():
        pytest.skip("the source distribution does not carry the images")
    return LOGO.read_text()


def test_the_curve_of_the_mark_is_the_sine_it_is_said_to_be(logo):
    path = re.search(r'<path d="([^"]+)"', logo).group(1)
    pen, curves = np.array([LEFT, BASE], dtype=float), []
    for numbers in re.findall(r"C([\d. ]+)", path):
        rest = np.array(numbers.split(), dtype=float).reshape(3, 2)
        curves.append(np.vstack([pen, rest]))
        pen = rest[-1]
    assert len(curves) == 4
    assert pen.tolist() == [LEFT + 2 * PERIOD, BASE]
    t = np.linspace(0, 1, 101)[:, None]
    for a, b, c, d in curves:
        x, y = ((1 - t)**3 * a + 3 * (1 - t)**2 * t * b
                + 3 * (1 - t) * t**2 * c + t**3 * d).T
        # A quarter of a unit is 1/2000 of the mark's width.
        np.testing.assert_allclose(y, _drawn(x), atol=.25)


def test_the_samples_of_the_mark_lie_on_its_curve(logo):
    heads = np.array(re.findall(r'cx="(\d+)" cy="(\d+)" r="30"', logo),
                     dtype=float)
    assert heads[:, 0].tolist() == [LEFT + k * PERIOD / 2 for k in range(5)]
    np.testing.assert_allclose(heads[:, 1], _drawn(heads[:, 0]), atol=1e-9)
