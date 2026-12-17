import numpy as np
import pytest

from .. import Asinh, Grid, Linear, Log


@pytest.mark.parametrize("scale", [Linear(), Log(), Asinh(0.3)])
def test_values_span_the_range_exactly(scale):
    grid = Grid(0.5, 7.0, 9, scale)
    values = grid.values()
    assert values[0] == 0.5
    assert values[-1] == 7.0
    assert np.all(np.diff(values) > 0)
    np.testing.assert_allclose(scale.forward(values), grid.coordinates())


@pytest.mark.parametrize("scale", [Linear(), Log(), Asinh(0.3)])
def test_scale_inverse_undoes_forward(scale):
    values = np.geomspace(0.01, 100, 50)
    np.testing.assert_allclose(scale.inverse(scale.forward(values)), values)


def test_spacing():
    np.testing.assert_allclose(Grid(0, 4, 5).values(), [0, 1, 2, 3, 4])
    np.testing.assert_allclose(Grid(1, 100, 3, Log()).values(), [1, 10, 100])
    asinh = Grid(0, 100, 64, Asinh(1)).values()
    # Asinh spacing is fine at the bottom and coarse at the top.
    assert np.diff(asinh)[0] < np.diff(asinh)[-1] / 10


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"start": 1, "stop": 1}, "greater than start"),
        ({"start": 2, "stop": 1}, "greater than start"),
        ({"start": 0, "stop": 1, "num": 1}, "at least 2"),
        ({"start": 0, "stop": 1, "scale": Log()}, "above zero"),
    ],
)
def test_invalid_grid(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Grid(**kwargs)


def test_invalid_asinh_width():
    with pytest.raises(ValueError, match="positive"):
        Asinh(0)


def test_grids_are_hashable_values():
    assert Grid(0, 1, 4) == Grid(0, 1, 4)
    assert hash(Grid(0, 1, 4, Asinh(2))) == hash(Grid(0, 1, 4, Asinh(2)))
