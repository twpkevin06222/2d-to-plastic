import numpy as np

from img2print.mesh import units


def test_mm_m_round_trip() -> None:
    v = np.random.default_rng(0).normal(size=(50, 3))
    assert np.allclose(units.mm_to_m(units.m_to_mm(v)), v)
    assert units.m_to_mm(np.array([0.08]))[0] == 80


def test_axis_round_trip_and_directions() -> None:
    v = np.random.default_rng(1).normal(size=(50, 3))
    assert np.allclose(units.zup_to_yup(units.yup_to_zup(v)), v)
    assert np.allclose(units.yup_to_zup(np.eye(3)), [[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    # glTF up (+Y) becomes print up (+Z); glTF front (+Z) becomes print front (-Y)
    assert np.linalg.det(units.Y_UP_TO_Z_UP) == 1  # a rotation, not a mirror
