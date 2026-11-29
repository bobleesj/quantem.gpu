"""Check physical operator sign and gain independently of image appearance."""
import numpy as np
from quantem.gpu.dpc import integrate


def test_known_gradient_recovers_positive_scalar_with_unit_gain():
    row, col = np.mgrid[:64, :80]
    expected = np.cos(2*np.pi*row/64) + .5*np.cos(4*np.pi*col/80)
    grad_row = -2*np.pi/64*np.sin(2*np.pi*row/64)
    grad_col = -2*np.pi/80*np.sin(4*np.pi*col/80)
    result = integrate(grad_row, grad_col)
    np.testing.assert_allclose(result, expected, atol=5e-7)
    np.testing.assert_allclose(integrate(-grad_row, -grad_col), -expected, atol=5e-7)


def test_constant_and_transverse_fields_do_not_invent_scalar_contrast():
    row, col = np.mgrid[:64, :64]
    np.testing.assert_allclose(integrate(np.ones((64, 64)), np.ones((64, 64))), 0, atol=1e-7)
    # This field has only divergence-free transverse Fourier components.
    transverse_row = np.cos(2*np.pi*col/64)
    transverse_col = np.sin(2*np.pi*row/64)
    np.testing.assert_allclose(integrate(transverse_row, transverse_col), 0, atol=1e-7)


def test_screening_preserves_sign_for_forced_rotation_and_exchanged_axes():
    from quantem.gpu.screening.workflow import _dpc_phase
    row, col = np.mgrid[:32, :64]
    phase = np.cos(2*np.pi*row/32) + np.sin(2*np.pi*col/64)
    grad_row = -2*np.pi/32*np.sin(2*np.pi*row/32)
    grad_col = 2*np.pi/64*np.cos(2*np.pi*col/64)
    for angle in (0, 37, 170, 350):
        radians = np.deg2rad(angle)
        detector_row = np.cos(radians)*grad_row + np.sin(radians)*grad_col
        detector_col = -np.sin(radians)*grad_row + np.cos(radians)*grad_col
        for flipped in (False, True):
            source = (detector_col, detector_row) if flipped else (detector_row, detector_col)
            result = _dpc_phase(*source, angle, flipped)
            np.testing.assert_allclose(result, phase, atol=1e-6)


def test_gradients_on_a_gpu_are_integrated_there_to_the_same_image():
    import pytest
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(0)
    grad_row, grad_col = rng.normal(size=(2, 96, 128)).astype(np.float32)
    host = integrate(grad_row, grad_col)
    device = integrate(cp.asarray(grad_row), cp.asarray(grad_col))
    assert isinstance(device, cp.ndarray) and device.dtype == cp.float32
    np.testing.assert_allclose(cp.asnumpy(device), host, atol=2e-6 * float(np.abs(host).max()))


def test_center_of_mass_masks_empty_frames_without_origin_spike():
    from quantem.gpu.dpc import center_of_mass

    data = np.zeros((4, 4, 16, 16), dtype=np.uint16)
    data[:, :, 8, 9] = 100
    data[0, 1, :, :] = 0
    data[2, 3, :, :] = 0
    com_row, com_col = center_of_mass(data)
    assert com_row.dtype == np.float32 and com_col.dtype == np.float32
    np.testing.assert_allclose(com_row, 0.0, atol=1e-6)
    np.testing.assert_allclose(com_col, 0.0, atol=1e-6)

    # All-empty dataset returns zeros without NaN.
    empty_r, empty_c = center_of_mass(np.zeros((3, 3, 8, 8), dtype=np.uint16))
    np.testing.assert_array_equal(empty_r, 0.0)
    np.testing.assert_array_equal(empty_c, 0.0)


def test_integrate_zeroes_even_nyquist_and_supports_neumann_boundary():
    import pytest

    row, col = np.mgrid[:32, :32]
    checker_row = ((-1.0) ** row).astype(np.float32)
    checker_col = ((-1.0) ** col).astype(np.float32)
    np.testing.assert_allclose(integrate(checker_row, np.zeros_like(checker_row)), 0.0, atol=1e-7)
    np.testing.assert_allclose(integrate(np.zeros_like(checker_col), checker_col), 0.0, atol=1e-7)

    # Neumann mirror padding recovers a smooth non-periodic potential without wrap-around.
    expected = (0.2 * row - 0.15 * col).astype(np.float32)
    expected -= expected.mean()
    grad_row = np.full((32, 32), 0.2, dtype=np.float32)
    grad_col = np.full((32, 32), -0.15, dtype=np.float32)
    recovered = integrate(grad_row, grad_col, boundary="neumann")
    assert recovered.shape == (32, 32) and recovered.dtype == np.float32
    corr = float(np.corrcoef(recovered.ravel(), expected.ravel())[0, 1])
    assert corr > 0.999
    with pytest.raises(ValueError, match="boundary"):
        integrate(grad_row, grad_col, boundary="invalid")
