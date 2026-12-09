"""The GE P-file reader (mrtools.recon.pfile) on a synthetic file with the tv6 layout."""

import struct

import numpy as np
import pytest

from mrtools.recon import pfile

NX, NY, SLOTS = 4, 3, 5


def write_pfile(path, signal, n_coils=1, header=1000):
    """signal [n_coils, slots, ny, nx] complex ints -> file: header, then per coil an empty slot and, per slot, a zero
    baseline frame followed by the views."""
    frames = np.zeros((n_coils, SLOTS + 1, NY + 1, NX, 2), "<i2")
    frames[:, 1:, 1:, :, 0], frames[:, 1:, 1:, :, 1] = signal.real, signal.imag
    with open(path, "wb") as f:
        f.write(struct.pack("<fi", 30.0, header) + bytes(header - 8))
        f.write(frames.tobytes())


def test_load_returns_acquisition_order(tmp_path):
    sig = (np.arange(2 * SLOTS * NY * NX).reshape(2, SLOTS, NY, NX) + 1j * np.arange(2 * SLOTS * NY * NX, 0, -1)
           .reshape(2, SLOTS, NY, NX)).astype(np.complex64)
    write_pfile(tmp_path / "P.7", sig, n_coils=2)
    out, info = pfile.load(tmp_path / "P.7", NX, NY, SLOTS)
    assert info["n_coils"] == 2 and info["full_scale"] == 32767 and info["peak"] == np.abs(
        [sig.real, sig.imag]).max()
    assert out.shape == (SLOTS * NY * NX, 2)
    assert np.array_equal(out[:, 1].reshape(SLOTS, NY, NX), sig[1])        # slot, view, sample


def test_wrong_shape_is_an_error(tmp_path):
    write_pfile(tmp_path / "P.7", np.ones((1, SLOTS, NY, NX), np.complex64))
    with pytest.raises(ValueError, match="do not fit"):
        pfile.load(tmp_path / "P.7", NX + 1, NY, SLOTS)
