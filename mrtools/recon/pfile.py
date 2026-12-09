"""Read raw data from a GE P-file written by the TOPPE v6 (tv6) interpreter, as ``cyclic2ge.m`` sets it up.

The result has the same layout as the simulator's ``raw.npz`` (``signal [n_adc_samples, n_coils]``, every ADC sample in
acquisition order), so the recon scripts don't care where the data came from.

What was checked (against ``P18432.7``, a 64 x 64, 10-slice cyclic EPI scan; header revision 30.0, one receive channel):
bytes 0-3 are the header revision (float32) and bytes 4-7 the byte offset of the data (int32, 228020 there). After the
header the file is int16 pairs (real, imaginary). tv6 stores ``maxView = ny`` readouts per "slice" slot plus one
leading all-zero baseline frame (``ny + 1`` frames of ``nx`` samples), and the data start with one all-zero slot, so
``n_slots + 1`` slots in all. The sizes match exactly, and sorting the data as in ``recon/cyclic_epi.py`` gives images.

Not checked (no such file at hand): other header revisions (the offset's position may differ), int32 data (extended
dynamic range) and more than one receive channel. The coils are assumed to be stored one after another, each with
all of its frames (TOPPE's ``loadpfile`` returns ``[nFID, ncoils, nSlots, ...]`` for this layout). ``load`` raises if
the file size doesn't fit the expected shape.

Adapted from the layout notes in the team's ``recon_cyclic_epi.m`` (Charlie, 2026-12) and ``toppe.utils.loadpfile``.
"""

import struct

import numpy as np


def load(path, nx, ny, n_slots, point_size=2):
    """Raw data of a (shot, slice) scan, in acquisition order.

    ``n_slots``: number of readout trains stored (``ny * n_slices`` for cyclic EPI: one per shot and slice).
    ``point_size``: bytes per real or imaginary value (2: int16; 4: int32 for extended dynamic range).

    Returns ``(signal, info)``: ``signal`` complex64 ``[n_slots * ny * nx, n_coils]``; ``info`` holds ``peak`` (largest
    |real| or |imag| value), ``full_scale`` (the largest value the integer type holds) and ``n_coils``.
    """
    with open(path, "rb") as f:
        blob = f.read()
    rev, off_data = struct.unpack("<fi", blob[:8])
    if not 0 < off_data < len(blob):
        raise ValueError(f"{path}: data offset {off_data} (header revision {rev}) is not inside the file; "
                         "this header layout isn't supported")
    dtype = {2: "<i2", 4: "<i4"}[point_size]
    values = np.frombuffer(blob, dtype=dtype, offset=off_data)
    per_coil = (n_slots + 1) * (ny + 1) * nx * 2                     # +1 slot, +1 baseline frame per slot
    n_coils, rest = divmod(values.size, per_coil)
    if rest or n_coils == 0:
        raise ValueError(f"{path}: {values.size} values after the header do not fit {n_slots} slots x {ny} views x "
                         f"{nx} samples (+ the baseline frames and the empty first slot) of {point_size}-byte "
                         "complex samples; check the matrix, the number of slices and the point size")
    data = values.reshape(n_coils, n_slots + 1, ny + 1, nx, 2)[:, 1:, 1:]      # drop the empty slot and baselines
    signal = (data[..., 0] + 1j * data[..., 1]).astype(np.complex64)           # [coil, slot, view, sample]
    signal = signal.transpose(1, 2, 3, 0).reshape(-1, n_coils)
    info = dict(peak=float(np.abs(data).max()), full_scale=float(2 ** (8 * point_size - 1) - 1), n_coils=n_coils,
                header_revision=rev)
    return signal, info
