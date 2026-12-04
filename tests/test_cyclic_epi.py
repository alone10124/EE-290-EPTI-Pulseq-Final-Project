"""The cyclic EPI sequence script, its recon script and the run config, without KomaMRI."""

import numpy as np
import pytest
from pypulseq.supported_labels_rf_use import get_supported_labels

from conftest import REPO, load_script
from mrtools import config
from mrtools.seq.checks import check_sequence

seq_script = load_script("sequences/scripts/cyclic_epi.py", "cyclic_epi_seq")
recon_script = load_script("recon/cyclic_epi.py", "cyclic_epi_recon")
FOV = (0.22, 0.22)


@pytest.fixture(scope="module")
def cyc_cfg():
    return config.load(REPO / "configs" / "cyclic_epi.toml")


def adc_lines(seq, n):
    """k-space and time since excitation of every ADC sample, as [shot, echo, sample] arrays (one slice, no dummy)."""
    k, _, t_exc, _, t_adc = seq.calculate_kspace()
    t_adc, t_exc = np.asarray(t_adc), np.asarray(t_exc)
    t_rel = t_adc - t_exc[np.searchsorted(t_exc, t_adc, side="right") - 1]
    return k[0].reshape(n, n, n), k[1].reshape(n, n, n), t_rel.reshape(n, n, n)


def test_config(cyc_cfg):
    assert cyc_cfg.general["sequence"] == cyc_cfg.general["recon"] == "cyclic_epi"
    assert cyc_cfg.hardware.ncoils == 32 and cyc_cfg.simulation["ncoils"] == 8
    assert cyc_cfg.sim_seq_path.name == "cyclic_epi_sim.seq"


def test_all_slices_pass_checks_with_four_trids(cyc_cfg):
    protocol = {k: v for k, v in cyc_cfg.sequence.items() if k != "sim_slices"}
    protocol |= dict(matrix=(16, 16), echoes_per_segment=4)             # full matrix: see the scanner .seq instead
    seq = seq_script.build_sequence(cyc_cfg.hardware, **protocol)
    report = check_sequence(seq, cyc_cfg.hardware, "cyclic_epi")
    assert report.ok, str(report)
    assert len(seq.definitions["SlicePositions"]) == round(protocol["slab"] / protocol["slice_thickness"])
    trid_id = get_supported_labels().index("TRID") + 1
    trids = {v[0] for v in seq.label_set_library.data.values() if v[1] == trid_id}
    assert trids == {1, 2, 3, 4}                    # prep, readout groups (ADC / dummy), spoiler; 5 only for subsets


def test_segments_differ_only_in_amplitude(cyc_cfg):
    """GE pge2: every instance of a TRID segment has the same blocks, durations and gradient shapes."""
    protocol = {k: v for k, v in cyc_cfg.sequence.items() if k != "sim_slices"}
    seq = seq_script.build_sequence(cyc_cfg.hardware,
                                    **(protocol | dict(matrix=(16, 16), slab=12e-3, echoes_per_segment=4)))

    def shape(g):
        if g is None:
            return None
        return (g.type, round(g.delay, 9), round(g.rise_time, 9), round(g.flat_time, 9), round(g.fall_time, 9))

    segments = {}
    for i in seq.block_events:
        b = seq.get_block(i)
        labels = getattr(b, "label", None) or {}
        labels = labels.values() if isinstance(labels, dict) else labels
        tid = [lab.value for lab in labels if lab.label == "TRID"]
        if tid:
            segments.setdefault(int(tid[0]), []).append([])
            current = segments[int(tid[0])][-1]
        current.append((round(b.block_duration, 9), b.rf is not None, b.adc is not None,
                        shape(b.gx), shape(b.gy), shape(b.gz)))
    assert set(segments) == {1, 2, 3, 4}
    n_slices = len(np.atleast_1d(seq.definitions["SlicePositions"]))
    assert len(segments[2]) == 16 * n_slices * 4                        # shots x slices x groups per shot
    for tid, instances in segments.items():
        assert all(inst == instances[0] for inst in instances), f"TRID {tid}: instances differ"


def test_rows_cycle_with_one_te_per_echo(hw):
    n = 16
    seq = seq_script.build_sequence(hw, fov=FOV, matrix=(n, n), slices=[20])
    d = seq.definitions
    kx, ky, t = adc_lines(seq, n)
    rows = (np.arange(n)[:, None] + np.arange(n)[None, :]) % n             # [shot, echo]
    assert np.allclose(ky.mean(-1) * FOV[1], rows - n / 2, atol=1e-6)      # shot s, echo j reads row (s + j) mod n
    assert np.allclose(np.ptp(ky, axis=-1), 0, atol=1e-6)                 # no ky motion during a line
    assert np.all(np.diff(kx[:, 0], axis=-1) > 0) and np.all(np.diff(kx[:, 1], axis=-1) < 0)

    te = t.mean(-1)                                                        # [shot, echo], center of each line
    assert d["WrapDelay"] == 0
    assert np.allclose(te, d["TE"] + np.arange(n) * d["EchoSpacing"], atol=1e-7)  # one TE per echo, all shots


def test_slice_subset_keeps_shot_period(hw):
    full = seq_script.build_sequence(hw, matrix=(16, 16), slab=12e-3)
    sub = seq_script.build_sequence(hw, matrix=(16, 16), slab=12e-3, slices=[2])
    assert sub.definitions["ShotPeriod"] == pytest.approx(full.definitions["ShotPeriod"])
    assert sub.duration()[0] == pytest.approx(full.duration()[0])
    assert full.duration()[0] == pytest.approx(17 * full.definitions["ShotPeriod"])  # 16 shots + 1 dummy


@pytest.mark.parametrize("echo_times", ["seq", "ge"])
def test_recon_recovers_t2s_and_b0(hw, echo_times, t2s_tol=1e-3, b0_tol=0.05):
    """Signal from the sequence's own trajectory and sample times with a known T2* and B0 (KomaMRI's sign:
    +df Hz -> exp(-i 2 pi df t)), 4 coils -> sort, ESPIRiT combination, fit. Every row of an echo is at one
    TE, so the fit is exact. "ge": the samples come as GE plays them, with pge2's gaps between segments, and the fit
    uses EchoTimesGE."""
    n, per_segment = 32, 8
    seq = seq_script.build_sequence(hw, fov=FOV, matrix=(n, n), fat_sat=False, slices=[20],
                                    echoes_per_segment=per_segment)
    kx, ky, t = adc_lines(seq, n)
    if echo_times == "ge":
        t = t + (1 + np.arange(n)[None, :, None] // per_segment) * seq_script.GE_SEGMENT_GAP
    kx, ky, t = kx.ravel(), ky.ravel(), t.ravel()
    grid = (np.arange(n) - n // 2) * FOV[0] / n
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    disk = xx ** 2 + (yy / 0.8) ** 2 < 0.08 ** 2
    t2s = np.where(xx > 0, 0.03, 0.06)
    b0 = 20 + 300 * yy                                                     # Hz
    angles = np.arange(4) * np.pi / 2
    sens = np.stack([np.exp(-((xx - 0.1 * np.cos(a)) ** 2 + (yy - 0.1 * np.sin(a)) ** 2) / 0.02) * np.exp(1j * a)
                     for a in angles])
    p = np.flatnonzero(disk)
    decay = np.exp(np.outer(t, -1 / t2s.ravel()[p] - 2j * np.pi * b0.ravel()[p]))
    phase = np.exp(-2j * np.pi * (np.outer(kx, xx.ravel()[p]) + np.outer(ky, yy.ravel()[p])))
    signal = (decay * phase) @ sens.reshape(4, -1)[:, p].T                 # [samples, coils]

    d = seq.definitions
    te = np.asarray(d["EchoTimesGE" if echo_times == "ge" else "EchoTimes"], float)
    assert np.allclose(np.asarray(d["EchoTimes"]), d["TE"] + np.arange(n) * d["EchoSpacing"])
    images = recon_script.combine(recon_script.sort_kspace(signal, 1, n, n), "espirit")[0]
    fit = recon_script.fit_maps(images, te)
    m = recon_script.interior(disk) & fit["support"]
    assert m.sum() > 200
    assert np.median(np.abs(fit["t2s"][m] - t2s[m]) / t2s[m]) < t2s_tol
    assert np.median(np.abs(fit["b0_hz"][m] - b0[m])) < b0_tol
