"""Reconstruct data from the cyclic EPI sequence (sequences/scripts/cyclic_epi.py): one image per echo, then T2* and B0.

    python recon/cyclic_epi.py configs/cyclic_epi.toml      # simulated: reads out/cyclic_epi_sim/raw.npz
    python recon/cyclic_epi.py configs/cyclic_epi_ge.toml   # scanned on the GE MR750w: reads a P-file

Which data: ``reconstruction.seq`` / ``reconstruction.raw`` in the config, by default what the simulator wrote. A raw
file ending in ``.7`` is a GE P-file (``mrtools.recon.pfile``: written by the TOPPE v6 interpreter, as set up by the
team's cyclic2ge.m), anything else the simulator's ``raw.npz``; both give every ADC sample in acquisition order.
Options: ``reconstruction.coil_combine`` = "espirit" or "rss" (magnitude only, so no B0 map; with one receive channel
the image is used as is); ``reconstruction.echo_times`` = "seq" (the echo times as written in the .seq: simulated data)
or "ge" (as the GE interpreter plays them, with its gaps between segments: scanner data); ``reconstruction.point_size``
(P-files: bytes per real or imaginary value, 2 = int16, the default); ``reconstruction.plot_slices`` = "all" (default) or
a list of slice indices (0 = most inferior, as ``sequence.slices``) to show in the figures. Every slice is still
reconstructed and saved.

Steps, per slice:
1. Sort the ADC samples into [shot, echo, coil, kx] and reverse kx on odd echoes (negative readout lobes).
2. Regroup by echo: echo j of shot s is ky row (s + j) mod ny, so echo j from all shots is a full k-space.
3. Inverse FFT per coil and combine the coils (ESPIRiT maps from echo 0, which has the most signal and no late rows).
4. Fit each pixel: |I_j| = |S0| exp(-TE_j / T2*) (log-linear, magnitude-weighted) and B0 from the phase change between
   echoes two apart, with the echo times TE_j from the .seq [DEFINITIONS] (``EchoTimes`` or ``EchoTimesGE``; older
   files: TE + j * EchoSpacing). Two apart, not consecutive: odd and even echoes are read with opposite readout
   polarity, and on the scanner their phases differ by a constant (~0.8 rad in P18432: consecutive-echo phase steps
   alternate between -0.7 and +0.9 rad) that consecutive pairs would take for off-resonance.

Also, for comparison: the regular single-shot EPI image of each slice. Shot 0 never wraps: its echo j reads row j, so
its ny echoes are one ordinary EPI k-space (bottom to top), with the usual EPI effects the cyclic echo images avoid:
B0 distortion and T2* blur along y, and, on the scanner, an N/2 ghost from the odd/even phase difference (not
corrected). Its effective TE is that of the echo at ky = 0 (echo ny/2).

Every gap between readout lobes lasts as long as the wrap blip, so all rows of echo j are at the same TE (``WrapDelay``
= 0) and no delay-aware solve is needed (the draft's, cyclic_epi_draft/recon_cyclic_epi.py, is not used). Older .seq
files with short blips have ``WrapDelay`` > 0: their rows after the wrap are treated as on time.

B0 sign: KomaMRI precesses an off-resonance of +df Hz as exp(-i 2 pi df t) (see mrtools.sim.phantom), so the phase
*decreases* with TE where B0 is positive: B0 = -(phase change per echo) / (2 pi EchoSpacing). The same sign is assumed
for scanner data; check it on the first scan. B0 is unambiguous for |B0| < 1 / (4 EchoSpacing) (~180 Hz at the
1.37 ms echo spacing of configs/cyclic_epi.toml).

Writes ``recon.npz`` (``echo_images`` [slice, echo, y, x], ``te``, ``s0``, ``t2s`` (s), ``b0_hz``, ``support``,
``epi_images`` [slice, y, x], ``epi_te``; slices in increasing z), ``recon.png`` and ``decay.png``: next to the raw data
for simulated data, in ``out/<run>/`` for a P-file. If the data came from the simulator (``truth.npz``),
the figure compares echo 0 with the image an ideal Cartesian scan with this sequence's contrast would give
(``ideal_signal``: T1 steady state at the shot period; fat kept, see there; built from the simulator's spins
with ``mrtools.sim.phantom.reference``) and the fitted maps with the phantom's T2* and B0, and prints the errors.

T2* and B0 fitting adapted from the team's draft recon_cyclic_epi.py (``fit_maps``, 2026-11); changes: B0 sign as
above, B0 in Hz, slices and coils.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pypulseq as pp
import sigpy as sp

from mrtools import config
from mrtools.recon import pfile
from mrtools.recon.coils import coil_combine, espirit_maps
from mrtools.sim import phantom

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def sort_kspace(signal, n_slices, nx, ny):
    """ADC samples ``[n_shots * n_slices * ny * nx, n_coils]`` (acquisition order) -> k-space
    ``[slice, echo, coil, ky, kx]``, slices in acquisition order.

    The sequence loops shot -> slice -> echo -> sample; shot s, echo j is row (s + j) mod ny. Odd echoes were read with
    a negative readout gradient, so their samples are reversed to put kx in increasing order.
    """
    n_coils = signal.shape[1]
    d = np.asarray(signal, dtype=np.complex64).reshape(ny, n_slices, ny, nx, n_coils)   # [shot, slice, echo, kx, coil]
    d = d.transpose(1, 0, 2, 4, 3).copy()                                               # [slice, shot, echo, coil, kx]
    d[:, :, 1::2] = d[:, :, 1::2, :, ::-1]
    k = np.empty((n_slices, ny, n_coils, ny, nx), np.complex64)
    shots = np.arange(ny)
    for j in range(ny):
        k[:, j, :, (shots + j) % ny] = d[:, :, j].transpose(1, 0, 2, 3)                 # [row, slice, coil, kx]
    return k


def combine(kspace, method="espirit"):
    """k-space ``[slice, echo, coil, ky, kx]`` -> images ``[slice, echo, y, x]``.

    ``"espirit"``: SENSE-1 combination with ESPIRiT maps estimated from each slice's echo 0 (complex, keeps the phase).
    ``"rss"``: root-sum-of-squares (magnitude only). One coil: the complex image as is (nothing to combine).
    """
    out = np.empty(kspace.shape[:2] + kspace.shape[3:], np.complex64)
    for z, k in enumerate(kspace):
        coil_images = sp.ifft(k, axes=(-2, -1))                                          # [echo, coil, y, x]
        if k.shape[1] == 1:
            out[z] = coil_images[:, 0]
        elif method == "rss":
            out[z] = np.sqrt((np.abs(coil_images) ** 2).sum(axis=1))
        elif method == "espirit":
            maps = espirit_maps(k[0])
            out[z] = np.stack([coil_combine(img, maps) for img in coil_images])
        else:
            raise ValueError(f"unknown coil_combine method {method!r}")
    return out


def regular_epi_kspace(kspace):
    """The single-shot EPI k-space of shot 0, ``[slice, 1, coil, ky, kx]``, from the sorted ``[slice, echo, coil, ky,
    kx]``: shot 0's echo j sits in row j of echo j's k-space (row (s + j) mod ny with s = 0)."""
    rows = np.arange(kspace.shape[1])
    return kspace[:, rows, :, rows, :].transpose(1, 2, 0, 3)[:, None]                # [slice, 1, coil, ky, kx]


def fit_maps(images, te, threshold=0.1):
    """Per-pixel fit of echo images ``[echo, y, x]`` at echo times ``te`` (s).

    Returns ``s0`` (complex, at TE = 0), ``t2s`` (s; 0 outside the support or where the fit gives no decay), ``b0_hz``
    (``None`` for magnitude images) and ``support`` (mean magnitude > ``threshold`` x its maximum).

    T2*: weighted least squares of log|I| = log|S0| - TE / T2*, weights |I|^2 (late, noisy echoes count less).
    B0: angle of sum_j I_{j+2} conj(I_j) over the echo pairs two apart (same readout polarity, see the module doc),
    divided by -2 pi * their spacing (KomaMRI sign, see the module doc). Pairs with different spacings (GE segment gaps)
    are summed per spacing and the rates averaged, weighted by the magnitude of each sum.
    """
    mag = np.abs(images).astype(float) + 1e-12
    support = mag.mean(0) > threshold * mag.mean(0).max()
    w = mag ** 2
    t = te[:, None, None]
    log = np.log(mag)
    sw, st, stt = w.sum(0), (w * t).sum(0), (w * t * t).sum(0)
    sl, stl = (w * log).sum(0), (w * t * log).sum(0)
    r2s = -(sw * stl - st * sl) / (sw * stt - st ** 2 + 1e-30)
    log_s0 = (sl + r2s * st) / sw
    t2s = np.where(support & (r2s > 0), 1 / np.maximum(r2s, 1e-9), 0.0)
    if np.iscomplexobj(images):
        pairs = images[2:] * np.conj(images[:-2])
        dts = te[2:] - te[:-2]
        num = den = 0.0
        for dt in np.unique(np.round(dts, 7)):                                         # one sum per spacing
            c = pairs[np.isclose(dts, dt, atol=1e-7)].sum(0)
            num, den = num + np.abs(c) * np.angle(c) / dt, den + np.abs(c)
        rate = num / np.maximum(den, 1e-30)                                            # rad/s of phase change
        b0_hz = np.where(support, -rate / (2 * np.pi), 0.0)
        s0 = np.exp(log_s0) * np.exp(1j * (np.angle(images[0]) - rate * te[0]))
    else:
        b0_hz, s0 = None, np.exp(log_s0)
    return dict(s0=np.where(support, s0, 0), t2s=t2s, b0_hz=b0_hz, support=support)


def ideal_signal(spins, coil_rss, definitions, te0):
    """Each spin's signal in an ideal scan with this sequence's contrast, for the "expected" image: echo 0
    (``te0``) in the T1 steady state of spoiled excitations every ``ShotPeriod`` with ``FlipAngle``, shaded by the
    receive coils (``coil_rss``). Without those definitions (older .seq files): fully relaxed.

    Steady state of a spoiled gradient echo: M = M0 sin(a) (1 - E1) / (1 - cos(a) E1), E1 = exp(-TR / T1).

    Fat is kept even with fat-sat on: the phantom puts each slice's spins on a single z plane, so the z spoiler after
    the fat-sat pulse can't dephase anything and the simulated fat is not suppressed (checked: fat signal with/without
    fat-sat = 1.00 for spins on one plane, 0.53 for spins spread over +-1 mm). With a phantom that has thickness,
    multiply by ``~spins.is_fat`` when ``definitions["FatSat"]`` is set.
    """
    w = spins.rho * np.exp(-te0 / spins.t2s) * coil_rss
    if "ShotPeriod" in definitions and "FlipAngle" in definitions:
        a = np.deg2rad(float(definitions["FlipAngle"]))
        e1 = np.exp(-float(definitions["ShotPeriod"]) / spins.t1)
        w = w * np.sin(a) * (1 - e1) / (1 - np.cos(a) * e1)
    return w


def interior(mask, n=2):
    """``mask`` eroded by ``n`` pixels (drops partial-volume edges)."""
    m = mask.copy()
    for _ in range(n):
        m &= np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    return m


def compare_with_truth(images, fits, truth, j):
    """Errors against the simulator's ground truth for slice ``j`` of ``truth``: NRMSE of echo 0 vs the expected
    image, and median |error| of T2* (ms) and B0 (Hz) inside the head (eroded by 2 pixels)."""
    expected = truth["expected"][j]
    head = truth["rho"][j] > 0
    mag = np.abs(images[0])
    scale = (mag[head] @ expected[head]) / (mag[head] @ mag[head])                   # least-squares intensity match
    nrmse = np.sqrt(np.mean((scale * mag - expected)[head] ** 2) / np.mean(expected[head] ** 2))
    m = interior(head) & fits["support"] & (fits["t2s"] > 0)
    err = dict(nrmse=nrmse, scale=scale, mask=m,
               t2s_ms=np.median(np.abs(fits["t2s"] - truth["t2s"][j])[m]) * 1e3,
               t2s_rel=np.median(np.abs(fits["t2s"] - truth["t2s"][j])[m] / truth["t2s"][j][m]))
    if fits["b0_hz"] is not None:
        err["b0_hz"] = np.median(np.abs(fits["b0_hz"] - truth["b0_hz"][j])[m])
    return err


def plot(images, epi, epi_te, fits, te, positions, truth, path, maps_path, label):
    """Two figures, one row per slice. Returns the errors against ``truth`` per slice (empty without truth).

    ``path`` (images): the regular EPI image (shot 0), four cyclic echo images and, with ``truth`` (simulated data),
    echo 0's expected image and the difference. ``maps_path`` (fitted maps): T2* and B0 and, with ``truth``, the
    phantom's maps and the fit errors."""
    n_echo = images.shape[1]
    show = [0, n_echo // 4, n_echo // 2, n_echo - 1]
    n = len(images)
    fig, axes = plt.subplots(n, 7 if truth is not None else 5, figsize=(3.2 * (7 if truth is not None else 5), 3.4 * n),
                             squeeze=False)
    fig_m, axes_m = plt.subplots(n, 6 if truth is not None else 2, figsize=(3.6 * (6 if truth is not None else 2), 3.4 * n),
                                 squeeze=False)
    errors = []

    def panel(f, ax, img, title, cmap="gray", lim=(None, None), bar=False):
        h = ax.imshow(img, cmap=cmap, origin="lower", vmin=lim[0], vmax=lim[1])
        ax.set_title(title, fontsize=9)
        if bar:
            f.colorbar(h, ax=ax, fraction=0.046)

    for i, (img, fit, z) in enumerate(zip(images, fits, positions)):
        row, mrow = axes[i], axes_m[i]
        where = f"z = {z*1e3:.1f} mm, {label}\n"
        panel(fig, row[0], np.abs(epi[i]), where + f"regular EPI (shot 0), TE {epi_te*1e3:.1f} ms",
              lim=(0, np.abs(epi[i]).max()))
        vmax = np.abs(img[0]).max()
        for c, e in enumerate(show):
            panel(fig, row[1 + c], np.abs(img[e]), f"cyclic echo {e}, TE {te[e]*1e3:.1f} ms", lim=(0, vmax))
        t2s_ms = np.where(fit["support"], fit["t2s"] * 1e3, np.nan)
        b0 = None if fit["b0_hz"] is None else np.where(fit["support"], fit["b0_hz"], np.nan)
        if truth is None:
            panel(fig_m, mrow[0], t2s_ms, where + "T2* fit (ms)", "viridis", (0, 120), bar=True)
            if b0 is not None:
                lim = max(60.0, float(np.nanpercentile(np.abs(b0), 98))) if np.isfinite(b0).any() else 60.0
                panel(fig_m, mrow[1], b0, "B0 fit (Hz)", "RdBu_r", (-lim, lim), bar=True)
            continue
        j = int(np.argmin(np.abs(truth["slice_positions"] - z)))
        err = compare_with_truth(img, fit, truth, j)
        errors.append(err)
        ev = truth["expected"][j].max()
        panel(fig, row[5], truth["expected"][j], f"expected (ideal scan), TE {te[0]*1e3:.1f} ms", lim=(0, ev))
        panel(fig, row[6], np.abs(err["scale"] * np.abs(img[0]) - truth["expected"][j]),
              f"|echo 0 - expected|, NRMSE {err['nrmse']:.1%}", cmap="magma", lim=(0, 0.5 * ev))
        head = truth["rho"][j] > 0
        true_t2s = np.where(head, truth["t2s"][j] * 1e3, np.nan)
        panel(fig_m, mrow[0], t2s_ms, where + f"T2* fit (ms), median error {err['t2s_ms']:.1f} ms ({err['t2s_rel']:.1%})",
              "viridis", (0, 120), bar=True)
        panel(fig_m, mrow[1], true_t2s, "T2* truth (ms)", "viridis", (0, 120), bar=True)
        panel(fig_m, mrow[2], np.where(err["mask"], t2s_ms - true_t2s, np.nan), "T2* fit - truth (ms), interior",
              "RdBu_r", (-10, 10), bar=True)
        if b0 is not None:
            true_b0 = np.where(head, truth["b0_hz"][j], np.nan)
            blim = max(60.0, 10 * np.ceil(np.nanmax(np.abs(true_b0)) / 10))         # colour range: the whole map
            panel(fig_m, mrow[3], b0, f"B0 fit (Hz), median error {err['b0_hz']:.2f} Hz", "RdBu_r", (-blim, blim), bar=True)
            panel(fig_m, mrow[4], true_b0, "B0 truth (Hz)", "RdBu_r", (-blim, blim), bar=True)
            panel(fig_m, mrow[5], np.where(err["mask"], b0 - true_b0, np.nan), "B0 fit - truth (Hz), interior",
                  "RdBu_r", (-2, 2), bar=True)
    for f, ax, p in ((fig, axes, path), (fig_m, axes_m, maps_path)):
        for a in ax.ravel():
            a.axis("off")
        f.tight_layout()
        f.savefig(p, dpi=90, bbox_inches="tight")
        plt.close(f)
    return errors


def plot_decay(images, fits, te, truth, positions, path):
    """Signal vs TE at three pixels spanning the fitted T2* range (first slice), with the fitted curve."""
    img, fit = images[0], fits[0]
    t2s = fit["t2s"]
    ok = fit["support"] & (t2s > 0)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for q in (10, 50, 90):
        y, x = np.unravel_index(np.argmin(np.where(ok, np.abs(t2s - np.percentile(t2s[ok], q)), np.inf)), t2s.shape)
        pts, = ax.semilogy(te * 1e3, np.abs(img[:, y, x]), "o", ms=3)
        label = f"({y},{x}): T2* fit {t2s[y, x]*1e3:.0f} ms"
        if truth is not None:
            j = int(np.argmin(np.abs(truth["slice_positions"] - positions[0])))
            label += f", truth {truth['t2s'][j][y, x]*1e3:.0f} ms"
        ax.semilogy(te * 1e3, np.abs(fit["s0"][y, x]) * np.exp(-te / t2s[y, x]), "-", color=pts.get_color(), label=label)
    ax.set_xlabel("TE (ms)")
    ax.set_ylabel("|signal|")
    ax.set_title("T2* decay (points: echo images, lines: fit)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def load_raw(path, nx, ny, n_slices, point_size=2):
    """ADC samples ``[n_samples, n_coils]`` in acquisition order, from the simulator's ``raw.npz`` or a GE P-file
    (``.7``). For a P-file, prints how close the largest sample comes to the integer range (receive gain)."""
    if Path(path).suffix != ".7":
        return np.load(path)["signal"]
    signal, info = pfile.load(path, nx, ny, ny * n_slices, point_size=point_size)
    print(f"P-file {config.display_path(path)}: {info['n_coils']} receive channel(s), largest sample "
          f"{info['peak']:.0f} of {info['full_scale']:.0f} ({info['peak'] / info['full_scale']:.1%} of full scale)")
    if info["peak"] >= 0.99 * info["full_scale"]:
        part = np.maximum(np.abs(signal.real), np.abs(signal.imag))
        print(f"  {int((part >= 0.99 * info['full_scale']).sum())} values within 1% of full scale, "
              f"{int((part >= info['full_scale'] - 1).sum())} at the limit. Many at the limit: the receive gain was too "
              "high and the data are clipped. None at the limit: the peak only comes close.")
    return signal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="run config, e.g. configs/cyclic_epi.toml or configs/cyclic_epi_ge.toml")
    cfg = config.load(parser.parse_args(argv).config)
    opts = cfg.reconstruction
    method = opts.get("coil_combine", "espirit")
    scanner = cfg.recon_raw.suffix == ".7"
    out = config.REPO / "out" / cfg.run if scanner else cfg.recon_raw.parent

    seq = pp.Sequence()
    seq.read(str(cfg.recon_seq))
    d = seq.definitions
    nx, ny = (int(v) for v in d["MatrixSize"])
    positions = np.atleast_1d(d["SlicePositions"])          # acquisition order
    which = opts.get("echo_times", "seq")
    key = {"seq": "EchoTimes", "ge": "EchoTimesGE"}[which]
    te = (np.asarray(d[key], float) if key in d
          else float(d["TE"]) + np.arange(ny) * float(d["EchoSpacing"]))   # .seq files from before EchoTimes
    print(f"{config.display_path(cfg.recon_seq)}: {nx} x {ny}, {len(positions)} slice(s); echo times: {which} "
          f"({key if key in d else 'TE + j * EchoSpacing'})")
    print(f"{ny} echoes, TE {te[0]*1e3:.2f} to {te[-1]*1e3:.1f} ms; "
          f"rows after the wrap {float(d.get('WrapDelay', 0))*1e6:.0f} us late (treated as on time)")

    signal = load_raw(cfg.recon_raw, nx, ny, len(positions), opts.get("point_size", 2))
    kspace = sort_kspace(signal, len(positions), nx, ny)
    if kspace.shape[2] == 1:
        method = "1 channel"
    images = combine(kspace, method)
    # regular EPI (display only): root-sum-of-squares. ESPIRiT maps estimated from the distorted EPI data itself mask
    # out the region where B0 compresses or stretches the image, which shows as a black hole, not as distortion.
    epi = combine(regular_epi_kspace(kspace), "rss" if method == "espirit" else method)[:, 0]
    epi_te = te[ny // 2]                                    # shot 0 crosses ky = 0 at echo ny/2
    order = np.argsort(positions)                           # acquisition order -> increasing z
    images, epi, positions = images[order], epi[order], positions[order]
    slice_ids = np.atleast_1d(d.get("SliceIndices", np.arange(len(positions)))).astype(int)[order]   # 0 = most inferior
    wanted = opts.get("plot_slices", "all")
    shown = np.arange(len(positions)) if wanted == "all" else np.flatnonzero(np.isin(slice_ids, wanted))
    if not len(shown):
        raise ValueError(f"plot_slices {wanted} matches none of the slices in the data, {slice_ids.tolist()}")
    fits = [fit_maps(img, te) for img in images]
    out.mkdir(parents=True, exist_ok=True)
    stack = lambda key: np.stack([f[key] for f in fits]) if fits[0][key] is not None else np.array([])  # noqa: E731
    np.savez(out / "recon.npz", echo_images=images, te=te, slice_positions=positions, s0=stack("s0"),
             t2s=stack("t2s"), b0_hz=stack("b0_hz"), support=stack("support"), epi_images=epi, epi_te=epi_te)

    fov = np.atleast_1d(d["FOV"])[:2]
    truth = None if scanner else phantom.reference(out / "truth.npz", fov, (nx, ny),
                                                    lambda s, rss: ideal_signal(s, rss, d, te[0]))
    sub = [fits[i] for i in shown]
    errors = plot(images[shown], epi[shown], epi_te, sub, te, positions[shown], truth, out / "recon.png", out / "maps.png",
                  f"slice {slice_ids[shown[0]]}, {method}" if len(shown) == 1 else method)
    plot_decay(images[shown], sub, te, truth, positions[shown], out / "decay.png")
    positions = positions[shown] if truth is not None else positions    # errors exist for the plotted slices only
    for z, e in zip(positions, errors):
        b0 = f", B0 median error {e['b0_hz']:.2f} Hz" if "b0_hz" in e else ""
        print(f"z = {z*1e3:.1f} mm: echo 0 NRMSE vs expected image {e['nrmse']:.1%}; "
              f"T2* median error {e['t2s_ms']:.2f} ms ({e['t2s_rel']:.1%}){b0}")
    if truth is None:
        for z, f in zip(positions, fits):
            ok = f["support"] & (f["t2s"] > 0)
            b0 = f", median B0 {np.median(f['b0_hz'][f['support']]):.1f} Hz" if f["b0_hz"] is not None else ""
            print(f"z = {z*1e3:.1f} mm: {int(f['support'].sum())} pixels in the support, "
                  f"median T2* {np.median(f['t2s'][ok])*1e3:.1f} ms{b0}" if ok.any() else "no support")
    print(f"wrote {config.display_path(out)}/recon.npz, recon.png (images), maps.png (T2* and B0) and decay.png")


if __name__ == "__main__":
    main()
