"""Figures for the cyclic EPI paper (paper/, the Overleaf project), from the recon outputs in out/.

    python figures/paper_figures.py            # all figures -> paper/figures/*.pdf
    python figures/paper_figures.py sequence maps   # only some

Figures and the runs they read (run each with python main.py configs/<run>.toml first):
    sequence    schematic only (no data): ky-t sampling of cyclic EPI and the y gradient of one shot
    distortion  out/cyclic_epi_128_sim/   (128 x 128, B0 x3.5): regular EPI vs cyclic echo vs ideal, and echo images
    maps        out/cyclic_epi_b0x1_128_sim/ (128 x 128, B0 x1): T2* and B0 maps vs truth, and decay curves
    scan        out/cyclic_epi_ge/        (GE MR750w, 64 x 64, 1 channel): echo images, regular EPI, T2* and B0 maps

Colours: categorical lines use the dataviz reference palette's first slots (blue, orange, aqua; validated with its
validate_palette.js, light mode: all checks pass, orange/aqua below 3:1 contrast, so every line is direct-labeled).
Maps: one sequential colormap (viridis) for T2*, a diverging one with a neutral midpoint (RdBu_r) for B0 and errors.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pypulseq as pp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from mrtools.sim import phantom  # noqa: E402
from recon.cyclic_epi import ideal_signal, interior  # noqa: E402

OUT = REPO / "paper" / "figures"
SERIES = ["#257de0", "#f47230", "#00b894"]          # dataviz reference palette, categorical slots 1-3
TEXT2 = "#666666"
FOV = (0.22, 0.22)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300})


def show(ax, img, title, cmap="gray", vmin=None, vmax=None):
    """Image panel without axes; returns the image handle (for a colorbar)."""
    h = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower", interpolation="nearest")
    ax.set_title(title, pad=3)
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return h


def colorbar(fig, h, ax, label):
    cb = fig.colorbar(h, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(label, labelpad=2)
    cb.outline.set_visible(False)
    return cb


def load_run(run):
    """recon.npz, truth maps on the recon grid and the sim .seq's definitions of a simulated run."""
    out = REPO / "out" / f"{run}_sim"
    r = dict(np.load(out / "recon.npz"))
    seq = pp.Sequence()
    seq.read(str(REPO / "sequences" / f"{run}_sim.seq"))
    n = r["echo_images"].shape[-1]
    return r, out, seq.definitions, n


def truth_at(out, defs, n, te, b0_phase=True):
    """Ground-truth maps and the ideal image (magnitude) at echo time ``te`` (s) with the sequence's contrast: an
    instantaneous Cartesian scan at ``te``. With ``b0_phase`` each spin also carries its off-resonance phase at ``te``,
    so the ideal image has the intravoxel dephasing any scan at that TE has, but no distortion."""
    def weight(s, rss):
        w = ideal_signal(s, rss, defs, te)
        return w * np.exp(-2j * np.pi * s.df_hz * te) if b0_phase else w
    return phantom.reference(out / "truth.npz", FOV, (n, n), weight)


def outline(mask):
    """Outer boundary of a head mask (holes filled), for a contour."""
    from scipy.ndimage import binary_fill_holes
    return binary_fill_holes(mask).astype(float)


# ----------------------------------------------------------------------------------------------------------------------
def fig_sequence():
    """(a) ky-t diagram, N = 8: every shot's lines; three shots highlighted; echo 2 boxed (a full k-space).
    (b) G_y of shot 2: prephaser, blips, wrap-around blip; every gap as long as the wrap blip."""
    N, shots_hl, jbox = 8, [0, 1, 2], 2
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.3))
    j = np.arange(N)
    for s in range(N):
        a.plot(j, (s + j) % N, "o", ms=3.2, color="#c8c8c8", zorder=1)
    for c, s in zip(SERIES, shots_hl):
        rows = (s + j) % N
        brk = np.where(np.diff(rows) < 0)[0]                      # the wrap
        segs = np.split(np.arange(N), brk + 1)
        for seg in segs:
            a.plot(j[seg], rows[seg], "-o", color=c, ms=4.5, lw=2, zorder=3, mec="white", mew=0.8)
        for k in brk:
            a.plot([k, k + 1], [rows[k], rows[k + 1]], "--", color=c, lw=1, zorder=2)
        a.annotate(f"shot {s}", (N - 1 + 0.25, rows[-1]), color="#191919", va="center", fontsize=7)
    a.add_patch(Rectangle((jbox - 0.4, -0.6), 0.8, N + 0.2, fill=False, ec="#191919", lw=1, zorder=4))
    a.text(jbox, N - 0.15, f"echo {jbox}:\nall ky lines", ha="center", va="bottom", fontsize=7)
    a.set_xlabel("echo index j (echo time TE$_j$)")
    a.set_ylabel("ky line r(s, j) = (s + j) mod N")
    a.set_xticks(j), a.set_yticks(j)
    a.set_xlim(-0.6, N + 0.9), a.set_ylim(-0.8, N + 1.2)
    a.set_title("(a) ky-t sampling, N = 8 (gray: other shots)", loc="left")

    # (b) G_y of shot s = 2 (schematic units: one blip area moves one line)
    s, dt = 2, 1.0
    t, g = [0.0], [0.0]

    def trap(area_lines, width):                     # trapezoid of given area, flat = width / 2
        ramp, flat = width / 4, width / 2
        amp = area_lines / (ramp + flat)
        t0 = t[-1]
        t.extend([t0 + ramp, t0 + ramp + flat, t0 + width])
        g.extend([amp, amp, 0.0])

    trap(-(N / 2 - s) * 0.25, 1.2)                   # prephaser: to line s (scaled for display)
    pre_end = t[-1]
    ro = 1.6
    lobe_starts = []
    for k in range(N):
        lobe_starts.append(t[-1])
        t.append(t[-1] + ro), g.append(0.0)          # readout lobe (G_y = 0)
        if k < N - 1:
            row, nxt = (s + k) % N, (s + k + 1) % N
            if nxt > row:
                trap(0.12, dt)                       # +1 line: the wrap waveform scaled by -1/(N - 1)
            else:
                trap(-0.12 * (N - 1), dt)            # wrap: -(N - 1) lines
    b.plot(t, g, color="#191919", lw=1.2)
    b.axhline(0, color="#c8c8c8", lw=0.6, zorder=0)
    for k, t0 in enumerate(lobe_starts):
        b.add_patch(Rectangle((t0 + 0.15, -0.05), ro - 0.3, 0.1, color=SERIES[0], alpha=0.25, lw=0))
        b.text(t0 + ro / 2, 0.12, str((s + k) % N), ha="center", fontsize=6.5, color=TEXT2)
    kw = (N - 1) - s                                  # gap index of the wrap
    tw = lobe_starts[kw] + ro + dt / 2
    b.annotate("wrap-around blip\n(-(N-1) lines)", (tw, -0.12 * (N - 1) / 0.75 * 0.6), (tw + 2.2, -0.75),
               fontsize=7, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6), va="center")
    b.annotate("+1-line blips: the wrap waveform\nscaled by -1/(N-1)", (lobe_starts[4] - dt / 2, 0.16),
               (lobe_starts[3] - 0.5, 0.8), fontsize=7, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
    b.annotate("prephaser to line s", (pre_end / 2, -0.3), (pre_end + 1.0, -0.55), fontsize=7, va="center",
               arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
    b.text(lobe_starts[0], 0.3, "ky line read by each lobe:", fontsize=6.5, color=TEXT2, va="bottom")
    b.set_ylim(-1.3, 1.1)
    b.set_yticks([]), b.set_xticks([])
    b.set_xlabel("time (shaded: readout lobes, all equally spaced)")
    b.set_ylabel("G$_y$ (a.u.)")
    b.set_title(f"(b) phase-encode gradient of shot {s}", loc="left")
    return fig


# ----------------------------------------------------------------------------------------------------------------------
def fig_distortion():
    """Regular EPI vs the cyclic echo at the same TE vs the ideal image (B0 x3.5, 128 x 128), with the ideal head
    outline on each; then cyclic echo images along the decay on one gray scale."""
    r, out, defs, n = load_run("cyclic_epi_128")
    te = r["te"]
    je = n // 2                                        # cyclic echo at the regular EPI's effective TE
    assert np.isclose(te[je], r["epi_te"], atol=1e-6), (te[je], r["epi_te"])
    t = truth_at(out, defs, n, te[je])
    ideal = t["expected"][0]
    epi, cyc = np.abs(r["epi_images"][0]), np.abs(r["echo_images"][0, je])
    head = t["rho"][0] > 0
    s_ideal = ideal[head].max()
    scale = lambda img: img * (img[head] @ ideal[head]) / (img[head] @ img[head])      # least-squares match
    epi, cyc = scale(epi), scale(cyc)
    b0 = t["b0_hz"][0]

    fig = plt.figure(figsize=(7.0, 3.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.12, 1], hspace=0.02)
    axs = top.subplots(1, 4)
    vmax = 1.0 * s_ideal
    panels = [(epi, f"regular EPI (shot 0)\nTE {r['epi_te'] * 1e3:.0f} ms"),
              (cyc, f"cyclic EPI, echo {je}\nTE {te[je] * 1e3:.0f} ms"),
              (ideal, f"ideal scan at\nTE {te[je] * 1e3:.0f} ms")]
    edge = outline(head)
    for ax, (img, title) in zip(axs, panels):
        show(ax, img, title, vmin=0, vmax=vmax)
        ax.contour(edge, [0.5], colors=[SERIES[1]], linewidths=0.7)
    h = show(axs[3], np.where(head, b0, np.nan), "B$_0$ (truth)", "RdBu_r", -120, 120)
    cb = top.colorbar(h, ax=axs[3], shrink=0.85, aspect=14, pad=0.02)
    cb.set_label("Hz", labelpad=1), cb.outline.set_visible(False)
    top.suptitle("orange: outline of the head in the ideal image; phase encoding is vertical", fontsize=7,
                 color=TEXT2, x=0.01, ha="left")

    pick = [0, n // 8, n // 4, n // 2, 3 * n // 4]
    ref = np.abs(r["echo_images"][0, 0])
    vmax2 = np.percentile(ref[head], 99)
    for ax, j in zip(bottom.subplots(1, 5), pick):
        show(ax, np.abs(r["echo_images"][0, j]), f"echo {j}\nTE {te[j] * 1e3:.0f} ms", vmin=0, vmax=vmax2)
    bottom.suptitle("cyclic EPI echo images, one gray scale", fontsize=7, color=TEXT2, x=0.01, ha="left")
    return fig


# ----------------------------------------------------------------------------------------------------------------------
def fig_maps():
    """T2* and B0 fits vs truth (B0 x1, 128 x 128) and the decay in three voxels."""
    r, out, defs, n = load_run("cyclic_epi_b0x1_128")
    te = r["te"]
    t = truth_at(out, defs, n, te[0])
    head = t["rho"][0] > 0
    m = interior(head) & r["support"][0] & (r["t2s"][0] > 0)
    show_mask = head & r["support"][0]
    t2_fit, t2_true = r["t2s"][0] * 1e3, t["t2s"][0] * 1e3
    b0_fit, b0_true = r["b0_hz"][0], t["b0_hz"][0]
    e_t2 = np.median(np.abs(t2_fit - t2_true)[m])
    e_b0 = np.median(np.abs(b0_fit - b0_true)[m])

    fig = plt.figure(figsize=(7.0, 3.5), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.75, 1], wspace=0.02)
    axs = left.subplots(2, 3)
    rows = [(t2_fit, t2_true, "T$_2^*$", "ms", "viridis", (20, 80), 10, e_t2),
            (b0_fit, b0_true, "B$_0$", "Hz", "RdBu_r", (-40, 40), 2, e_b0)]
    for i, (fit, true, name, unit, cmap, lim, elim, err) in enumerate(rows):
        show(axs[i, 0], np.where(show_mask, fit, np.nan), f"{name} fit", cmap, *lim)
        h = show(axs[i, 1], np.where(show_mask, true, np.nan), f"{name} truth", cmap, *lim)
        cb = left.colorbar(h, ax=axs[i, :2], shrink=0.75, pad=0.02, aspect=12)
        cb.set_label(unit, labelpad=1), cb.outline.set_visible(False)
        h = show(axs[i, 2], np.where(m, fit - true, np.nan), f"fit $-$ truth\n(median |error|\n{err:.2f} {unit})",
                 "RdBu_r", -elim, elim)
        cb = left.colorbar(h, ax=axs[i, 2], shrink=0.75, pad=0.02, aspect=12)
        cb.set_label(unit, labelpad=1), cb.outline.set_visible(False)

    # decay in one voxel of each tissue (T2* 61, 69, 58 ms): its brightest interior voxel with that true T2*
    ax = right.subplots()
    imgs = np.abs(r["echo_images"][0])
    for c, (tissue, val) in zip(SERIES, (("white matter", 61), ("gray matter", 69), ("CSF", 58))):
        cand = m & (np.abs(t2_true - val) < 0.5)
        iy, ix = np.unravel_index(np.argmax(np.where(cand, imgs[0], 0)), imgs[0].shape)
        y = imgs[:, iy, ix] / imgs[0, iy, ix]
        fit = np.abs(r["s0"][0, iy, ix]) * np.exp(-te / r["t2s"][0, iy, ix]) / imgs[0, iy, ix]
        ax.semilogy(te * 1e3, y, "o", ms=2.0, color=c, mec="none")
        ax.semilogy(te * 1e3, fit, "-", color=c, lw=0.9,
                    label=f"{tissue}: fit {t2_fit[iy, ix]:.1f}, truth {t2_true[iy, ix]:.0f} ms")
    ax.legend(loc="upper right", frameon=False, handlelength=1.2, borderaxespad=0.2)
    ax.set_xlabel("TE (ms)")
    ax.set_ylabel("|signal| / |signal at echo 0|")
    ax.set_xlim(0, te[-1] * 1e3 * 1.02)
    ax.set_ylim(top=3)
    ax.set_title("decay in one voxel per tissue\n(points: echo images, lines: fit)", loc="left")
    return fig


# ----------------------------------------------------------------------------------------------------------------------
def kspace_peak_ky(images):
    """ky line (relative to the center) where |k| peaks, per echo image [echo, y, x] (centered FFT)."""
    k = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(images, axes=(-2, -1))), axes=(-2, -1)))
    n = images.shape[-2]
    return np.array([np.unravel_index(kj.argmax(), kj.shape)[0] - n // 2 for kj in k])


def fig_scan(slice_index=5):
    """GE MR750w phantom scan, one slice: regular EPI and cyclic echo images, T2* and B0 maps, the mean decay and
    the drift of the k-space peak along ky with TE (a linear field gradient along y)."""
    r = dict(np.load(REPO / "out" / "cyclic_epi_ge" / "recon.npz"))
    te, imgs = r["te"], np.abs(r["echo_images"][slice_index])
    sup = r["support"][slice_index]
    fig = plt.figure(figsize=(7.0, 3.7), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.05], hspace=0.03)
    axs = top.subplots(1, 5)
    epi = np.abs(r["epi_images"][slice_index])
    show(axs[0], epi, f"regular EPI (shot 0)\nTE {r['epi_te'] * 1e3:.1f} ms", vmin=0, vmax=np.percentile(epi, 99.5))
    vmax = np.percentile(imgs[0], 99.5)
    for ax, j in zip(axs[1:], [0, 8, 16, 32]):
        show(ax, imgs[j], f"cyclic echo {j}\nTE {te[j] * 1e3:.1f} ms", vmin=0, vmax=vmax)

    b = bottom.subplots(1, 4, width_ratios=[1, 1, 1.3, 1.3])
    cut = lambda img: img[16:48, 16:48]                  # the object fills the central 32 x 32 pixels
    h = show(b[0], cut(np.where(sup, r["t2s"][slice_index] * 1e3, np.nan)), "T$_2^*$ fit (zoom 2x)", "viridis", 0, 120)
    cb = bottom.colorbar(h, ax=b[0], shrink=0.8, aspect=12, pad=0.02); cb.set_label("ms", labelpad=1)
    cb.outline.set_visible(False)
    b0 = r["b0_hz"][slice_index]
    lim = 10 * np.ceil(np.nanpercentile(np.abs(b0[sup]), 99) / 10)
    h = show(b[1], cut(np.where(sup, b0, np.nan)), "B$_0$ fit (zoom 2x)", "RdBu_r", -lim, lim)
    cb = bottom.colorbar(h, ax=b[1], shrink=0.8, aspect=12, pad=0.02); cb.set_label("Hz", labelpad=1)
    cb.outline.set_visible(False)

    sig = imgs[:, sup].mean(1)
    b[2].semilogy(te * 1e3, sig / sig[0], "o", ms=2.0, color=SERIES[0], mec="none")
    b[2].set_xlabel("TE (ms)")
    b[2].set_ylabel("|signal| / echo 0")
    b[2].set_title("mean over the object", loc="left")

    ky = kspace_peak_ky(r["echo_images"][slice_index])
    edge = np.abs(ky) >= imgs.shape[-2] // 2 - 1                  # peak at (or next to) the edge of k-space
    use = np.arange(len(te)) < (np.argmax(edge) if edge.any() else len(te))    # fit only until it gets there
    a, c = np.polyfit(te[use], ky[use], 1)
    b[3].plot(te * 1e3, ky, "o", ms=2.0, color=SERIES[0], mec="none")
    b[3].plot(te[use] * 1e3, a * te[use] + c, "-", color="#191919", lw=0.9)
    b[3].axhline(-imgs.shape[-2] // 2, color="#c8c8c8", lw=0.6, zorder=0)
    b[3].set_xlabel("TE (ms)")
    b[3].set_ylabel("ky (lines)")
    b[3].set_title(f"ky of the k-space peak\n(fit: {a * 1e-3:+.2f} lines/ms,\n= {a / 0.22 / 1e3:+.1f} Hz/mm along y)", loc="left")
    top.suptitle(f"slice {slice_index} (z = {r['slice_positions'][slice_index] * 1e3:.1f} mm), one receive channel; "
                 "the cyclic echoes share one gray scale", fontsize=7, color=TEXT2, x=0.01, ha="left")
    return fig


FIGURES = dict(sequence=fig_sequence, distortion=fig_distortion, maps=fig_maps, scan=fig_scan)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", default=list(FIGURES), help=f"figures to make (default: all): {list(FIGURES)}")
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        fig = FIGURES[name]()
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        print(f"wrote paper/figures/{name}.pdf (+ .png preview)")


if __name__ == "__main__":
    main()
