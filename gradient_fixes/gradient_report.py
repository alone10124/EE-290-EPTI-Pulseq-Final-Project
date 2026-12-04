"""Gradient safety report for a cyclic EPI build: the numbers Charlie pulled from ``seq.test_report()`` plus the ones
Sahir's ``mrtools/seq/checks.py`` does not compute (vector magnitudes, PNS, duty cycle).

Added for Charlie's 2026-12 feedback (scanner temperature/safety error on the MR750w). Nothing in ``mrtools`` is
changed; this module only reads a built sequence.

What it reports, for one "slot" (one shot of one slice, incl. its padding: the unit that repeats for the whole scan):

* per-axis max gradient (mT/m) and slew (T/m/s): what ``seq.test_report()`` prints as "Max gradient" / "Max slew rate";
* max |G| and max |dG/dt| of the gradient *vector*: ``test_report()``'s "Max absolute gradient / slew rate". A rotation
  (oblique prescription) keeps the vector length, so this is also the worst case any single *physical* axis can see;
* PNS, % of the stimulation threshold, with the IEC 60601-2-33 nerve model of ``tools/ge/PulCeq/matlab/+pge2/pns.m``
  (ported 1:1) and the MR750w XRMW coil constants from ``pge2.opts('xrmw')``. GE: > 80 % leaves Normal Mode, > 100 %
  exceeds First Level;
* duty cycle: fraction of the slot with any gradient on, and the RMS gradient per axis / vector. The coil heating
  scales roughly with Grms^2, so these compare variants (GE's actual thermal model is not public).

The per-slot numbers hold for the whole scan: every slot has the same structure, only the y prephaser and the position
of the wrap blip change, and the windows below include the largest prephaser (shot 0) and a shot with the wrap blip.
"""

from dataclasses import dataclass

import numpy as np

from mrtools.seq.checks import gradient_waveforms

# pge2.opts(..., 'xrmw'): MR750w, XRMW gradient coil
XRMW = dict(chronaxie=360e-6, rheobase=20.0, alpha=0.324, gmax=33.0, smax=120.0)   # s, T/m/s, 1, mT/m, T/m/s


def pns(g, dt, chronaxie=XRMW["chronaxie"], rheobase=XRMW["rheobase"], alpha=XRMW["alpha"], wt=(1.0, 1.0, 1.0)):
    """Port of ``pge2.pns``: PNS waveform in % of threshold. ``g`` is (3, n) in T/m on a uniform ``dt`` grid.

    Returns ``(pt, p)``: channel-combined PNS (n,) and per-channel PNS (3, n).
    """
    smin = rheobase / alpha                                       # T/m/s
    tau = np.arange(1, int(round(20 * chronaxie / dt)) + 1) * dt
    f = dt / smin * chronaxie / (chronaxie + tau) ** 2            # IEC 60601-2-33:2022 Eq. AA.21
    s = np.diff(g, axis=1) / dt
    n = g.shape[1]
    p = np.zeros((3, n))
    for ch in range(3):
        p[ch] = (wt[ch] * 100 * np.convolve(s[ch], f))[:n]
    return np.sqrt((p ** 2).sum(axis=0)), p


@dataclass
class GradReport:
    gmax_axis: np.ndarray      # mT/m, x/y/z
    smax_axis: np.ndarray      # T/m/s, x/y/z
    gmax_vec: float            # mT/m, max |G|
    smax_vec: float            # T/m/s, max |dG/dt|
    pns_max: float             # % of threshold (XRMW)
    duty: float                # fraction of the slot with any gradient on
    grms_axis: np.ndarray      # mT/m, RMS over a slot
    grms_vec: float            # mT/m

    def lines(self):
        f = lambda v: "/".join(f"{x:.1f}" for x in v)
        return [f"max gradient x/y/z      {f(self.gmax_axis)} mT/m",
                f"max slew x/y/z          {f(self.smax_axis)} T/m/s",
                f"max |G| (vector)        {self.gmax_vec:.1f} mT/m   (= worst physical axis at any obliquity)",
                f"max |dG/dt| (vector)    {self.smax_vec:.1f} T/m/s",
                f"PNS (XRMW model)        {self.pns_max:.0f} % of threshold (GE: >80 % leaves Normal Mode)",
                f"gradient-on duty cycle  {100 * self.duty:.0f} %",
                f"Grms x/y/z, |G|         {f(self.grms_axis)}, {self.grms_vec:.1f} mT/m"]


def analyze(seq, dt):
    """Report for a cyclic EPI ``seq`` built with ``slices=[one slice]`` (the "probe"; see build_variants.py).

    Windows: the first slot of the dummy shot (or shot 0: the largest y prephaser) and the slot of shot 1 (it has the
    wrap blip). The duty cycle and RMS use the first window, which is one full slot incl. padding.
    """
    d = seq.definitions
    period = float(d["ShotPeriod"])
    slot = period / int(d["NumSlices"])
    shot1 = int(d["DummyShots"]) + 1
    windows = [(0.0, slot), (shot1 * period, shot1 * period + slot)]

    gmax_axis, smax_axis, gvec, svec, pmax = np.zeros(3), np.zeros(3), 0.0, 0.0, 0.0
    for k, w in enumerate(windows):
        _, g = gradient_waveforms(seq, dt, w)                    # T/m
        s = np.diff(g, axis=1) / dt
        gmax_axis = np.maximum(gmax_axis, np.abs(g).max(axis=1) * 1e3)
        smax_axis = np.maximum(smax_axis, np.abs(s).max(axis=1))
        gvec = max(gvec, np.sqrt((g ** 2).sum(0)).max() * 1e3)
        svec = max(svec, np.sqrt((s ** 2).sum(0)).max())
        pmax = max(pmax, pns(g, dt)[0].max())
        if k == 0:
            on = np.abs(g).max(axis=0) > 1e-9
            duty = on.mean()
            grms_axis = np.sqrt((g ** 2).mean(axis=1)) * 1e3
            grms_vec = np.sqrt((g ** 2).sum(0).mean()) * 1e3
    return GradReport(gmax_axis, smax_axis, gvec, svec, pmax, duty, grms_axis, grms_vec)
