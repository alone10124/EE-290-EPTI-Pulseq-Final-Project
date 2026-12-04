"""Cyclic EPI: multi-shot, multi-slice 2D gradient-echo EPI in which every echo index gives a full k-space.

    python sequences/scripts/cyclic_epi.py configs/cyclic_epi.toml
    # -> sequences/cyclic_epi.seq (sequence.slices, for the scanner) and sequences/cyclic_epi_sim.seq (sim_slices)

For an ny-row k-space there are ny shots, each reading ny lines. Shot ``s`` starts at ky row ``s`` and moves down one
row per echo; after the last row a long "wrap" blip (-(ny - 1) rows) takes it back to row 0:

    row(s, j) = (s + j) mod ny          (echo j = 0 ... ny - 1)

So echo ``j`` taken from all shots fills every row once: one full k-space per echo, i.e. ny images along the T2* decay.
Within an echo, every row is acquired at the same time after its excitation, so the images have no phase-encode
distortion or T2* blur, and since the readout polarity depends only on the echo index there is no even/odd ghost.

Per shot and slice:

    [fat-sat + spoiler] -> slice-selective excitation -> prephasers (x, y to row s) + slice rephaser
    -> ny readout lobes (polarity (-1)^j), a +1-row blip or the wrap blip between lobes -> spoiler -> padding

GE segments (pge2). Every shot and slice must play the same blocks, with the same durations and the same waveform
shapes; only amplitudes (including sign and zero) and RF/ADC phase and frequency may change. So:

* Every gap between readout lobes holds the wrap blip's waveform: the wrap itself at scale 1, a normal +1-row blip as
  the same waveform scaled by -1/(ny - 1). The wrap's position changes from shot to shot but the block structure
  doesn't, and every row of echo j is at the same TE (``WrapDelay`` = 0). The cost is a longer echo spacing.
* The y prephaser is one waveform (for ny/2 rows) scaled to row s, including scale 0 for row ny/2.
* All shots take the same time, so the padding delay is the same.

The scanner holds each segment's waveforms in memory, so a whole shot (ny lobes) is too long for one segment. Each shot
and slice is split into:

    TRID 1  fat-sat, excitation, prephasers                       (imaging and dummy shots)
    TRID 2  ``echoes_per_segment`` blocks of one lobe and the gap after it (ADC); ny / echoes_per_segment times
    TRID 3  the same without ADC                                   (dummy shots)
    TRID 4  spoiler and padding
    TRID 5  slice subsets only: the delay standing in for the omitted slices (not for the scanner)

so the last lobe also gets a gap after it (zero amplitude), and every TRID 2/3 instance has the same blocks. pge2 adds
dead time at the start and ringdown at the end of every segment instance (``GE_SEGMENT_GAP``, from pge2.opts), which the
.seq doesn't contain: on the scanner echo j comes (1 + j // echoes_per_segment) gaps later. ``EchoTimesGE`` in the .seq
[DEFINITIONS] has those times (``EchoTimes``: as written), ``ShotPeriodGE`` the shot period with the gaps.

PNS. GE checks peripheral nerve stimulation (pge2.check) and refuses a sequence above 80 % of the stimulation threshold
("normal mode"). On the MR750w's gradient coil (xrmw) a single ramp to ~30 mT/m at 120 T/m/s is already above that, so
all gradients are designed with ``slew`` (T/m/s) instead of the hardware limit, and the prephaser block, where x, y and z
switch at the same time, with the lower ``prephaser_slew``. Neither goes above the hardware limit.

Shots are the outer loop and slices the inner one (interleaved order), so each slice sees one excitation per volume TR.
``dummy_shots`` extra shots without ADC come first, to reach the T1 steady state. A slice subset
(``slices``, e.g. for simulation) keeps the shot period of the full sequence (a delay stands in for the omitted slices),
so the simulated T1 history matches the scanner's; ky-dependent intensity changes would otherwise show up as artifacts.

Simplifying assumptions as in simple_epi.py: ADC only on the readout flat top, blips in their own blocks between lobes,
no acceleration.

Adapted from the team's draft ``make_cyclic_epi_ge.py`` (2026-11; Stage-2 copy in ``cyclic_epi_draft/``). Changes: built
from ``mrtools.seq.common`` (readout, fat-sat, TRID, slice order) and the config's hardware profile, fat-sat added,
a wrap-timing option (since replaced by the single blip waveform GE segments need), z-only spoiler as in
simple_epi.py, slice subsets keep the shot period, and the timing the recon needs goes into the .seq [DEFINITIONS]
instead of a separate meta file.
"""

import argparse
import copy

import numpy as np
import pypulseq as pp

from mrtools import config
from mrtools.seq.common import (interleaved_slice_order, make_epi_readout, make_fatsat, slice_positions, trid,
                                write_seq)

# pge2 (GE interpreter) plays segment_dead_time at the start and segment_ringdown_time at the end of every segment
# instance (pge2.opts defaults: 12 us and 105 us). Not in the .seq; used for EchoTimesGE / ShotPeriodGE.
GE_SEGMENT_GAP = 12e-6 + 105e-6


def build_sequence(hw, fov=(220e-3, 220e-3), matrix=(128, 128), slab=120e-3, slice_thickness=3e-3, flip_angle=90,
                   rf_duration=3e-3, time_bw_product=4, dwell=4e-6, fat_sat=True, tr=0.0, dummy_shots=1,
                   slices="all", name="cyclic_epi", slew=None, prephaser_slew=None, echoes_per_segment=16):
    """Build the sequence for hardware profile ``hw`` and return it.

    Units are SI (m, s), ``flip_angle`` in degrees, ``tr`` the volume TR (0 = shortest). ``matrix`` is (nx, ny); there
    are ny shots of ny echoes. ``slices`` is ``"all"`` or a list of slice indices to keep (0 = most inferior); the shot
    period stays that of the full sequence. ``slew`` and ``prephaser_slew`` (T/m/s, None = hardware limit) are the
    design slew rates for all gradients and for the prephaser block (PNS, see the module doc).
    ``echoes_per_segment`` (a divisor of ny) sets the length of the readout segments (GE memory, see the module doc).
    """
    sys = hw.opts()

    def with_slew(t_m_s):                                            # sys with a lower design slew (T/m/s)
        out = copy.deepcopy(sys)
        if t_m_s is not None:
            out.max_slew = min(sys.max_slew, t_m_s * sys.gamma)
        return out

    sys_g = with_slew(slew)                                          # every gradient except the prephaser block
    sys_pre = with_slew(prephaser_slew if prephaser_slew is not None else slew)
    nx, ny = matrix
    if ny % echoes_per_segment:
        raise ValueError(f"echoes_per_segment ({echoes_per_segment}) must divide ny ({ny})")
    n_groups = ny // echoes_per_segment
    dk = 1 / fov[1]
    positions = slice_positions(slab, slice_thickness)
    order = interleaved_slice_order(len(positions))
    keep = [int(s) for s in order if isinstance(slices, str) or s in slices]
    if not keep:
        raise ValueError(f"no slices left: {slices} vs {len(positions)} slices")

    rf, gz, gz_reph = pp.make_sinc_pulse(
        flip_angle=np.deg2rad(flip_angle), duration=rf_duration, slice_thickness=slice_thickness, apodization=0.5,
        time_bw_product=time_bw_product, system=sys_g, return_gz=True, delay=sys.rf_dead_time, use="excitation")
    gx, adc = make_epi_readout(fov[0], nx, sys_g, dwell=dwell)
    # One waveform for every gap between lobes (GE segments): the wrap, and the +1-row blip as the wrap scaled down.
    # It plays in the same block as the lobe before it, delayed to the lobe's end: one block per echo (the GE scan loop
    # has one row per block, and its size is what limits the scan).
    t_ro = pp.calc_duration(gx, adc)
    wrap = pp.make_trapezoid("y", system=sys_g, area=-(ny - 1) * dk, delay=t_ro)
    blip = pp.scale_grad(wrap, -1 / (ny - 1))
    spoiler = pp.make_trapezoid("z", system=sys_g, area=4 / slice_thickness)
    fatsat = make_fatsat(sys_g) if fat_sat else None

    # The y prephaser goes to row s: area (s - ny/2) dk, i.e. one waveform (for ny/2 rows) scaled by (s - ny/2)/(ny/2).
    # x, y and z share the block and its duration, set by the largest of the three at the prephaser slew.
    gy_pre_ref = pp.make_trapezoid("y", system=sys_pre, area=ny / 2 * dk)
    t_pre = max(pp.calc_duration(g) for g in
                (pp.make_trapezoid("x", system=sys_pre, area=-gx.area / 2),
                 pp.make_trapezoid("z", system=sys_pre, area=gz_reph.area), gy_pre_ref))
    t_pre = np.ceil(t_pre / hw.grad_raster_time - 1e-9) * hw.grad_raster_time
    gx_pre = pp.make_trapezoid("x", system=sys_pre, area=-gx.area / 2, duration=t_pre)
    gz_reph = pp.make_trapezoid("z", system=sys_pre, area=gz_reph.area, duration=t_pre)
    gy_pre_ref = pp.make_trapezoid("y", system=sys_pre, area=ny / 2 * dk, duration=t_pre)

    def gy_pre(s):
        return pp.scale_grad(gy_pre_ref, (s - ny / 2) / (ny / 2))

    # Timing: the same for every shot.
    t_blip = pp.calc_duration(wrap) - t_ro                          # the gap after each lobe
    t_exc = pp.calc_duration(rf, gz)
    t_sat = pp.calc_duration(fatsat[0]) + pp.calc_duration(fatsat[1]) if fatsat else 0.0
    t_spoil = pp.calc_duration(spoiler)
    seg_min = t_sat + t_exc + t_pre + ny * (t_ro + t_blip) + t_spoil   # one shot, one slice, before padding
    slot = max(seg_min, tr / len(positions))                         # time per slice and shot
    slot = np.ceil(slot / hw.block_duration_raster - 1e-9) * hw.block_duration_raster
    rf_center = rf.delay + pp.calc_rf_center(rf)[0]
    te = (t_exc - rf_center) + t_pre + t_ro / 2                     # RF center -> center of echo 0 (kx = 0)
    esp = t_ro + t_blip

    def gap(s, j):                                                   # the gap block after echo j of shot s
        if j == ny - 1:
            return pp.scale_grad(wrap, 0.0)                          # after the last lobe: same waveform, off
        return wrap if (s + j) % ny == ny - 1 else blip

    seq = pp.Sequence(system=sys)
    shots = [(0, False)] * dummy_shots + [(s, True) for s in range(ny)]
    for s, acquire in shots:
        for z in keep:
            # Excitation at the slice position; the phase offset keeps the phase at the RF center at zero.
            rf.freq_offset = gz.amplitude * positions[z]
            rf.phase_offset = -2 * np.pi * rf.freq_offset * pp.calc_rf_center(rf)[0]
            if fatsat:                                                   # TRID 1: preparation and excitation
                seq.add_block(fatsat[0], trid(1))
                seq.add_block(fatsat[1])
                seq.add_block(rf, gz)
            else:
                seq.add_block(rf, gz, trid(1))
            seq.add_block(gx_pre, gz_reph, gy_pre(s))
            for j in range(ny):                                          # TRID 2 (ADC) / 3 (dummy): readout groups
                lobe = pp.scale_grad(gx, (-1) ** j)
                label = [trid(2 if acquire else 3)] if j % echoes_per_segment == 0 else []
                if acquire:
                    seq.add_block(lobe, gap(s, j), adc, *label)
                else:
                    seq.add_block(lobe, gap(s, j), *label)
            seq.add_block(spoiler, trid(4))                              # TRID 4: spoiler and padding
            pad = slot - seg_min
            if pad > 1e-9:
                seq.add_block(pp.make_delay(round(pad / hw.block_duration_raster) * hw.block_duration_raster))
        if len(keep) < len(positions):     # the omitted slices' time, so the shot period matches the full sequence
            seq.add_block(pp.make_delay(round((len(positions) - len(keep)) * slot / hw.block_duration_raster)
                                        * hw.block_duration_raster), trid(5))

    seq.set_definition("Name", name)
    seq.set_definition("FOV", [fov[0], fov[1], slice_thickness])
    seq.set_definition("MatrixSize", [nx, ny])
    seq.set_definition("SliceIndices", keep)                                     # acquisition order
    seq.set_definition("SlicePositions", [float(positions[z]) for z in keep])   # m, acquisition order
    seq.set_definition("TE", float(te))                                          # echo 0; echo j: TE + j * EchoSpacing
    seq.set_definition("EchoSpacing", float(esp))
    j = np.arange(ny)
    seq.set_definition("EchoesPerSegment", int(echoes_per_segment))
    seq.set_definition("EchoTimes", [float(t) for t in te + j * esp])                       # as written in the .seq
    seq.set_definition("EchoTimesGE", [float(t) for t in te + j * esp + (1 + j // echoes_per_segment) * GE_SEGMENT_GAP])
    seq.set_definition("WrapDelay", 0.0)                                         # every row of echo j at one TE
    seq.set_definition("DummyShots", int(dummy_shots))
    seq.set_definition("FlipAngle", float(flip_angle))                           # degrees
    seq.set_definition("FatSat", int(bool(fat_sat)))
    seq.set_definition("ShotPeriod", float(slot * len(positions)))               # = volume TR
    seq.set_definition("ShotPeriodGE", float((slot + (n_groups + 2) * GE_SEGMENT_GAP) * len(positions)))
    return seq


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="run config, e.g. configs/cyclic_epi.toml")
    cfg = config.load(parser.parse_args(argv).config)

    protocol = dict(cfg.sequence)
    sim_slices = protocol.pop("sim_slices", [])
    write_seq(build_sequence(cfg.hardware, name=cfg.run, **protocol), cfg.seq_path, cfg.hardware)
    if sim_slices:
        protocol["slices"] = sim_slices
        write_seq(build_sequence(cfg.hardware, name=f"{cfg.run}_sim", **protocol), cfg.sim_seq_path, cfg.hardware)


if __name__ == "__main__":
    main()
