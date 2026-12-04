# gradient_fixes: cyclic EPI test variants for the MR750w safety error

Roy, 2026-12, after Charlie's feedback on `cyclic_epi.seq` (slew rate, gradient limits, gradient dead time).

**Nothing outside this folder is changed.** Sahir's code (`mrtools/`, `sequences/scripts/cyclic_epi.py`,
`configs/`, `recon/`, `sim/`) is used as is; the one sequence change lives in a marked copy here
(`cyclic_epi_safe.py`, every change tagged `# [FIX]`). To see exactly what differs from Sahir's script:

```bash
git diff --no-index sequences/scripts/cyclic_epi.py gradient_fixes/cyclic_epi_safe.py
```

Nothing is converted to GE format (pge2) yet.

## Files

| file | what it does |
|---|---|
| `README.md` | this file |
| `cyclic_epi_safe.py` | copy of `sequences/scripts/cyclic_epi.py` with one new option, `prephaser_derate` (slows down the only block where x, y and z ramp together), plus extra `[DEFINITIONS]` recording the limits/dwell each file was built with. Same k-space order, timing and definitions otherwise, so `recon/cyclic_epi.py` reads its files unchanged. |
| `gradient_report.py` | analysis: per-axis and vector max gradient/slew (Charlie's `seq.test_report()` numbers), PNS with a 1:1 Python port of `pge2.pns` and the MR750w XRMW coil constants, gradient duty cycle and RMS gradient. |
| `build_variants.py` | builds every config in `configs/` with `cyclic_epi_safe.py`, runs Sahir's hardware checks on each file, writes the `.seq` files to `seq/` and the comparison table to `report.md`. |
| `configs/v*.toml` | one per variant: copies of `configs/cyclic_epi.toml`, changed lines marked `[FIX]`. |
| `report.md` | generated table: every variant's numbers and pass/fail against Charlie's targets, the XRMW table limits and PNS. |
| `seq/v*.seq` | the sequences for the scanner (40 slices). |
| `seq/sim/v*_sim.seq` | the same sequence with slice 20 only (shot period kept), for the KomaMRI simulator. |

Rebuild everything (~20 min, ~47 MB per scanner file):

```bash
python gradient_fixes/build_variants.py                 # all variants + report.md
python gradient_fixes/build_variants.py --report-only   # numbers only, a few seconds
```

## What we found

`gradient_report.py` reproduces Charlie's numbers for the original sequence exactly (26.69/43.46/43.98 mT/m,
196/198/200 T/m/s, 52.41 mT/m and 245.6 T/m/s vector). Beyond that:

1. **The vector excess comes from one block.** The prephaser block (x prephaser + y prephaser to the shot's start
   row + slice rephaser, right after the slice-select ramp-down) is the only block with gradients on all three axes at
   once. Every other block (readout, blips, wrap blip, spoilers) is single-axis, so a rotation cannot put more than its
   own amplitude on one physical axis. `prephaser_derate = sqrt(3)` gives that block max_grad/sqrt(3) and
   max_slew/sqrt(3), so the vector never exceeds the per-axis limit, for about +0.3-0.5 ms of TE.
2. **PNS is the biggest problem: 156 % of threshold** with the XRMW model (`pge2.pns`, IEC 60601-2-33). GE leaves
   Normal Mode at 80 % and `pge2.check` refuses anything above 80 %. The peak is in that same prephaser block.
3. **The `pge2` toolbox already lists lower MR750w limits than our config.** `tools/ge/PulCeq/matlab/+pge2/opts.m`
   gives the MR750w XRMW gradient coil as gmax 33 mT/m, smax 120 T/m/s. Our config uses 44 mT/m, 200 T/m/s. This
   agrees with Chunlei's ~140 T/m/s.
4. **Duty cycle is ~94 %.** The EPI train runs gradients almost continuously, so heating is plausible, as Charlie
   suspects.

## Variants (test in this order)

The protocol is the same in every variant: 220 mm FOV, 128x128, 40 x 3 mm slices, 128 shots x 128 echoes, fat-sat, 1
dummy shot. The changes follow Charlie's order: slew, then gradient headroom, then dead time. Full numbers are in
`report.md`.

| .seq file | what it is | Opts grad / slew per axis | dwell | vector max (grad / slew) | PNS | duty | ESP | TE | scan |
|---|---|---|---|---|---|---|---|---|---|
| `v0_original.seq` | **reference only, do not scan.** Sahir's settings rebuilt through the copy (derate 1), to show the copy reproduces `sequences/cyclic_epi.seq`. | 44 / 200 | 4 us | 52.4 / 246 | 156 % | 94 % | 832 us | 2.54 ms | 10.1 min |
| `v1_slew.seq` | Charlie step 1: slew 150/sqrt(3) = 86.6 T/m/s; gradient limit and dwell unchanged. | 44 / 86.6 | 4 us | 44.0 / 87 | **82 %** | 96 % | 1208 us | 3.34 ms | 14.4 min |
| `v2_slew_grad.seq` | Charlie steps 1+2: also gradient 44/sqrt(3) = 25.4 mT/m. The 4 us dwell needs 26.7 mT/m on the readout, so the dwell becomes 6 us (17.8 mT/m). **First choice.** | 25.4 / 86.6 | 6 us | 25.3 / 86 | 67 % | 96 % | 1256 us | 3.62 ms | 15.0 min |
| `v3_slew_grad_rest.seq` | Steps 1+2+3: v2 with volume TR 10.5 s (1.5x), i.e. an ~87 ms gradient-off gap after every slice. | 25.4 / 86.6 | 6 us | 25.3 / 86 | 67 % | 64 % | 1256 us | 3.62 ms | 22.6 min |
| `v4_slew_grad_rest2x.seq` | Steps 1+2+3 with more rest: volume TR 14.0 s (2x). | 25.4 / 86.6 | 6 us | 25.3 / 86 | 67 % | 48 % | 1256 us | 3.62 ms | 30.1 min |
| `v5_conservative.seq` | Fallback: the XRMW table limits (33 mT/m, 120 T/m/s) / sqrt(3) per axis, so even the 3-axis vector stays within the table at any obliquity. | 19.05 / 69.3 | 6 us | 19.0 / 69 | 58 % | 96 % | 1368 us | 4.07 ms | 16.3 min |

The `seq/sim/*_sim.seq` files are the same variants with only slice 20, for simulation (`v0` included).

**v1 caveat:** with the 44 mT/m gradient limit, the z spoiler alone gives 82 % PNS, above GE's 80 % Normal Mode
limit. `pge2.check` with coil `'xrmw'` will stop on it. It is included because Charlie asked to test slew alone first;
if conversion refuses it, go to v2.

**Effects on the images (v2-v5):** the 6 us dwell lowers the readout bandwidth from 1953 to 1302 Hz/pixel, so the B0
shift along x is 1.5x larger. The echo spacing grows from 832 to 1256-1368 us, so the 128 echoes span more of the T2*
decay. With cyclic EPI the phase-encode direction stays distortion-free. TE (echo 0) goes from 2.5 to 3.6-4.1 ms.

**Not checked:** GE's forbidden echo spacings (mechanical resonances) are not checked here, as in Sahir's code. The new
echo spacings (1.21, 1.26, 1.37 ms; readout frequency 1/(2 ESP) = 414, 398, 365 Hz, vs 601 Hz before) should be checked with the `epti` branch's checker or on
the scanner before scanning.

To simulate a variant with Sahir's pipeline, point a config at the file: copy `configs/cyclic_epi.toml`, set
`[simulation] seq = "gradient_fixes/seq/sim/v2_slew_grad_sim.seq"`, and copy the variant's `[hardware]` values, then
run `python sim/run_sim.py <config>` and `python recon/cyclic_epi.py <config>`. Don't use `main.py` with
`gradient_fixes/configs/*.toml`: it would rebuild with Sahir's script, which doesn't know `prephaser_derate`.

## For Charlie: settings used

**PyPulseq `Opts` (sequence generation)** of the sequence Charlie analyzed (`configs/cyclic_epi.toml`, `[hardware]`,
through `mrtools/hardware.py`):

```python
pp.Opts(max_grad=44.0, grad_unit="mT/m", max_slew=200.0, slew_unit="T/m/s",
        rf_ringdown_time=60e-6, rf_dead_time=100e-6, adc_dead_time=40e-6, adc_raster_time=2e-6,
        grad_raster_time=4e-6, block_duration_raster=4e-6, rf_raster_time=2e-6, B0=3.0)
```

These are per-axis limits, and every gradient used them, including the 3-axis prephaser block (hence 52.4 mT/m and
245.6 T/m/s). The new variants change only `max_grad`/`max_slew` (table above) and add the prephaser derating.

**pge2 conversion (`sysGE`):** this repo has no conversion script; it was run outside the repo (the earlier EPTI
`.pge` handoff is in `out/handoff/pulseq_files_v2/`). **Sahir needs to send it.** For reference, values that would
have flagged the original file:

```matlab
sysGE = pge2.opts(psd_rf_wait, psd_grd_wait, b1_max, 3.3, 12.0, 'xrmw');  % g_max 3.3 G/cm (33 mT/m), slew_max 12 G/cm/ms (120 T/m/s)
```

With these, `pge2.check` rejects the original's per-axis 44 mT/m and 200 T/m/s and its 156 % PNS. If the earlier
conversion used e.g. `'xrm'` (the MR750, 50 mT/m / 200 T/m/s) or g_max/slew_max at 4.4 / 20, nothing would have been
flagged. Units: 1 G/cm = 10 mT/m, 1 G/cm/ms = 10 T/m/s.
