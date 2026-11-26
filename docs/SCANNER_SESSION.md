# GE 3T session: Thu 2026-11-19, 5-7 PM (with Hannah)

The goal of the session is to load our `.seq` files on the scanner, get them to run, and bring back raw data to
check what it looks like. This page lists what we checked beforehand, what to bring, and what to do if something fails.

## Already checked locally (2026-11-19)

Both GE conversion paths were run on our files with the real converters, using MATLAB R2023b. The scripts are in
[`tools/ge/`](../tools/ge/README.md).

| Check | pge2 (`.pge`) | tv6 TOPPE (`.tar`) |
|---|---|---|
| `seq2ceq` conversion (TRID segments, same block durations in every segment instance) | pass | pass |
| GE block timing (4 µs gradient, 2 µs RF/ADC raster, dead times) | pass (`pge2.check`) | pass (`ceq2ge` / `writemod`) |
| Peak B1 / gradient / slew | 0.076 G, 2.32 G/cm, 10.0 G/cm/ms | pass |
| GE PNS per segment, under 80% | pass for XRMW (MR750w), XRM (MR750), HRMW (Premier), HRMB (UHP) | not computed by tv6 |
| Converted waveforms match the `.seq` | pass for every segment (`pge2.validate`) | n/a |
| SAR / gradient heating (`toppe.preflightcheck`) | checked on the scanner | pass. Peak 10 s SAR: 1.0 W/kg (calib), 0.1-0.2 W/kg (imaging) |

**Bug found and fixed:** both sequences started with an 8 µs delay block that had its own TRID. That made a segment
with no waveforms, and `pge2.check` crashed on it ("g must be size 3xn"). The scanner would likely have rejected it too.
The block is now left out for GE (`epti/seq/calib.py`, `epti/seq/imaging.py`). All 37 tests pass.

## Files to bring (USB stick + laptop), all in `sequences/`

Bring the laptop too, so we can regenerate or reconvert during the session (MATLAB + `tools/ge/` + `.venv`).

| Scan | `.seq` (source) | pge2 | tv6 | Duration |
|---|---|---|---|---|
| Calibration (42 slices, 29 PE lines, no blips) | `epti_3mm_ge_calib.seq` | `epti_3mm_ge_calib.pge` | `epti_3mm_ge_calib_tv6.tar` | 34.8 s |
| EPTI imaging, 1 dynamic | `epti_3mm_ge_imaging.seq` | `epti_3mm_ge_imaging.pge` | `epti_3mm_ge_imaging_tv6.tar` | 2.0 s |
| EPTI imaging, 3 dynamics (preferred) | `epti_3mm_ge_3dyn_imaging.seq` | `epti_3mm_ge_3dyn_imaging.pge` | `epti_3mm_ge_3dyn_imaging_tv6.tar` | 6.0 s |
| Fallback: calibration, 2 slices | `sim_small_calib.seq` | `sim_small_calib.pge` | `sim_small_calib_tv6.tar` | 34.8 s |
| Fallback: imaging, 1 slice group (2 slices), 2 dynamics | `sim_small_imaging.seq` | `sim_small_imaging.pge` | `sim_small_imaging_tv6.tar` | 4.0 s |

**pge2 entry files** (`sequences/pge2_entry/`): pge2 needs a small `pgeN.entry` file that tells it where the `.pge`
file is. N is the number entered as CV1 (opuser1) at the scanner.
- Each file has two lines: `1`, then the full path of the `.pge` on the scanner. The paths follow Hannah's layout from
  the 11/19 session, `/usr/g/research/hannah/student_epti_pge2/{calib,imaging}/`.
- They have LF line endings. PulCeq's `pge2.writeentryfile` would write CRLF on Windows, the same problem as tv6.

| Entry | Scan |
|---|---|
| `pge949.entry` | `epti_3mm_ge_calib.pge` (same as Hannah's) |
| `pge950.entry` | `epti_3mm_ge_imaging.pge`, TR 2 s. **Refused for gradient overheat on 11/19.** |
| `pge951.entry` | `epti_3mm_ge_tr4_imaging.pge`, TR 4 s |
| `pge952.entry` | `epti_3mm_ge_tr6_imaging.pge`, TR 6 s |
| `pge953.entry` | `sim_small_calib.pge`, the 2-slice calibration (a quick precheck test) |

- tv6 doesn't need these: its entry file (`toppeN.entry`) is already inside each `_tv6.tar`.

## Session 1 (11/19): what happened

No scan ran, and no raw data was saved.
- **Imaging (TR 2 s):** refused with a **gradient overheat** error. Its readout runs about 98% of every TR, giving an
  x-gradient RMS of 14.6 mT/m (calibration: 10.2).
  - **Fix:** `epti_3mm_ge_tr4_imaging` (10.3 mT/m, about the calibration's load) and `epti_3mm_ge_tr6_imaging`
    (8.4 mT/m). Only the dead time after each slice group is longer; the readout, echo times and k-space pattern are
    unchanged, so the recon and the calibration pairing don't change.
  - GE's heating model is on the scanner only, so whether 4 s is enough is unknown. Try TR 4 s first, then 6 s.
- **Calibration:** stuck in the pre-scan check and never started. Cause unknown. Its `.pge` has 30,450 blocks, against
  2,835 for imaging; the interpreter checks gradients and SAR over the first 40,000 blocks, so its check may simply be
  slow. Next time:
  - wait several minutes before giving up;
  - run `sim_small_calib` (`pge953`, about 1,450 blocks). If that one passes the check quickly, the full calibration's
    size is the issue.
- **Console errors** "Slice thickness is out of range" / "opzres is out of range (requested=0)": settings in the
  GE scan screen left at 0. pge2 ignores them but the screen checks them, so fill in a valid slice thickness and any
  field showing 0.
- **The "Reconstruction error"** messages followed from no data being acquired.
- **"Cradle move failed":** the table stopped 0.6 mm short of its target; mechanical, retry the move.
- **Scanner details learned:** pge2 interpreter, 24-channel head coil (use `--coils 12` in the recon).

The 1-dynamic imaging scan is all first-TR data, before steady state. Use the 3-dynamic one and discard dynamic 1.
The calibration and imaging scans must use the same readout. `make_epti.py` checks this, so don't change ESP or
blip duration in only one of them.

## Ask Hannah (ideally before Thursday, by email)

1. **pge2 or tv6?** Her email says "TOPPE package", which may mean tv6 (`.tar`). We have both. Which PulCeq/TOPPE
   versions does she use? Current TOPPE `main` writes the v7 entry file, which doesn't match PulCeq's tv6 branch
   (see `tools/ge/README.md`).
2. **`psd_rf_wait` and `psd_grd_wait`** for this scanner. They only change the conversion, not our `.seq`. We used 100 µs.
3. **Scanner model and gradient coil** (MR750w, MR750, Premier or UHP?). PNS passes on all four. If it isn't a 750w,
   we could relax `max_slew` later.
4. **Forbidden echo spacings** (`epiesp*.dat`). We use 600 µs, outside TOPPE's default 410-510 µs band.
5. **Head coil and channel count**, and the **raw data format** (P-file or ScanArchive) and how we get it off the
   scanner. Our recon reads ISMRMRD, so we will need a converter afterwards.

## Order of the session

1. Use a **phantom** (a human scan needs IRB approval). Use the spherical or head-shaped phantom with some structure.
2. GE localizer. Center the landmark on the middle of the phantom. Our slices cover ±63 mm in z around isocenter,
   in logical axial orientation.
3. **Shim well** (GE auto-shim, or higher order if available). EPTI's B0 maps make shimming errors visible, but bad
   shimming still distorts the images and loses signal.
4. Load and run **`epti_3mm_ge_calib` first**: no blips, simple Cartesian GRE-EPI, longest TR. If it runs, the
   conversion setup is right.
   Then run `epti_3mm_ge_3dyn_imaging` (or `epti_3mm_ge_imaging`).
5. Auto prescan (center frequency, transmit gain, receive gain) before each scan. The pge2 receive gain is set from the
   first ADC. That is the navigator of the first slice group, which has the strongest signal, so it shouldn't clip.
6. Copy the raw data for every scan that ran. Also save the scan.xml / Pulse View output if Hannah can produce it:
   `pge2.validate(ceq, sysGE, seq, xmlPath)` compares the scanner's waveforms with our `.seq`.

## If a scan won't run

Isolate the problem one step at a time:
- **Calibration fails too:** the problem is the setup (interpreter version, file path, entry file), not EPTI. Try one
  of Hannah's known-good example sequences, then the `sim_small_*` files.
- **Calibration runs, imaging doesn't:** try `sim_small_imaging` (1 slice group, smaller loop). If that runs, the
  problem is the scan length or loop size, not the waveforms.
- **Timing or PNS error on the console:** rerun `tools/ge/ge_dryrun.m` with the scanner's real limits
  (`'g_max', 'slew_max', 'coil'`). To lower PNS, reduce `max_slew` in `config/epti_3mm_ge.yaml`, then
  `python sequences/scripts/make_epti.py config/epti_3mm_ge.yaml` and reconvert. A full rebuild and conversion takes
  about 5 minutes.
- **The scan runs but slices are swapped, or the images ghost badly:** don't debug that at the scanner. Save the data:
  this is the `ReconOptions.adc_phase_sign` item in `docs/EPTI_PORT_PLAN.md`.
- If the tv6 conversion is done on Windows, it needs the line-ending patch in `tools/ge/tv6_patch/` (CRLF breaks the
  entry file).

## Reconstructing the scanner data

There are two steps, run once per scan (calibration and imaging).

**1. Export the raw file to ADC order (MATLAB).** The output goes to `out/scan/`.

- **tv6 (P-file, e.g. `P12345.7`).** Pass the exact `_tv6.tar` that was run, because the P-file slot of each ADC
  comes from its `scanloop.txt`:
  ```powershell
  cd tools/ge
  ```
  ```powershell
  matlab -batch "ge_raw_export('C:/scan/P12345.7', '../../out/scan/calib.h5', 'tar', '../../sequences/epti_3mm_ge_calib_tv6.tar')"
  ```
- **pge2 (ScanArchive `.h5`).** This needs GE's Orchestra SDK for MATLAB (ask Hannah; we don't have it):
  ```powershell
  matlab -batch "addpath('C:/orchestra/matlab'); ge_raw_export('C:/scan/ScanArchive_calib.h5', '../../out/scan/calib.h5')"
  ```

**2. Reconstruct (Python), from the repo root.** Name the `.seq` files that were actually run:
```powershell
python recon/run_recon.py config/epti_3mm_ge.yaml --calib-data out/scan/calib.h5 --imaging-data out/scan/imaging.h5 --imaging-seq sequences/epti_3mm_ge_3dyn_imaging.seq --coils 12
```
Results go to `out/recon/` (`*_summary.png`, plus NIfTI files for T2*, the echo images and the combined image).
- Add `--iters 20` for a quicker first look.
- Use `--coils 12` with a 32-channel coil; leave it out for 8 channels.

**If the images look wrong:** change one option at a time.

| What you see | Try |
|---|---|
| "N ADC events, but the .seq has M" | The wrong `.seq` or `.tar` for that raw file, or extra prescan frames. Check which files were run. |
| The two SMS slices are swapped or mixed together | `--adc-phase-sign -1` |
| Images mirrored, or the T2*/B0 maps look like noise | `--conj` (GE receivers can use the opposite phase sign) |

Verified so far, on the simulation only:
- A fake P-file built with the tv6 converter's slot rule round-trips through the export unchanged (`tests/test_ge_raw.py`).
- The recon on exported data is bit-identical to the recon on the original ISMRMRD file.

Not verified yet:
- Reading a real P-file header (done by TOPPE's `loadpfile`; it asks for a key press if the file size doesn't match
  the header, which fails under `-batch`).
- The ScanArchive path (no Orchestra SDK here).
- Whether GE's samples per ADC equal ours (216).

## After the session

- Check `--adc-phase-sign` and `--conj` on the first data set, then write the answer into `ReconOptions` defaults.
- Write the confirmed hardware values back into `config/epti_3mm_ge.yaml` and the `ge_mr750w` profile.
