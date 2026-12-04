import sys
from pathlib import Path

import pypulseq as pp

# GE MR750w rasters (configs/cyclic_epi.toml [hardware]). Without them pp.Sequence() uses the Siemens defaults
# (10 us gradient raster) and test_report() flags every 4 us-raster event as a timing error.
system = pp.Opts(grad_raster_time=4e-6, rf_raster_time=2e-6, adc_raster_time=2e-6, block_duration_raster=4e-6)

name = sys.argv[1] if len(sys.argv) > 1 else "cyclic_epi.seq"
seq = pp.Sequence(system=system)
seq.read(str(Path(__file__).resolve().parent.parent / "sequences" / name))
print(seq.test_report())
