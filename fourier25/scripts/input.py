import sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
n = int(sys.argv[2])
rng = np.random.default_rng(25)
x = rng.uniform(-1, 1, n) + 1j * rng.uniform(-1, 1, n)
for name, data in [("input", x), ("ref", np.fft.fft(x))]:
    np.savetxt(out / (name + ".txt"), np.column_stack([data.real, data.imag]),
               fmt="%.17g", header=str(n), comments="")
