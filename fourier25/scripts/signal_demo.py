import sys

import numpy as np

n = 64
if len(sys.argv) == 1:
    angle = 2j * np.pi * np.arange(n) / n
    x = np.exp(3 * angle) + 0.25 * np.exp(11 * angle)
    np.savetxt("signal.txt", np.column_stack((x.real, x.imag)),
               header=str(n), comments="", fmt="%.17g")
    print("signal.txt  N=64  expected X[3]=64, X[11]=16, all other X[k]=0")
else:
    ref = np.zeros(n)
    ref[3], ref[11] = 64, 16
    for name in sys.argv[1:]:
        vals = np.loadtxt(name)
        if vals.shape != (n, 2):
            sys.exit("Invalid spectrum in " + name)
        y = vals[:, 0] + 1j * vals[:, 1]
        err = np.max(np.abs(y - ref))
        if not err <= 1e-10:
            sys.exit("FAIL " + name)
        print(f"{name:8} |X[3]|={abs(y[3]):.4f}  |X[11]|={abs(y[11]):.4f}  max_err={err:.2e}  PASS")
