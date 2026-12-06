import numpy as np
def fex(rho, sig):
    """BMCSL beta F_ex / V."""
    xi = [np.pi / 6 * np.sum(rho * sig**k) for k in range(4)]
    x0, x1, x2, x3 = xi
    return 6 / np.pi * ((x2**3 / x3**2 - x0) * np.log(1 - x3) + 3 * x1 * x2 / (1 - x3) + x2**3 / (x3 * (1 - x3) ** 2))
def mu_ex(rho, sig, h=1e-7):
    rho = np.asarray(rho, float); out = []
    for i in range(len(rho)):
        d = np.zeros_like(rho); d[i] = h
        out.append((fex(rho + d, sig) - fex(rho - d, sig)) / (2 * h))
    return np.array(out)
def betaP(rho, sig):
    xi = [np.pi / 6 * np.sum(rho * sig**k) for k in range(4)]
    x0, x1, x2, x3 = xi; D = 1 - x3
    return 6 / np.pi * (x0 / D + 3 * x1 * x2 / D**2 + (3 - x3) * x2**3 / D**3)
