import numpy as np

def ruiz_equilibration(G, reps=5):
    nc = G.shape[0]
    nw = G.shape[1]
    d = np.ones(nc)
    e = np.ones(nw)
    Gs = G.copy()

    for k in range(reps):
        row_norms = np.asarray(np.abs(Gs).max(axis=1)).ravel()
        col_norms = np.asarray(np.abs(Gs).max(axis=0)).ravel()
        row_norms = np.where(row_norms > 1e-12, row_norms, 1)
        col_norms = np.where(col_norms > 1e-12, col_norms, 1)

        r = 1 / np.sqrt(row_norms)
        c = 1 / np.sqrt(col_norms)
        Gs = r[:, np.newaxis] * Gs
        Gs = Gs * c

        d *= r
        e *= c
    
    return Gs, d, e

def scale_problem(H, g, a, b, d, e):
    Hs = H * e
    Hs = e[:, np.newaxis] * Hs
    gs = g * e
    asc = a * d
    bs = b * d

    return Hs, gs, asc, bs