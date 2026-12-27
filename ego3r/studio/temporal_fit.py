"""Optional sparse multi-frame fit with shared unknowns, e.g. geometry or scale.

The agent supplies residuals. Local corrections can be pose deltas, shape, a
joint angle, or anything else. Dynamic and shared parameters use the caller's
units. No implicit temporal prior, camera, rigid grasp or uniform sample rate.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix, vstack


def solve(initial, residual, *, shared=(), prior=None, **options):
    """Fit local N x D rows and a shared vector. Return local, shared, scipy result.

    residual(x, s) returns an array (one-frame factors), or a tuple of arrays
    for windows of length 1, 2, 3, ... in that order. Array j must have N-j
    rows. Its row i may depend ONLY on x[i:i+j+1] and s. Include None for
    unused window sizes. Use zero weights for missing observations, and keep
    dimensions fixed. prior(s) optionally returns shared-only residuals.
    'bounds' and 'x_scale' for scipy follow [x.ravel(), s] order. For longer
    range factors outside these windows use a different sparsity pattern or
    solver. Inspect the returned status and the actual scene before accepting.
    """
    x = np.asarray(initial, float)
    s = np.asarray(shared, float)
    if x.ndim != 2 or not x.size or s.ndim != 1:
        raise ValueError("expected N x D initial and 1-D shared")
    n, d = x.shape
    total = x.size + s.size

    def terms(z):
        a, b = z[:x.size].reshape(n,d), z[x.size:]
        rows = residual(a,b)
        if not isinstance(rows,tuple):
            rows = (rows,)
        for j, v in enumerate(rows):
            if v is None:
                continue
            v = np.asarray(v,float)
            if j >= n or not v.ndim or len(v) != n-j:
                raise ValueError("incorrect row count for window %d"%(j+1))
            if v.size:
                yield j+1, v.reshape(n-j,-1)
        if prior is not None:
            if not len(s):
                raise ValueError("prior requires shared parameters")
            yield 0, np.asarray(prior(b),float).reshape(1,-1)

    z = np.r_[x.ravel(),s]
    pattern = []
    layout = []
    for w, v in terms(z):
        h, k = v.shape
        # Each row sees w adjacent parameter blocks plus the global columns.
        col = np.arange(h)[:,None]*d + np.arange(w*d)
        col = np.c_[col,np.broadcast_to(np.arange(x.size,total),(h,len(s)))]
        indices = np.repeat(col,k,axis=0).ravel()
        pattern.append(csr_matrix((np.ones(len(indices),bool),indices,
                                  np.arange(h*k+1)*col.shape[1]),shape=(h*k,total)))
        layout.append((w,v.shape))
    if not any(w for w, _ in layout):
        raise ValueError("missing local residuals")
    def fun(z):
        parts = list(terms(z))
        if [(w,v.shape) for w,v in parts] != layout:
            raise ValueError("residual layout changed")
        return np.concatenate([v.ravel() for _,v in parts])
    result = least_squares(fun,z,jac_sparsity=vstack(pattern,format='csr'),**options)
    return result.x[:x.size].reshape(n,d), result.x[x.size:], result
