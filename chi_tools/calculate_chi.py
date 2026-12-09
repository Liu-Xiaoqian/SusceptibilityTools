"""Static PH/PP bubbles from prepared states, normalized by N**2 without spin.

    chi_ph[a,b,b,a] = 1/N^2 sum_k sum_nm |<u_an(k)|u_bm(k)>|^2
                      (f_an(k) - f_bm(k)) / (e_bm(k) - e_an(k))
    chi_pp[a,b,b,a] = 1/N^2 sum_k sum_nm |u_an(k)^T u_bm(-k)|^2
                      (1 - f_an(k) - f_bm(-k)) / (-e_an(k) - e_bm(-k))

with energies measured from mu and f = 1 / (exp(beta e) + 1). Momenta are split
across MPI ranks (chi_tools.parallel) and across ``workers`` threads per rank.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.special import expit

from .parallel import allsum, local_k


def calculate_chi_ph(model, eps=1e-10, workers=1):
    """Return and store the particle-hole tensor from the prepared states at k."""
    return calculate_chi(model, eps=eps, channel="ph", workers=workers)[0]


def calculate_chi_pp(model, eps=1e-10, workers=1):
    """Return and store the particle-particle tensor from prepared states at k and -k."""
    return calculate_chi(model, eps=eps, channel="pp", workers=workers)[1]


def _abs2(x):
    """Return |x|^2 without the square root of np.abs."""
    return x.real**2 + x.imag**2


def calculate_chi(model, eps=1e-10, *, channel="both", workers=1):
    """Return (chi_ph, chi_pp), sharing occupations; channel selects both, ph, or pp.

    Under MPI each rank sums its own momenta and the results are summed over
    ranks, so every rank returns and stores the same tensors.
    """
    if channel not in ("both", "ph", "pp"):
        raise ValueError("channel must be 'both', 'ph', or 'pp'.")
    do_ph, do_pp = channel != "pp", channel != "ph"
    e = getattr(model, "e_active", model.e)
    u = getattr(model, "u_active", model.u)
    if do_pp:
        e_inv = getattr(model, "e_active_inv", getattr(model, "e_inv", None))
        u_inv = getattr(model, "u_active_inv", getattr(model, "u_inv", None))
        if e_inv is None or u_inv is None:
            raise ValueError("Calculate inverse bands, then call energy_window() before PP.")

    nvalley = len(e)
    beta = model.beta
    comm, ks = local_k(model, len(e[0]))

    def bubble(k):
        """Return the (a, b) PH and PP contributions of one momentum."""
        ph = np.zeros((nvalley, nvalley)) if do_ph else None
        pp = np.zeros((nvalley, nvalley)) if do_pp else None
        energies = [e[v][k] - model.mu for v in range(nvalley)]
        f = [expit(-beta * ev) for ev in energies]
        if do_pp:
            inverse = [e_inv[v][k] - model.mu for v in range(nvalley)]
            f_inv = [expit(-beta * ev) for ev in inverse]

        for a in range(nvalley):
            ua = u[a][k].T
            uac = ua.conj()
            ea, fa = energies[a], f[a]
            for b in range(nvalley):
                if do_ph:
                    # W_nm = |<u_an(k)|u_bm(k)>|^2
                    W = _abs2(uac @ u[b][k])
                    numer = fa[:, None] - f[b][None, :]
                    denom = energies[b][None, :] - ea[:, None]
                    factor = np.empty_like(denom)
                    near = np.abs(denom) < eps
                    np.divide(numer, denom, out=factor, where=~near)
                    # e_an = e_bm limit: (f_a - f_b)/(e_b - e_a) -> -f'(e) = beta f (1 - f)
                    ni, _ = np.where(near)
                    factor[near] = beta * fa[ni] * (1 - fa[ni])
                    ph[a, b] = np.sum(factor * W)

                if do_pp:
                    # W_nm = |u_an(k)^T u_bm(-k)|^2 (time-reversed partner, no conjugate)
                    W = _abs2(ua @ u_inv[b][k])
                    fb = f_inv[b]
                    numer = 1.0 - fa[:, None] - fb[None, :]
                    denom = -ea[:, None] - inverse[b][None, :]
                    factor = np.empty_like(denom)
                    near = np.abs(denom) < eps
                    np.divide(numer, denom, out=factor, where=~near)
                    # e_an + e_bm(-k) = 0 limit:
                    # (1 - f_a - f_b)/(-e_a - e_b) -> -beta/2 [f_a (1 - f_a) + f_b (1 - f_b)]
                    ni, nj = np.where(near)
                    factor[near] = -0.5 * beta * (
                        fa[ni] * (1 - fa[ni]) + fb[nj] * (1 - fb[nj])
                    )
                    pp[a, b] = np.sum(factor * W)
        return ph, pp

    # Local partial sums over this rank's momenta, threaded over k.
    ph_sum = np.zeros((nvalley, nvalley))
    pp_sum = np.zeros((nvalley, nvalley))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ph, pp in pool.map(bubble, range(len(e[0]))[ks]):
            if do_ph:
                ph_sum += ph
            if do_pp:
                pp_sum += pp

    # Global sums over ranks: sum_k = sum_r sum_{k in r}.
    totals = allsum(np.stack([ph_sum, pp_sum]), comm)
    ab = np.arange(nvalley)
    a_idx, b_idx = np.meshgrid(ab, ab, indexing="ij")
    chi_ph = chi_pp = None
    if do_ph:
        chi_ph = np.zeros((nvalley,) * 4)
        chi_ph[a_idx, b_idx, b_idx, a_idx] = totals[0] / model.N**2
        model.chi_ph = chi_ph
    if do_pp:
        chi_pp = np.zeros((nvalley,) * 4)
        chi_pp[a_idx, b_idx, b_idx, a_idx] = totals[1] / model.N**2
        model.chi_pp = chi_pp
    return chi_ph, chi_pp
