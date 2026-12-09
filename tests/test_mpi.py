"""MPI runs must reproduce serial results; run with  mpirun -n 3 python -m unittest tests.test_mpi.

With one process (plain unittest) the same checks run trivially.
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from chi_tools.calculate_chi import calculate_chi
from chi_tools.constants import s0, sx, sz
from chi_tools.hartree_fock import calculate_hf_band, hartree_fock
from chi_tools.models import RhombohedralMultilayer
from chi_tools.parallel import MPI, gather_k, split_range
from chi_tools.phase_diagram import classify_instability
from chi_tools.vertex import tensor


def prepared(comm, twist):
    """Return a model with bands, inverse bands, mu, and an energy window."""
    if twist:
        model = RhombohedralMultilayer(nlayer=2, V=3, theta=1.0, Qcut=1, comm=comm)
        model.init_mesh(N=5)  # nk = 25, not divisible by typical rank counts.
    else:
        model = RhombohedralMultilayer(nlayer=3, V=20, theta=0, twist=False, comm=comm)
        model.init_mesh(N=200)
    model.calculate_bandstructure(workers=2)
    model.calculate_inverse_bandstructure(workers=2, store_h=False)
    model.calculate_mu(occ=0.05 if twist else 0.0, T=4.2)
    model.energy_window(cutoff=300 if twist else 600)
    return model


@unittest.skipIf(MPI is None, "mpi4py is not installed")
class MPIChecks(unittest.TestCase):
    def test_split_range_covers_every_item_once(self):
        for n in (0, 1, 7, 25):
            for size in (1, 3, 8, 30):
                items = [i for r in range(size) for i in range(n)[split_range(n, size, r)]]
                self.assertEqual(items, list(range(n)))

    def test_distributed_matches_serial(self):
        world = MPI.COMM_WORLD
        for twist in (False, True):
            par = prepared(world, twist)
            ref = prepared(MPI.COMM_SELF, twist)
            self.assertEqual(par.e.shape[1], par.nk_local)
            assert_allclose(gather_k(par, par.e), ref.e, atol=1e-12)
            assert_array_equal(gather_k(par, par.band_mask), ref.band_mask)
            self.assertEqual(par.mu0, ref.mu0)
            assert_allclose(par.mu, ref.mu, rtol=0, atol=1e-12)

            calculate_chi(par)
            calculate_chi(ref, workers=2)
            assert_allclose(par.chi_ph, ref.chi_ph, rtol=1e-10, atol=1e-14)
            assert_allclose(par.chi_pp, ref.chi_pp, rtol=1e-10, atol=1e-14)
            # Every rank stores identical tensors.
            assert_array_equal(world.bcast(par.chi_ph), par.chi_ph)

            U4 = tensor(.1, V1=.08, J=-.02)
            seed = 1e-3 * (np.kron(sz, s0) + .3 * np.kron(s0, sx))
            args = dict(T=40., occ=.02, sigma_seed=seed, max_iter=6, tol=1e-30,
                        verbose=False, workers=2)
            hartree_fock(par, U4, **args)
            hartree_fock(ref, U4, **args)
            for name in ('sigma', 'rho', 'mu_hf'):
                assert_allclose(getattr(par, name), getattr(ref, name), atol=1e-12)
                assert_array_equal(world.bcast(getattr(par, name)), getattr(par, name))
            calculate_hf_band(par, workers=2)
            calculate_hf_band(ref)
            self.assertEqual(par.e_hf.shape, (par.nk, 4 * par.Ndim))
            assert_allclose(par.e_hf, ref.e_hf, atol=1e-12)

    def test_custom_full_arrays_are_split_and_reduced(self):
        rng = np.random.default_rng(5)
        e = rng.normal(scale=.2, size=(2, 7, 3))
        u = np.linalg.qr(rng.normal(size=(2, 7, 3, 3)) + 1j * rng.normal(size=(2, 7, 3, 3)))[0]
        base = dict(e=e, u=u, e_inv=e[:, ::-1].copy(), u_inv=u[:, ::-1].copy(),
                    mu=.01, beta=30., N=3, nk=7, factor=.1)
        from types import SimpleNamespace
        par = SimpleNamespace(comm=MPI.COMM_WORLD, **base)
        ref = SimpleNamespace(comm=MPI.COMM_SELF, **base)
        for model in (par, ref):
            calculate_chi(model)
        assert_allclose(par.chi_ph, ref.chi_ph, rtol=1e-12)
        assert_allclose(par.chi_pp, ref.chi_pp, rtol=1e-12)

    def test_classify_instability_grid_split(self):
        rng = np.random.default_rng(9)
        kernels = {'Kd': rng.normal(scale=.6, size=(5, 4, 4, 4)),
                   'Km': rng.normal(scale=.6, size=(5, 4, 4, 4))}
        kernels = MPI.COMM_WORLD.bcast(kernels)
        assert_array_equal(classify_instability(kernels, comm=MPI.COMM_WORLD),
                           classify_instability(kernels))


if __name__ == "__main__":
    unittest.main()
