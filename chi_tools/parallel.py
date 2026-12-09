"""Optional MPI helpers: momenta are split across ranks when mpi4py is available.

Every k-sum in the package has the form  X = sum_k x(k) = sum_r sum_{k in r} x(k):
each rank r evaluates its own contiguous block of momenta, and the partial sums
are combined here. Without mpi4py (or with one rank) every helper is a no-op.
"""

import numpy as np

try:
    from mpi4py import MPI
except ImportError:  # mpi4py is optional; the package then runs serially.
    MPI = None


class SerialComm:
    """Single-process stand-in for an MPI communicator."""

    rank = 0
    size = 1

    def bcast(self, obj, root=0):
        return obj

    def allgather(self, obj):
        return [obj]

    def allreduce(self, obj, op=None):
        return obj

    def Barrier(self):
        pass


SERIAL = SerialComm()


def default_comm():
    """Return COMM_WORLD when mpi4py is importable, otherwise a serial communicator."""
    return MPI.COMM_WORLD if MPI is not None else SERIAL


def get_comm(comm=None):
    """Return comm, or the default communicator when comm is None."""
    return default_comm() if comm is None else comm


def model_comm(model):
    """Return the communicator stored on a model, or the default one."""
    return get_comm(getattr(model, "comm", None))


def is_root(comm=None):
    """Return True on rank 0 (use it to guard printing and file output)."""
    return get_comm(comm).rank == 0


def split_range(n, size, rank):
    """Return rank's contiguous block of range(n); the first n % size ranks get one extra."""
    q, r = divmod(int(n), int(size))
    start = rank * q + min(rank, r)
    return slice(start, start + q + (rank < r))


def local_k(model, nk):
    """Return (comm, slice) selecting the momenta of model arrays summed on this rank.

    Models whose ``k_slice`` is set (``init_mesh``) already store only this rank's
    momenta, so every stored momentum is local. Other models (custom models, or
    arrays assigned by hand) are assumed to hold all momenta on every rank, and the
    loop is split here instead.
    """
    comm = model_comm(model)
    if getattr(model, "k_slice", None) is not None:
        return comm, slice(0, nk)
    return comm, split_range(nk, comm.size, comm.rank)


def allsum(value, comm):
    """Return sum_r value_r on every rank.

    Reduce to rank 0 followed by Bcast, so every rank receives bitwise-identical
    numbers; iterative solvers (brentq, HF) then take identical steps on all ranks.
    """
    if comm.size == 1:
        return value
    send = np.array(value, ndmin=1)
    recv = np.empty_like(send)
    comm.Reduce(send, recv, op=MPI.SUM, root=0)
    comm.Bcast(recv, root=0)
    return recv[0] if np.ndim(value) == 0 else recv.reshape(np.shape(value))


def allmin(value, comm):
    """Return min_r value_r on every rank (use +inf for an empty local set)."""
    return value if comm.size == 1 else comm.allreduce(float(value), op=MPI.MIN)


def allmax(value, comm):
    """Return max_r value_r on every rank (use -inf for an empty local set)."""
    return value if comm.size == 1 else comm.allreduce(float(value), op=MPI.MAX)


def allgather_rows(local, comm):
    """Concatenate each rank's rows (axis 0) in rank order, on every rank.

    Trailing dimensions must agree across ranks; a rank may contribute zero rows.
    """
    local = np.ascontiguousarray(local)
    if comm.size == 1:
        return local
    counts = comm.allgather(local.shape[0])
    out = np.empty((sum(counts),) + local.shape[1:], dtype=local.dtype)
    row = int(np.prod(local.shape[1:], dtype=np.int64))
    comm.Allgatherv(local, [out, [c * row for c in counts]])
    return out


def gather_k(model, array, axis=1):
    """Return a per-rank momentum array with all momenta, on every rank.

    ``array`` is laid out like ``model.e`` (momentum on ``axis``, default 1 for
    shapes ``(valley, k, ...)``). Use it to collect ``model.e``, ``model.band_mask``
    and similar arrays for plotting or saving. Arrays of models without
    ``k_slice`` already hold every momentum and are returned unchanged.
    """
    array = np.asarray(array)
    if getattr(model, "k_slice", None) is None:
        return array
    comm = model_comm(model)
    rows = allgather_rows(np.moveaxis(array, axis, 0), comm)
    return np.moveaxis(rows, 0, axis)
