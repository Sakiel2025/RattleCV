# Native Worker and Multi-Worker Pool Class Contracts

Covers all 3 IPC worker lifecycle classes in `python/native_worker.py`:

- `Worker`: spawns persistent `cvpipe` process over `socketpair`, cleans up `self.sock` on spawn failure, serializes `_exchange` under `self.lock`, raises `RuntimeError("worker closed")` when `self.sock.fileno() < 0`, closes and raises `OSError` on negative return code, and supports context manager `__enter__`/`__exit__`/`close`.
- `ExtraWorker`: spawns persistent `cvextra` process with optional Linux `memfd_create` shared memory (`shm_bytes <= 1 GiB` guard), cleans up socket/mmap/fd on failure or `close()`, exposes `has_shm` and `can_use_shm`, raises `RuntimeError("extra worker closed")` when closed, and supports context manager lifecycle.
- `ExtraWorkerPool`: validates `num_workers >= 1` (`ValueError`), owns `num_workers` `ExtraWorker` instances and a `ThreadPoolExecutor`, preserves input order in `map`, partitions strip-neighborhood ops with exact halo bounds `s0 = max(0, y0 - halo)` and `s1 = min(h, y1 + halo)` and trims `trim_top = y0 - s0`, and closes all workers + executor in `close()`/`__exit__`.

## Verification

- Static AST & inventory proof + 6 mutations: `verification/workerclasses_proof.py`
- Linux native runtime lifecycle, SHM, and strip-equivalence suite: `verification/workerclasses_linux.py`
