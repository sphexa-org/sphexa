#!/usr/bin/env python3
"""Per-rank particle and halo counts from DIR/profile.h5 (the --profile dump of sphexa), for every DIR given.

Usage: print_rank_halo_counts.py DIR [DIR ...]

  * per rank: host, particles at the last logged step, halos at the first and last logged step, and the mean halos
    per step, halos per particle and halos relative to the mean rank over the steps after the first FIRST_STEP
    (as compare_runs_log.py and plot_halo_imbalance.py)
  * per run: halo imbalance max_r H_r / mean_r H_r of the halos summed over those steps (the factor plotted by
    plot_halo_imbalance.py) and the particle imbalance max / mean at the last step
  * a DIR without a readable profile.h5 is reported on stderr, the others are still printed, exit status 1
"""

import os
import sys

import h5py
import numpy as np

from compare_runs_log import FIRST_STEP


def load(run_dir):
    """Returns (hostnames, [rank][step] particles, [rank][step] halos)."""
    # a profile file can hold several dumps, keep the longest of each dataset; data is rank-major
    ds = {}
    with h5py.File(f"{run_dir}/profile.h5", "r") as f:
        for g in f.values():
            for name, d in g.items():
                if name not in ds or d.size > ds[name].size:
                    ds[name] = d[:]
                    if name == "numHalos":
                        nranks = int(g.attrs["numRanks"][0])
    hosts = [""] * nranks
    if "hostnames" in ds:  # fixed-size, NUL-padded slot per rank
        hosts = [bytes(h).split(b"\0")[0].decode() for h in ds["hostnames"].reshape(nranks, -1)]
    return hosts, ds["numParticles"].reshape(nranks, -1).astype(np.int64), ds["numHalos"].reshape(nranks, -1).astype(np.int64)


def report(run_dir):
    hosts, npart, halos = load(run_dir)
    nranks, nsteps = halos.shape
    first = FIRST_STEP if nsteps > FIRST_STEP else 0
    h, p = halos[:, first:], npart[:, first:]
    per_rank = h.sum(1)
    hw = max(4, max(map(len, hosts)))

    print(f"== {os.path.basename(os.path.normpath(run_dir))}: {nranks} ranks, {nsteps} logged steps "
          f"(mean over the last {h.shape[1]})")
    print(f"{'rank':>4} {'host':<{hw}} {'particles':>12} {'halos first':>12} {'halos last':>12} "
          f"{'halos/step':>12} {'halo/part':>9} {'vs mean':>7}")
    for r in range(nranks):
        print(f"{r:4d} {hosts[r]:<{hw}} {npart[r, -1]:12,} {halos[r, 0]:12,} {halos[r, -1]:12,} "
              f"{per_rank[r] / h.shape[1]:12,.0f} {per_rank[r] / p[r].sum():9.4f} {per_rank[r] / per_rank.mean():7.3f}")
    busiest = per_rank.argmax()
    print(f"halo imbalance (max/mean): {per_rank.max() / per_rank.mean():.3f}, busiest rank {busiest} "
          f"({per_rank[busiest] / h.shape[1]:,.0f} halos/step), all ranks {per_rank.sum() / h.shape[1]:,.0f} halos/step")
    print(f"particle imbalance (max/mean, last step): {npart[:, -1].max() / npart[:, -1].mean():.3f}, "
          f"{npart[:, -1].sum():,} particles")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    status, printed = 0, False
    for run_dir in sys.argv[1:]:
        if not os.path.isfile(f"{run_dir}/profile.h5"):
            print(f"== {run_dir}: no profile.h5 (run crashed, or ran without --profile)", file=sys.stderr)
            status = 1
            continue
        if printed:
            print()
        try:
            report(run_dir)
            printed = True
        except (OSError, KeyError) as e:
            print(f"== {run_dir}: unreadable profile.h5 ({e!r})", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
