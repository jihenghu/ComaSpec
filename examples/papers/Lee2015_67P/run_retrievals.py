"""Run one or more of the four retrievals of 01_single_spectrum_retrieval.ipynb into the cache.

    python run_retrievals.py [--cores 8,9,10,11] [--max-steps 60] [--tag T] [--cache DIR] local:ali local:none ...

It executes the code cells of sections 1-3 of the notebook (the data, `forward`, `retrieve`,
the prior and the steps), then calls `single_spectrum.run_configuration` for each requested
configuration, exactly as section 4 does with `RECOMPUTE = True`, one after the other, so the
spherical Λ retrievals (hours each) can run outside the notebook on pinned cores.
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "01_single_spectrum_retrieval.ipynb"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configurations", nargs="+", help="rt_solver:acceleration, e.g. local:ali")
    parser.add_argument("--cores", default=None, help="comma-separated CPU ids to pin to")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--cache", default=None,
                        help="directory for the cache files (default: single_spectrum/ next to the notebook); "
                             "a directory outside the repository keeps the checkout clean while the runs write")
    args = parser.parse_args()

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(args.threads)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.chdir(HERE)
    sys.path.insert(0, str(HERE))

    import nbformat
    import single_spectrum as ss

    cores = [int(c) for c in args.cores.split(",")] if args.cores else None
    ss.pin(cores)

    # sections 1-3: every code cell before the first "## 4." heading
    nb = nbformat.read(NOTEBOOK, as_version=4)
    namespace = {"__name__": "__notebook__"}
    for cell in nb["cells"]:
        if cell["cell_type"] == "markdown" and cell["source"].lstrip().startswith("## 4."):
            break
        if cell["cell_type"] == "code":
            exec(compile(cell["source"], str(NOTEBOOK), "exec"), namespace)

    settings = dict(sigma=namespace["sigma"], window_km_s=2.0, bin_hz=namespace["BIN"],
                    nucleus_K=namespace["T_CONTINUUM"], prior=namespace["x_prior"].tolist(),
                    sigma_prior=namespace["sigma_prior"].tolist(), steps=namespace["steps"].tolist(),
                    steps_provisional=namespace["STEPS_PROVISIONAL"], tolerance=namespace["TOLERANCE"],
                    threads=args.threads, cores=cores)
    for item in args.configurations:
        rt_solver, acceleration = item.split(":")
        print(f"=== {rt_solver} {acceleration}: max_steps {args.max_steps}, cores {cores}", flush=True)
        ss.run_configuration(rt_solver, acceleration, forward=namespace["forward"],
                             retrieve=namespace["retrieve"], y=namespace["y_fit"],
                             sigma=namespace["sigma"], x_prior=namespace["x_prior"],
                             sigma_prior=namespace["sigma_prior"], steps=namespace["steps"],
                             settings=settings, tag=args.tag,
                             cache=args.cache or ss.CACHE,
                             retrieve_kwargs=dict(max_steps=args.max_steps, verbose=True))


if __name__ == "__main__":
    main()
