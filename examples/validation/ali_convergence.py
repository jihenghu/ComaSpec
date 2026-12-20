"""Convergence of the non-LTE iteration, with and without accelerated Λ-iteration.

The study behind `03_ali_convergence.ipynb`. It runs the seven-level ortho-H2O model of
Lee et al. (2011) (`examples/papers/Lee2011_67P/lee2011.py`, `seven_level_water()`,
OPR = 3) for 67P at 3.5, 2.5 and 1.3 AU on one shared logarithmic grid, under the local
escape-probability solver and the spherical Λ solver, and stores every iterate so that the
notebook can measure the true error against a tightly converged reference afterwards.

Each run writes ``<out>/<tag>_<rt>_<acceleration>_<r_h>au.npz`` with

- ``population`` ``(n_iter + 1, ncell, nlevel)`` [m^-3]: iterate 0 is the LTE start, iterate
  ``k`` the populations accepted after ``k`` RT + SE steps;
- ``residual`` ``(n_iter,)``: the controller's own relative change of every step;
- ``t_rt``, ``t_se``, ``t_step`` ``(n_iter,)`` [s]: wall time of the RT call, of the rest of
  the step (statistical equilibrium, plus the effective-field work once ALI exists), and of
  the whole step;
- ``floor`` ``(ncell,)`` [m^-3]: the residual floor, for the true error
  ``max |n_k - n_ref| / max(n_ref, floor)``;
- the grid, kinetic temperature, total density, level energies and degeneracies and the line
  list, so the notebook can form ``T_ex`` without rebuilding the coma;

and a ``.json`` file next to it with the settings, the stop reason, the iteration at which
the residual first met 1e-6 (the stopping rule of `01_seven_level.ipynb`), the package
versions and the git commit.

Acceleration. The controller is driven one `NonLTESolver.step` at a time, with the RT solver
wrapped in a timer, so whatever the controller does between the RT call and the accepted
populations is timed as the SE part without this file knowing about it. ``--acceleration``
is passed to `NonLTESolver(acceleration=...)` whenever the controller takes that argument
(always explicitly, so that ``none`` stays plain iteration even where the default is
``auto``); on a controller without it only ``none`` is accepted.

Usage (from the repository root)::

    # one run
    python examples/validation/ali_convergence.py --r-h 1.3 --rt spherical --acceleration none
    # the whole plain-iteration arm, three processes of four threads each
    python examples/validation/ali_convergence.py --all --acceleration none --jobs 3
    # the ALI arm and the reference (needs a controller with acceleration="ali")
    python examples/validation/ali_convergence.py --all --acceleration ali --jobs 3
    python examples/validation/ali_convergence.py --all --reference --jobs 3

Timing benchmark (for reporting the speed-up)::

    # every case and arm, one at a time, three repeats, pinned to four cores
    python examples/validation/ali_convergence.py --benchmark 3 --cores 8 9 10 11

runs the twelve (r_h, solver, arm) cases one after another (never in parallel, so they do not
compete for memory bandwidth), ``--benchmark`` times each, with the process pinned to
``--cores`` and ``--threads`` BLAS threads. It measures each run's true error against the cached
``reference`` runs and writes ``<out>/timing.json``: per run, the wall time of every step, the
iterations and time to a settled true error of 1e-3 and 1e-6 and to a residual of 1e-10, and
the machine it ran on (CPU model, cores, memory, OS, BLAS, Python and package versions, CPU
affinity, load average, git commit). The repeats are interleaved, so drift in the machine's
load spreads over all cases.

The reference is an ALI run to 1e-13, tighter than the 1e-10 of the study runs, so that
neither arm is measured against itself. ALI clips of
``jBar_eff`` are stored per step (``ali_clipped``, ``ali_clip_depth``) when the controller
reports them.

The defaults are those of the study: 100 cells, tolerance 1e-10, at most 2000 iterations
for the local solver and 300 iterations or one hour for the spherical one, four threads per
process.
"""

from __future__ import annotations

import os
import sys

# Thread counts must be set before numpy is imported.
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _early_threads(argv):
    for i, arg in enumerate(argv):
        if arg == "--threads" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--threads="):
            return arg.split("=", 1)[1]
    return "4"


if __name__ == "__main__":
    _n = _early_threads(sys.argv[1:])
    for _var in _THREAD_VARS:
        os.environ[_var] = _n

import argparse  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _path in (ROOT, ROOT / "examples" / "papers" / "Lee2011_67P"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import lee2011  # noqa: E402
from ComaSpec.Populations.NonLTESolver import NonLTESolver  # noqa: E402
from ComaSpec.Rates.ElectronCollision import ElectronCollision  # noqa: E402
from ComaSpec.Rates.MolecularCollision import MolecularCollision  # noqa: E402
from ComaSpec.Rates.RadiativeAbsorption import RadiativeAbsorption  # noqa: E402
from ComaSpec.Rates.SolarPumping import SolarPumping  # noqa: E402
from ComaSpec.Rates.SpontaneousEmission import SpontaneousEmission  # noqa: E402
from ComaSpec.Rates.StimulatedEmission import StimulatedEmission  # noqa: E402
from ComaSpec.RTSolvers import LocalEscapeProbabilitySolver, SphericalLambdaSolver  # noqa: E402

R_H = (3.5, 2.5, 1.3)
RT_SOLVERS = {"local": LocalEscapeProbabilitySolver, "spherical": SphericalLambdaSolver}
NCELL = 100
TOLERANCE = 1.0e-10
REFERENCE_TOLERANCE = 1.0e-13      # tighter than any study run, so neither arm is its own reference
NOTEBOOK_TOLERANCE = 1.0e-6          # stopping rule of 01_seven_level.ipynb (16 / 47 / 82)
MAX_ITER = {"local": 2000, "spherical": 300}
MAX_TIME = {"local": None, "spherical": 3600.0}
DEFAULT_OUT = HERE / "ali_convergence"


def mechanisms():
    """The excitation model of `01_seven_level.ipynb`, in the same order."""

    return [SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption(),
            MolecularCollision(), ElectronCollision(), SolarPumping()]


class TimedRTSolver:
    """Forward to an `RTSolver`, recording the wall time of each `solve`."""

    def __init__(self, solver):
        self.solver = solver
        self.last = 0.0

    def solve(self, coma, molecule):
        t0 = time.perf_counter()
        field = self.solver.solve(coma, molecule)
        self.last = time.perf_counter() - t0
        return field

    @property
    def name(self):
        return getattr(self.solver, "name", type(self.solver).__name__)

    def __getattr__(self, attr):
        return getattr(self.solver, attr)

    def __repr__(self):
        return repr(self.solver)


def controller_takes_acceleration():
    return "acceleration" in inspect.signature(NonLTESolver.__init__).parameters


def make_controller(rt_solver, *, acceleration, tolerance, max_iter):
    kwargs = dict(rt_solver=rt_solver, mechanisms=mechanisms(), tolerance=tolerance,
                  max_iter=max_iter)
    if controller_takes_acceleration():
        kwargs["acceleration"] = acceleration
    elif acceleration != "none":
        raise SystemExit(
            f"acceleration={acceleration!r} needs a NonLTESolver with an `acceleration` "
            "argument (feat/10-ali); this one only does plain iteration")
    return NonLTESolver(**kwargs)


def run_name(tag, rt, acceleration, r_h):
    return f"{tag}_{rt}_{acceleration}_{r_h:.1f}au"


def git_commit():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--",
                                "ComaSpec"], capture_output=True, text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def run(r_h, rt, *, acceleration="none", tag="study", ncell=NCELL, tolerance=TOLERANCE,
        max_iter=None, max_time=None, out=DEFAULT_OUT, threads=None, verbose=True):
    """Iterate one case from LTE and write its history; return the JSON summary."""

    max_iter = MAX_ITER[rt] if max_iter is None else int(max_iter)
    max_time = MAX_TIME[rt] if max_time is None else (float(max_time) or None)
    molecule = lee2011.seven_level_water()
    coma = lee2011.build_coma(r_h, molecule, ncell=ncell)
    timed = TimedRTSolver(RT_SOLVERS[rt]())
    controller = make_controller(timed, acceleration=acceleration, tolerance=tolerance,
                                 max_iter=max_iter)
    controller.initialize(coma, molecule)          # the coma already holds LTE populations
    floor = controller.residual_floor(coma)

    population = [coma.population.copy()]
    residual, t_rt, t_se, t_step = [], [], [], []
    clipped, clip_depth = [], []           # ALI clips of jBar_eff per step (zero when plain)
    applied = "none"
    controller.ali_clipped, controller.ali_clip_depth = 0, 0.0   # as NonLTESolver.solve does
    stop = "max_iter"
    start = time.perf_counter()
    for k in range(max_iter):
        before = controller.ali_clipped
        controller.ali_clip_depth = 0.0                 # depth of this step alone
        t0 = time.perf_counter()
        field, res = controller.step(coma, molecule, floor=floor)
        dt = time.perf_counter() - t0
        if hasattr(controller, "applied_acceleration"):
            applied = controller.applied_acceleration(field)
        clipped.append(controller.ali_clipped - before)
        clip_depth.append(controller.ali_clip_depth)
        population.append(coma.population.copy())
        residual.append(res)
        t_rt.append(timed.last)
        t_se.append(dt - timed.last)
        t_step.append(dt)
        if verbose and (k < 5 or (k + 1) % 10 == 0):
            print(f"[{rt} {acceleration} {r_h} AU] iter {k + 1:4d} residual {res:.3e} "
                  f"rt {timed.last:.3f} s se {dt - timed.last:.3f} s", flush=True)
        if res <= tolerance:
            stop = "converged"
            break
        if max_time is not None and time.perf_counter() - start >= max_time:
            stop = "max_time"
            break
    wall = time.perf_counter() - start

    residual = np.array(residual)
    clipped, clip_depth = np.array(clipped, dtype=np.int64), np.array(clip_depth)
    below = np.flatnonzero(residual <= NOTEBOOK_TOLERANCE)
    summary = dict(
        r_h=r_h, rt=rt, acceleration=acceleration, tag=tag, ncell=coma.ncell,
        nlevel=molecule.nlevel, tolerance=tolerance, max_iter=max_iter, max_time=max_time,
        n_iter=int(residual.size), stop=stop, converged=stop == "converged",
        final_residual=float(residual[-1]),
        n_iter_to_1e_6=int(below[0] + 1) if below.size else None,
        acceleration_requested=getattr(controller, "acceleration", "none"),
        acceleration_applied=applied,
        ali_clipped=int(clipped.sum()), ali_clip_depth=float(clip_depth.max(initial=0.0)),
        wall_time=wall, rt_time=float(np.sum(t_rt)), se_time=float(np.sum(t_se)),
        threads=threads or os.environ.get("OMP_NUM_THREADS"),
        rt_solver=repr(timed.solver), controller=repr(controller),
        mechanisms=[type(m).__name__ for m in controller.mechanisms],
        opr=lee2011.OPR, case=lee2011.CASES[r_h], git_commit=git_commit(),
        python=platform.python_version(), numpy=np.__version__,
        scipy=__import__("scipy").__version__, machine=machine_info(),
    )

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = run_name(tag, rt, acceleration, r_h)
    np.savez_compressed(
        out / f"{name}.npz",
        population=np.array(population), residual=residual, t_rt=np.array(t_rt),
        t_se=np.array(t_se), t_step=np.array(t_step), floor=floor[:, 0],
        ali_clipped=clipped, ali_clip_depth=clip_depth,
        xcell=coma.xcell, gas_temperature=coma.gas_temperature,
        total_density=coma.total_density, energies=molecule.energies,
        degeneracies=molecule.degeneracies,
        level_labels=np.array([lv.label for lv in molecule.levels]),
        line_labels=np.array([ln.label for ln in molecule.transitions]),
        line_upper=np.array([ln.level_upper for ln in molecule.transitions]),
        line_lower=np.array([ln.level_lower for ln in molecule.transitions]),
        line_nu=np.array([ln.nu_ul for ln in molecule.transitions]),
    )
    (out / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    if verbose:
        print(f"[{rt} {acceleration} {r_h} AU] {stop} after {residual.size} iterations, "
              f"residual {residual[-1]:.2e}, {wall:.1f} s -> {out / name}.npz", flush=True)
    return summary


def _cpuinfo():
    """CPU model and physical core count from /proc/cpuinfo (Linux), else what platform gives."""

    model, cores = platform.processor() or platform.machine(), set()
    try:
        physical = core = None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = (part.strip() for part in line.partition(":"))
            if key == "model name":
                model = value
            elif key == "physical id":
                physical = value
            elif key == "core id":
                core = value
            elif not key and physical is not None:
                cores.add((physical, core))
                physical = core = None
    except OSError:
        pass
    return model, (len(cores) or None)


def _blas():
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return f"{blas.get('name')} {blas.get('version')}".strip()
    except Exception:                      # numpy < 1.26 has no mode="dicts"
        return None


def machine_info():
    """The machine a timing was taken on: hardware, OS, libraries and load (no host name)."""

    model, physical = _cpuinfo()
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        memory = None
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return dict(
        cpu=model, physical_cores=physical, logical_cpus=os.cpu_count(),
        memory_gib=round(memory, 1) if memory else None,
        os=platform.platform(), python=platform.python_version(),
        numpy=np.__version__, scipy=__import__("scipy").__version__, blas=_blas(),
        threads={var: os.environ.get(var) for var in _THREAD_VARS},
        cpu_affinity=affinity,
        load_average=list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
    )


def benchmark(repeats=3, *, cores=None, threads=4, ncell=NCELL, tolerance=TOLERANCE,
              out=DEFAULT_OUT, verbose=True):
    """Time every case and arm one at a time, `repeats` times; write ``<out>/timing.json``."""

    if cores:
        os.sched_setaffinity(0, cores)
    out = Path(out)
    refs = {(r_h, rt): load_run(r_h, rt, "ali", "reference", out)
            for r_h in R_H for rt in RT_SOLVERS}
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    commit = git_commit()                               # the code being timed
    machine = machine_info()
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        for repeat in range(repeats):                   # interleaved repeats
            for rt in RT_SOLVERS:
                for r_h in R_H:
                    for acceleration in ("none", "ali"):
                        load = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
                        summary = run(r_h, rt, acceleration=acceleration, tag="timing",
                                      ncell=ncell, tolerance=tolerance, out=tmp,
                                      threads=threads, verbose=False)
                        data = load_run(r_h, rt, acceleration, "timing", tmp)
                        ref = refs[r_h, rt]
                        err = true_error(data["population"], ref["population"][-1], ref["floor"])
                        t = np.concatenate([[0.0], np.cumsum(data["t_step"])])
                        record = dict(
                            repeat=repeat, r_h=r_h, rt=rt, acceleration=acceleration,
                            stop=summary["stop"], n_iter=summary["n_iter"],
                            wall_time=summary["wall_time"], rt_time=summary["rt_time"],
                            se_time=summary["se_time"],
                            iter_residual_1e_6=summary["n_iter_to_1e_6"],
                            t_step=data["t_step"].tolist(), t_rt=data["t_rt"].tolist(),
                            load_average_before=load,
                        )
                        for level, key in ((1e-3, "1e_3"), (1e-6, "1e_6")):
                            k = first_settled(err, level)
                            record[f"iter_error_{key}"] = k
                            record[f"time_error_{key}"] = None if k is None else float(t[k])
                        records.append(record)
                        if verbose:
                            print(f"[{repeat + 1}/{repeats}] {rt:9s} {r_h} AU {acceleration:4s}: "
                                  f"{record['n_iter']:4d} it, {record['wall_time']:7.2f} s, "
                                  f"error 1e-6 after {record['iter_error_1e_6']} it / "
                                  f"{record['time_error_1e_6']:.2f} s", flush=True)
    result = dict(
        description="ALI convergence timing: seven-level ortho-H2O (Lee et al. 2011), "
                    "67P at 3.5/2.5/1.3 AU, cases run one at a time",
        started_utc=started,
        finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        repeats=repeats, ncell=ncell, tolerance=tolerance, threads=threads,
        cores=list(cores) if cores else None, git_commit=commit,
        reference="the cached reference runs of the same solver (ALI)",
        machine=machine, runs=records,
    )
    (out / "timing.json").write_text(json.dumps(result, indent=1) + "\n")
    if verbose:
        print(f"wrote {out / 'timing.json'}", flush=True)
    return result


# --- reading the cache ------------------------------------------------------------


def load_run(r_h, rt, acceleration="none", tag="study", out=DEFAULT_OUT):
    """One cached run: the `.npz` arrays as a dict, plus its JSON summary as ``"summary"``."""

    name = run_name(tag, rt, acceleration, r_h)
    with np.load(Path(out) / f"{name}.npz") as data:
        run_data = {key: data[key] for key in data.files}
    run_data["summary"] = json.loads((Path(out) / f"{name}.json").read_text())
    return run_data


def true_error(population, reference, floor):
    """``max |n_k - n_ref| / max(n_ref, n_floor)`` of every iterate, over cells with gas.

    `population` is ``(n_iter + 1, ncell, nlevel)``, `reference` ``(ncell, nlevel)`` and
    `floor` ``(ncell,)``: the controller's residual with the reference in place of the
    previous iterate.
    """

    scale = np.maximum(reference, np.asarray(floor)[:, None])
    solved = scale > 0.0
    change = np.abs(population[:, solved] - reference[solved])
    return np.max(change / scale[solved], axis=1)


def first_settled(values, threshold):
    """Index of the first entry after which `values` never exceeds `threshold`, or None."""

    above = np.flatnonzero(np.asarray(values) > threshold)
    index = 0 if above.size == 0 else int(above[-1]) + 1
    return index if index < len(values) else None


def excitation_temperature(population, energies, degeneracies, upper, lower):
    """``T_ex`` [K] of the line `upper -> lower`; NaN where inverted or empty."""

    from ComaSpec.Utils.Constants import k_B

    g = np.asarray(degeneracies)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = population[..., lower] * g[upper] / (population[..., upper] * g[lower])
        tex = (energies[upper] - energies[lower]) / k_B / np.log(ratio)
    return np.where(tex > 0, tex, np.nan)


def run_all(args, passthrough):
    """Every (r_h, rt) case as its own process, at most `args.jobs` at a time."""

    cases = [(r_h, rt) for rt in reversed(args.rt) for r_h in reversed(args.r_h)]  # slowest first
    pending, active = list(cases), []
    logs = Path(args.out) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    failed = []
    while pending or active:
        while pending and len(active) < args.jobs:
            r_h, rt = pending.pop(0)
            cmd = [sys.executable, str(Path(__file__).resolve()), "--r-h", str(r_h),
                   "--rt", rt, *passthrough]
            log = open(logs / f"{run_name(args.tag, rt, args.acceleration, r_h)}.log", "w")
            print("start:", " ".join(cmd[1:]), flush=True)
            active.append(((r_h, rt), subprocess.Popen(cmd, stdout=log,
                                                         stderr=subprocess.STDOUT), log))
        time.sleep(1.0)
        for item in list(active):
            (r_h, rt), proc, log = item
            if proc.poll() is not None:
                log.close()
                active.remove(item)
                print(f"done: {rt} {r_h} AU, exit {proc.returncode}", flush=True)
                if proc.returncode:
                    failed.append((r_h, rt))
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--r-h", type=float, nargs="+", default=list(R_H),
                        choices=list(R_H), help="heliocentric distance(s) [AU]")
    parser.add_argument("--rt", nargs="+", default=list(RT_SOLVERS), choices=list(RT_SOLVERS))
    parser.add_argument("--acceleration", default="none",
                        help='passed to NonLTESolver(acceleration=...): "none", "ali", "auto"')
    parser.add_argument("--reference", action="store_true",
                        help="the reference run: ALI to 1e-13, tag 'reference', no time cap")
    parser.add_argument("--tag", default=None, help="file-name prefix (default: study)")
    parser.add_argument("--ncell", type=int, default=NCELL)
    parser.add_argument("--tolerance", type=float, default=None)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--max-time", type=float, default=None,
                        help="wall-time cap per run [s]; 0 for none")
    parser.add_argument("--threads", type=int, default=4, help="threads per process")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--all", action="store_true",
                        help="run every selected (r_h, rt) case as a separate process")
    parser.add_argument("--jobs", type=int, default=3, help="processes at once with --all")
    parser.add_argument("--benchmark", type=int, default=0, metavar="REPEATS",
                        help="time every case and arm one at a time, REPEATS times, and write "
                             "timing.json")
    parser.add_argument("--cores", type=int, nargs="+", default=None,
                        help="CPU numbers to pin the process to (with --benchmark)")
    args = parser.parse_args(argv)

    if args.benchmark:
        benchmark(args.benchmark, cores=args.cores, threads=args.threads, ncell=args.ncell,
                  tolerance=args.tolerance or TOLERANCE, out=args.out)
        return 0

    if args.reference:
        args.acceleration = "ali"
        args.tag = args.tag or "reference"
        args.tolerance = args.tolerance or REFERENCE_TOLERANCE
        args.max_time = 0.0 if args.max_time is None else args.max_time
        args.max_iter = args.max_iter or 5000
    args.tag = args.tag or "study"
    args.tolerance = args.tolerance or TOLERANCE

    if args.all or len(args.r_h) * len(args.rt) > 1:
        passthrough = ["--acceleration", args.acceleration, "--tag", args.tag,
                       "--ncell", str(args.ncell), "--tolerance", repr(args.tolerance),
                       "--threads", str(args.threads), "--out", args.out]
        if args.max_iter is not None:
            passthrough += ["--max-iter", str(args.max_iter)]
        if args.max_time is not None:
            passthrough += ["--max-time", repr(args.max_time)]
        failed = run_all(args, passthrough)
        return 1 if failed else 0

    run(args.r_h[0], args.rt[0], acceleration=args.acceleration, tag=args.tag,
        ncell=args.ncell, tolerance=args.tolerance, max_iter=args.max_iter,
        max_time=args.max_time, out=args.out, threads=args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
