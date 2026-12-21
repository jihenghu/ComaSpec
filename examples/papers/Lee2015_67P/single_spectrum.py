"""Lane 2 of the Lee et al. (2015) single-spectrum retrieval: the four runs, the cache,
the cost bookkeeping and the figures (sections 4-6 of `01_single_spectrum_retrieval.ipynb`).

The retrieval itself (the forward model and the Levenberg-Marquardt / optimal-estimation
loop, sections 1-3) is passed in as two callables, so this file does not know how the
spectrum is computed:

- ``forward(x, rt_solver, acceleration) -> (spectrum, counters)``: the model spectrum on the
  data's velocity axis [K] and the cost of computing it, a dict with the keys of
  `COST_KINDS` (rule b of the round);
- ``retrieve(forward, jacobian, ...)``: the LM/OE loop.  The loop calls only ``jacobian(x)``
  (rule a).

What this file adds:

- `run_configuration` runs one of the four configurations ({Local EP, spherical Λ} ×
  {plain, ALI}) and writes ``single_spectrum/<rt>_<acceleration>.npz`` + ``.json``: the
  retrieved state and its 1σ, the cost function and the cumulative wall time after every LM
  step, the counters by kind, the machine and the git commit;
- `load_configuration` reads one back, so the notebook runs from the cache with
  ``RECOMPUTE = False``;
- `pin` / `machine_info` mirror `examples/validation/ali_convergence.py`: the process is
  pinned to a set of cores, the BLAS thread count is fixed, and the machine is recorded
  without its host name;
- the tables and the two figures of section 6.

The thread variables must be set before numpy is imported; the notebook does that in its
first cell (see `set_threads`).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = HERE / "single_spectrum"

#: The cost of a retrieval, by kind (rule b).  `forward` reports the first five for one call;
#: the harness sums them over the retrieval and adds the LM steps.
COST_KINDS = ("nonlte_solves", "iterations", "t_rt", "t_se", "t_formal")

RT_SOLVERS = ("local", "spherical")
ACCELERATIONS = ("none", "ali")
LABEL = {"local": "Local EP", "spherical": "spherical Λ", "none": "plain", "ali": "ALI"}
PARAMETERS = ("ln Q", "ln a", "ln b", "v0", "ln c")
UNITS = {"ln Q": "ln(s$^{-1}$)", "ln a": "", "ln b": "", "v0": "m/s", "ln c": "ln(m)"}

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


# --- the machine ---------------------------------------------------------------------


def set_threads(n):
    """Fix the BLAS thread count.  Call before numpy is imported."""

    for var in _THREAD_VARS:
        os.environ[var] = str(n)


def pin(cores):
    """Pin the process to `cores` (CPU numbers); no-op where affinity is not supported."""

    if cores and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cores))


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
    import numpy as np

    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return f"{blas.get('name')} {blas.get('version')}".strip()
    except Exception:
        return None


def machine_info():
    """The machine a timing was taken on: hardware, OS, libraries and load (no host name)."""

    import numpy as np
    import scipy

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
        numpy=np.__version__, scipy=scipy.__version__, blas=_blas(),
        threads={var: os.environ.get(var) for var in _THREAD_VARS},
        cpu_affinity=affinity,
        load_average=list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
    )


def git_commit():
    """HEAD of the repository the cache was written from, with ``-dirty`` if anything in the
    tree (library or example) was uncommitted at that time."""

    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                               capture_output=True, text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")      # any uncommitted change, library or example
    except (OSError, subprocess.CalledProcessError):
        return None


def machine_caption(machine, threads=None):
    """One line for the foot of a figure: CPU, cores used, memory, BLAS, Python.

    Pass `threads` from the cached run (``summary["settings"]["threads"]``), not from the
    environment of the reader; without it the BLAS threads recorded in `machine` are used."""

    import re

    cpu = re.sub(r"\s+\d+-Cores?$", "", machine.get("cpu") or "")
    cpu = re.sub(r"\(R\)|\(TM\)|CPU\s*", "", cpu).strip()
    aff = machine.get("cpu_affinity")
    pinned = aff and machine.get("logical_cpus") and len(aff) < machine["logical_cpus"]
    cores = (f"pinned to {len(aff)} CPUs" if pinned
             else f"{machine.get('physical_cores')} physical cores, not pinned")
    thr = threads or (machine.get("threads") or {}).get("OMP_NUM_THREADS")
    parts = [cpu, cores + (f", {thr} BLAS threads" if thr else ""),
             f"{machine.get('memory_gib')} GiB" if machine.get("memory_gib") else None,
             machine.get("blas"), f"Python {machine.get('python')}",
             f"numpy {machine.get('numpy')}"]
    return "; ".join(p for p in parts if p)


# --- counting the cost ---------------------------------------------------------------


def zero_counters():
    return {kind: 0 for kind in COST_KINDS}


def add_counters(total, part):
    for kind in COST_KINDS:
        total[kind] = total.get(kind, 0) + part.get(kind, 0)
    return total


def counting(forward, rt_solver, acceleration, ledger):
    """Wrap `forward` so every call adds its counters to `ledger` (a dict).

    The wrapped function has the signature the LM loop wants, ``f(x) -> spectrum``, and the
    wall time of each call is added to ``ledger["t_forward"]``.  A call at the same x as the
    previous one returns that spectrum without a solve, so the forward-difference Jacobian at
    an accepted state costs five solves, not six: the loop evaluated F(x) when it accepted x.
    """

    import numpy as np

    last = {}                                        # the most recent (x, spectrum)

    def f(x):
        x = np.array(x, dtype=float)
        if "x" in last and np.array_equal(last["x"], x):
            return last["spectrum"].copy()           # the loop already has F(x): no new solve
        t0 = time.perf_counter()
        spectrum, counters = forward(x, rt_solver, acceleration)
        add_counters(ledger, counters)
        ledger["t_forward"] = ledger.get("t_forward", 0.0) + time.perf_counter() - t0
        ledger["forward_calls"] = ledger.get("forward_calls", 0) + 1
        last["x"], last["spectrum"] = x, np.asarray(spectrum, dtype=float)
        return last["spectrum"].copy()

    return f


def forward_difference_jacobian(f, steps):
    """``jacobian(x)`` by forward differences with the per-parameter `steps` (lane 3 fixes them)."""

    import numpy as np

    steps = np.asarray(steps, dtype=float)

    def jacobian(x):
        x = np.asarray(x, dtype=float)
        y0 = f(x)
        K = np.empty((y0.size, x.size))
        for j in range(x.size):
            xj = x.copy()
            xj[j] += steps[j]
            K[:, j] = (f(xj) - y0) / steps[j]
        return K

    return jacobian


# --- one configuration, cached ---------------------------------------------------------


def cache_name(rt_solver, acceleration):
    return f"{rt_solver}_{acceleration}"


def run_configuration(rt_solver, acceleration, *, forward, retrieve, y, sigma, x_prior,
                      sigma_prior, steps, cache=CACHE, settings=None, tag=None,
                      retrieve_kwargs=None, verbose=True):
    """Run one retrieval and write it to the cache; return what `load_configuration` returns.

    `retrieve(f, jacobian, y, sigma, x_prior, sigma_prior) -> dict` is the LM/OE loop of
    section 3.  It must return ``x_hat``, ``covariance`` (posterior), ``cost`` (the cost
    function after every LM step, starting with the prior state) and ``converged``; the
    harness adds the wall time after every step through the callback the loop receives as
    ``on_step`` when it accepts one.  `retrieve_kwargs` (for instance ``max_steps``) are passed
    on to the loop and recorded in the summary.  The summary counters and ``wall_time`` cover
    the whole loop, including the Jacobian the loop takes at ``x_hat`` for the posterior
    covariance; ``counters_per_step`` and ``wall`` in the npz end at the last accepted step.
    """

    import numpy as np

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    name = cache_name(rt_solver, acceleration) + (f"_{tag}" if tag else "")
    ledger = zero_counters()
    f = counting(forward, rt_solver, acceleration, ledger)
    jacobian = forward_difference_jacobian(f, steps)

    wall = [0.0]                                     # cumulative wall time after each LM step
    cost_ledger = [dict(ledger)]                     # counters after each LM step
    t_start = time.perf_counter()

    def on_step(step_cost):
        wall.append(time.perf_counter() - t_start)
        cost_ledger.append(dict(ledger))

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
    result = retrieve(f, jacobian, y, sigma, x_prior, sigma_prior, on_step=on_step,
                      **(retrieve_kwargs or {}))
    t_total = time.perf_counter() - t_start
    ledger_final = dict(ledger)                      # the whole loop, incl. the Jacobian at x_hat
    model = f(result["x_hat"])                        # the fit: one more forward, outside counters and wall_time

    x_hat = np.asarray(result["x_hat"], dtype=float)
    cov = np.asarray(result["covariance"], dtype=float)
    cost = np.asarray(result["cost"], dtype=float)
    n_steps = cost.size - 1
    summary = dict(
        rt_solver=rt_solver, acceleration=acceleration, tag=tag,
        converged=bool(result.get("converged", False)), lm_steps=int(n_steps),
        x_hat=x_hat.tolist(), x_sigma=np.sqrt(np.diag(cov)).tolist(),
        cost_final=float(cost[-1]), wall_time=float(t_total),
        counters={k: (int(v) if isinstance(v, (int, np.integer)) else float(v))
                  for k, v in ledger_final.items()},
        settings=settings or {}, retrieve_kwargs=retrieve_kwargs or {},
        started_utc=started, load_average_before=load,
        machine=machine_info(), git_commit=git_commit(),
        extra_forward_calls=1,
        extra_forward_note=("model in the npz is one more forward call at x_hat after the loop; it is not in "
                            "counters or wall_time, which cover the LM loop including the Jacobian at x_hat."),
    )
    np.savez(cache / f"{name}.npz", x_hat=x_hat, covariance=cov, cost=cost,
             wall=np.asarray(wall), model=np.asarray(model, dtype=float),
             counters_per_step=np.array([[c.get(k, 0) for k in COST_KINDS] for c in cost_ledger],
                                        dtype=float))
    (cache / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    if verbose:
        print(f"{LABEL[rt_solver]:12s} {LABEL[acceleration]:5s}: {n_steps} LM steps, "
              f"{ledger_final['nonlte_solves']} non-LTE solves, "
              f"{ledger_final['iterations']} iterations, {t_total:.1f} s, "
              f"cost {cost[-1]:.2f}, converged={summary['converged']}")
    return load_configuration(rt_solver, acceleration, cache=cache, tag=tag)


def load_configuration(rt_solver, acceleration, *, cache=CACHE, tag=None):
    """One cached run: the arrays as a dict plus its JSON summary as ``"summary"``."""

    import numpy as np

    name = cache_name(rt_solver, acceleration) + (f"_{tag}" if tag else "")
    with np.load(Path(cache) / f"{name}.npz") as data:
        run = {key: data[key] for key in data.files}
    run["summary"] = json.loads((Path(cache) / f"{name}.json").read_text())
    return run


def run_all(*, recompute, **kwargs):
    """The four configurations, from the cache unless `recompute`."""

    runs = {}
    for rt_solver in RT_SOLVERS:
        for acceleration in ACCELERATIONS:
            if recompute:
                runs[rt_solver, acceleration] = run_configuration(rt_solver, acceleration, **kwargs)
            else:
                runs[rt_solver, acceleration] = load_configuration(
                    rt_solver, acceleration, cache=kwargs.get("cache", CACHE))
    return runs


# --- tables ------------------------------------------------------------------------------


def results_table(runs):
    """Retrieved parameters ± 1σ per configuration, as rows of strings."""

    import numpy as np

    head = ["configuration"] + list(PARAMETERS) + ["cost", "LM steps", "converged"]
    rows = [head]
    for (rt, acc), run in runs.items():
        s = run["summary"]
        cells = [f"{LABEL[rt]}, {LABEL[acc]}"]
        for value, err in zip(s["x_hat"], s["x_sigma"]):
            cells.append(f"{value:.4g} ± {err:.2g}")
        cells += [f"{s['cost_final']:.2f}", str(s["lm_steps"]), str(s["converged"])]
        rows.append(cells)
    return rows


def cost_table(runs):
    """The cost of each retrieval by kind (rule b)."""

    head = ["configuration", "non-LTE solves", "iterations", "RT [s]", "SE [s]",
            "formal [s]", "forward [s]", "LM steps", "wall [s]"]
    rows = [head]
    for (rt, acc), run in runs.items():
        s, c = run["summary"], run["summary"]["counters"]
        rows.append([f"{LABEL[rt]}, {LABEL[acc]}", str(int(c["nonlte_solves"])),
                     str(int(c["iterations"])), f"{c['t_rt']:.2f}", f"{c['t_se']:.2f}",
                     f"{c['t_formal']:.2f}", f"{c.get('t_forward', 0.0):.2f}",
                     str(s["lm_steps"]), f"{s['wall_time']:.2f}"])
    return rows


def print_table(rows):
    widths = [max(len(r[j]) for r in rows) for j in range(len(rows[0]))]
    for i, row in enumerate(rows):
        print("  ".join(cell.ljust(w) if j == 0 else cell.rjust(w)
                        for j, (cell, w) in enumerate(zip(row, widths))))
        if i == 0:
            print("  ".join("-" * w for w in widths))


# --- figures -----------------------------------------------------------------------------

COLOR = {"local": "#4C72B0", "spherical": "#C44E52"}
STYLE = {"none": dict(ls="--", lw=1.4), "ali": dict(ls="-", lw=2.0)}


def plot_fits(runs, velocity, y, sigma, *, window=2.0):
    """The data, the four fits and their residuals in σ units."""

    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True, constrained_layout=True,
                                  gridspec_kw=dict(height_ratios=[3, 1.3]))
    sel = np.abs(velocity) <= window
    ax.errorbar(velocity[sel], y[sel], yerr=sigma, fmt=".", color="0.35", ms=3, lw=0.6,
                label="MIRO 2014-08-07 10:00 UTC")
    for (rt, acc), run in runs.items():
        label = f"{LABEL[rt]}, {LABEL[acc]}"
        ax.plot(velocity[sel], run["model"][sel], color=COLOR[rt], label=label, **STYLE[acc])
        axr.plot(velocity[sel], (y[sel] - run["model"][sel]) / sigma, color=COLOR[rt],
                 **STYLE[acc])
    axr.axhline(0, color="k", lw=0.6)
    axr.axhspan(-1, 1, color="0.9", lw=0, zorder=0)
    ax.set_ylabel(r"$T_A$ (continuum removed) [K]")
    axr.set(xlabel="Doppler velocity [km/s]", ylabel=r"residual / $\sigma$")
    ax.legend(fontsize=9, frameon=False)
    ax.set_title(r"o-H$_2$O 1$_{10}$-1$_{01}$ 556.936 GHz, nadir on the nucleus")
    return fig


def plot_speedup(runs, *, caption=None, notes=None):
    """The final figure: (a) wall time per retrieval, non-LTE vs formal solution, with the
    speed-up of ALI over plain iteration per solver; (b) cost function vs cumulative wall
    time of the LM steps. `notes` maps a solver to a short remark printed under its
    speed-up label (for example a timing caveat)."""

    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True,
                                     gridspec_kw=dict(width_ratios=[1, 1.25]))
    # (a) stacked bars on a log axis, so the Local EP bars stay readable next to the spherical ones
    from matplotlib.patches import Patch

    order = [(rt, acc) for rt in RT_SOLVERS for acc in ACCELERATIONS]
    xs = np.arange(len(order))
    nonlte = np.array([runs[k]["summary"]["counters"]["t_rt"]
                       + runs[k]["summary"]["counters"]["t_se"] for k in order])
    formal = np.array([runs[k]["summary"]["counters"]["t_formal"] for k in order])
    other = np.array([runs[k]["summary"]["wall_time"] for k in order]) - nonlte - formal
    other = np.clip(other, 0, None)
    total = nonlte + formal + other
    colors = [COLOR[k[0]] for k in order]
    ax_a.bar(xs, nonlte, color=colors)
    ax_a.bar(xs, formal, bottom=nonlte, color=colors, alpha=0.45)
    ax_a.bar(xs, other, bottom=nonlte + formal, color="white", edgecolor="0.5", lw=0.6)
    for i in range(len(order)):
        ax_a.text(i, total[i] * 1.08, f"{total[i]:.0f} s", ha="center", va="bottom", fontsize=8)
    ax_a.set_yscale("log")
    top = float(total.max()) * 12.0
    ax_a.set_ylim(float(total.min()) / 4.0, top)
    for j, rt in enumerate(RT_SOLVERS):
        t_plain = runs[rt, "none"]["summary"]["wall_time"]
        t_ali = runs[rt, "ali"]["summary"]["wall_time"]
        ax_a.annotate(f"ALI speed-up {t_plain / t_ali:.2f}x", xy=(2 * j + 0.5, top / 1.6),
                      ha="center", va="top", fontsize=9, color=COLOR[rt])
        if notes and notes.get(rt):
            ax_a.annotate(notes[rt], xy=(2 * j + 0.5, top / 3.0), ha="center", va="top",
                          fontsize=6.5, color="0.35")
    ax_a.set_xticks(xs, [f"{LABEL[rt]}\n{LABEL[acc]}" for rt, acc in order], fontsize=9)
    ax_a.set_ylabel("wall time per retrieval [s]")
    # bar colour is the solver; the shade is the part of the wall time
    handles = [Patch(facecolor="0.3", label="non-LTE (RT + SE)"),
               Patch(facecolor="0.3", alpha=0.45, label="formal solution"),
               Patch(facecolor="white", edgecolor="0.5", label="other (LM algebra)")]
    ax_a.legend(handles=handles, fontsize=8, frameon=False, loc="upper center",
                bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax_a.set_title("(a) cost of one retrieval", loc="left", fontsize=10)
    # (b) cost function vs cumulative wall time
    for (rt, acc), run in runs.items():
        ax_b.plot(run["wall"], run["cost"], marker="o", ms=3, color=COLOR[rt],
                  label=f"{LABEL[rt]}, {LABEL[acc]}", **STYLE[acc])
    ax_b.set_yscale("log")
    ax_b.set(xlabel="cumulative wall time [s]", ylabel=r"cost function $J(x)$")
    ax_b.legend(fontsize=8, frameon=False)
    ax_b.set_title("(b) convergence of the LM iteration", loc="left", fontsize=10)
    for ax in (ax_a, ax_b):
        ax.spines[["top", "right"]].set_visible(False)
    if caption:
        fig.text(0.01, -0.02, caption, fontsize=7.5, color="0.35", ha="left", va="top")
    return fig
