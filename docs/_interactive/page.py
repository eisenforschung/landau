"""Phase diagram from a table of free energies. Runs in the documentation's interactive example (Pyodide) and in ordinary Python."""
import io
import json
import warnings

import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from landau.calculate import calc_phase_diagram, get_transitions, guess_mu_range
from landau.interpolate import CalphadSurface2DInterpolator, PolyFit, WhitneyTemperatureInterpolator
from landau.phases import FastInterpolatingPhase, Surface2DInterpolatingPhase, TemperatureDependentLinePhase
from landau.plot import (plot_1d_T_phase_diagram, plot_excess_free_energy, plot_mu_phase_diagram, plot_phase_diagram,
                         save_layered_svg)

STATE = {}
NAMES = {"phase": "phase", "c": "c", "x": "c", "t": "T", "f": "F"}


def read(csv, settings):
    """Read and check the table; return what the page needs for its controls."""
    df = pd.read_csv(io.StringIO(csv), comment="#", skipinitialspace=True)
    df = df.rename(columns={k: NAMES[k.strip().lower()] for k in df.columns if k.strip().lower() in NAMES})
    missing = [k for k in ("phase", "c", "T", "F") if k not in df.columns]
    if missing:
        raise ValueError(f"The CSV has no column {', '.join(missing)}. It needs phase, c, T (K), F (eV/atom).")
    df = df[["phase", "c", "T", "F"]].copy()
    df["phase"] = df["phase"].astype(str).str.strip()
    for k in "cTF":
        df[k] = pd.to_numeric(df[k], errors="coerce")
    bad = df.isna().any(axis=1).sum()
    if bad:
        raise ValueError(f"{bad} rows have an empty or non-numeric c, T or F.")
    if not df["c"].between(0, 1).all():
        raise ValueError("c must lie between 0 and 1.")
    short = df.groupby(["phase", "c"])["T"].nunique()
    if (short < 2).any():
        raise ValueError(f"Phase {short.idxmin()[0]} at c = {short.idxmin()[1]:g} has a single temperature; two is the minimum.")
    STATE.clear()
    STATE.update(df=df, settings=settings, unary=df["c"].nunique() == 1)
    lo, hi = settings.get("T") or (df["T"].min(), df["T"].max())
    phases = [{"name": n, "id": i, "data": f"{d.c.nunique()} c, {d['T'].min():.0f} to {d['T'].max():.0f} K"}
              for i, (n, d) in enumerate(df.groupby("phase", sort=False))]
    views = [["T1", "Free energy vs T"]] if STATE["unary"] else [
        ["cT", "c and T"], ["muT", "Δμ and T"], ["F", "Free energy vs c"]]
    return {"phases": phases, "views": views, "tmin": round(lo), "tmax": round(hi), "tcut": round((lo + hi) / 2)}


def build(on, shift, tmin, tmax):
    """landau phases from the table: one composition gives a line phase, several give a solution."""
    out = []
    for name, d in STATE["df"].groupby("phase", sort=False):
        if name not in on:
            continue
        lines = []
        for c, g in d.groupby("c"):
            g = g.groupby("T", as_index=False)["F"].mean()
            fit = WhitneyTemperatureInterpolator() if len(g) >= 4 else PolyFit(len(g))
            lines.append(TemperatureDependentLinePhase(name if d.c.nunique() == 1 else f"{name} {c:g}", float(c), g["T"].to_numpy(),
                                                       g["F"].to_numpy() + shift.get(name, 0) / 1000, interpolator=fit))
        cs = [p.fixed_concentration for p in lines]
        entropy = name in STATE["settings"].get("add_entropy", [])
        if len(lines) == 1:
            out.append(lines[0])
        elif min(cs) == 0 and max(cs) == 1:
            out.append(Surface2DInterpolatingPhase(
                name, lines, add_entropy=entropy, temperature_range=(tmin, tmax),
                surface_interpolator=CalphadSurface2DInterpolator(terminal_interpolator=WhitneyTemperatureInterpolator())))
        else:
            out.append(FastInterpolatingPhase(name, lines, add_entropy=entropy, concentration_range=(min(cs), max(cs))))
    return out


def invariants(df):
    """One row per temperature at which three phases coexist or a phase transforms without changing composition."""
    keep = ["boundary"] if STATE["unary"] else ["triple", "congruent"]
    d = df[df["locus"].astype(str).isin(keep) & df["stable"]]
    d = d.assign(key=d["T"].round(2))
    rows = []
    for (T, locus), g in d.groupby(["key", d["locus"].astype(str)]):
        for _, h in g.groupby(g["mu"].round(6)):
            h = h.drop_duplicates(["phase", "c"]).sort_values("c")
            what = {"triple": "three-phase", "congruent": "congruent", "boundary": "transition"}[locus]
            rows.append([f"{T:.0f}", ", ".join(h["phase"]) if STATE["unary"] else ", ".join(f"{p} ({c:.3f})" for p, c in zip(h.phase, h.c)), what])
    rows.sort(key=lambda r: -float(r[0]))
    return {"columns": ["T, K", "Phases" if STATE["unary"] else "Phases (c)", "Kind"], "rows": rows}


def extrapolated(df):
    """Name the phases that are stable outside the temperatures they were sampled at."""
    out = []
    for name, d in STATE["df"].groupby("phase", sort=False):
        s = df[(df["phase"] == name) & df["stable"]]["T"]
        # a solution is covered where all its compositions were sampled
        r = d.groupby("c")["T"].agg(["min", "max"])
        lo, hi = r["min"].max(), r["max"].min()
        if len(s) and (s.min() < lo - 1 or s.max() > hi + 1):
            out.append(f"{name} is stable from {s.min():.0f} to {s.max():.0f} K but was sampled from {lo:.0f} to {hi:.0f} K; the rest is extrapolated.")
    return out


def diagram(on, shift, tmin, tmax):
    """Phases, sampled chemical potentials and landau's table; kept until the input changes, so other views are quick."""
    key = (on, shift, tmin, tmax)
    if STATE.get("key") == key:
        return STATE["diagram"]
    s, n = STATE["settings"], STATE["settings"].get("samples_mu", 100)
    phases = build(on, dict(shift), tmin, tmax)
    if STATE["unary"]:
        mu = 0.0
    else:
        if len({getattr(p, "fixed_concentration", p.name) for p in phases}) == 1 and hasattr(phases[0], "fixed_concentration"):
            raise ValueError("The phases that are switched on all have the same composition.")
        # the range that covers all compositions differs between the coldest and the hottest temperature
        ends = np.concatenate([guess_mu_range(phases, T, n)[0] for T in (tmin, tmax)])
        mu = np.linspace(ends.min(), ends.max(), n)
    df = calc_phase_diagram(phases, np.linspace(tmin, tmax, s.get("samples_T", 50)), mu, keep_unstable=STATE["unary"])
    STATE.update(key=key, diagram=(phases, mu, df))
    return STATE["diagram"]


def draw(view, on, shift, tmin, tmax, tcut):
    if not on:
        raise ValueError("Switch on at least one phase.")
    if not tmin < tmax:
        raise ValueError("The temperature range is empty.")
    element = STATE["settings"].get("element")
    phases, mu, df = diagram(tuple(on), tuple(sorted(shift.items())), tmin, tmax)
    fig, ax = plt.subplots()
    if view == "T1":
        plot_1d_T_phase_diagram(df, ax=ax, reference_phase=phases[0].name)
    elif view == "F":
        cut = calc_phase_diagram(phases, [tcut], mu, keep_unstable=True)
        plot_excess_free_energy(cut, element=element)
        ax.set_title(f"{tcut:g} K")
    elif view == "muT":
        plot_mu_phase_diagram(df, ax=ax, element=element, transition_temperatures=True)
    else:
        plot_phase_diagram(df, ax=ax, element=element, transition_temperatures=True)
    buf = io.BytesIO()
    save_layered_svg(fig, buf, inkscape=False, bbox_inches="tight")
    plt.close("all")
    svg = buf.getvalue().decode()
    table = df[df["stable"]] if STATE["unary"] else get_transitions(df)
    cols = [k for k in ("T", "mu", "transition", "phase", "c") if k in table.columns]
    return {"svg": svg[svg.index("<svg"):], "notes": extrapolated(df), "transitions": invariants(df),
            "boundaries": table[cols].to_csv(index=False)}


def call(fn, arg):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return json.dumps({"read": read, "draw": draw}[fn](**json.loads(arg)))
    except Exception as e:
        plt.close("all")
        return json.dumps({"error": f"{type(e).__name__}: {e}" if not isinstance(e, ValueError) else str(e)})
