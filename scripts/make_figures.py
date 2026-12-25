"""Diagnostic figures for Parts II and III (FHLB 5 09/28/29, data of 2026-11-23).

Outputs (figures/ and results/):
1. vcub_calibration_targets.png       VCUB ATM normal vol surface with the 8 co-terminal swaptions marked.
2. pde_value_surface.png               Callable bond value V(t, r) from the PDE, with the issuer's call
                                       boundary r*(t) on every notice date  (+ results/call_boundary.csv).
3. pde_convergence_ablation.png        2x2 ablation (smoothing on/off x exact f on/off) plus implicit Euler:
                                       left, European option error vs the closed form; right, callable bond
                                       change between successive grids  (+ results/pde_convergence_ablation.csv).
4. oas_vs_sigma.png                    OAS vs sigma (a fixed) at the bid, mid and ask prices
                                       (+ results/oas_vs_sigma.csv).
5. takeaway_convergence_ratios.png  (answer slide)     Error ratio per grid halving of the final scheme (option and
                                       callable), read from results/pde_convergence_ablation.csv.
   takeaway_spread.png                 Mid-price Z-spread = OAS + option cost, read from results/oas_deep_dive.csv.
   takeaway_oas_ranges.png             OAS range by source of uncertainty around the mid OAS, read from
                                       results/oas_error_budget.csv (run scripts/oas_error_budget.py first).

7. pde_convergence_order.png           Observed convergence order p = log2(ratio) per grid halving for each variant
                                       of figure 3 (option and callable), read from results/pde_convergence_ablation.csv.

6. spread_decomposition.png           Z-spread = OAS + option cost at the bid, mid and ask prices, read from
                                       results/oas_deep_dive.csv (run scripts/run_callable.py first).

Usage: python scripts/make_figures.py [vcub] [surface] [ablation] [oas] [takeaways] [spread] [order]   (default: all)

Scheme variants in figure 3 (same grids, Delta t halved with Delta x):
- smoothing = Rannacher start-up steps + cell averaging of kinked payoffs (on/off);
- exact f   = exact step average of f(0,t) (on) vs f(0,t) at the step midpoint (off);
- the four Crank-Nicolson combinations; "both" is the production solver (hwoas.pricing.pde.solve);
- implicit Euler (theta = 1) with both fixes, a first-order reference.
The variants are re-implemented here (pde_variant) only to switch these features; the
production solver is unchanged.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from hwoas.curve.bootstrap import bootstrap
from hwoas.curve.sofr_curve import formal_inputs, year
from hwoas.marketdata.vols import read_vcub
from hwoas.model.calibration import calibrate_sigma, coterminal_swaptions
from hwoas.model.hull_white import HullWhite
from hwoas.numerics.linalg import solve_tridiagonal
from hwoas.plotting import BENCHMARK, COLORS, MODEL, figure, save
from hwoas.pricing.bonds import SETTLEMENT, load_deep_dive
from hwoas.pricing.callable_bond import bond_events, solve_oas
from hwoas.pricing.pde import Event, Grid, cashflow, solve

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
A = 0.03
END = date(2029, 9, 28)


def pde_variant(model, events, spread=0.0, grid=Grid(), exact_f=True, record=None, theta=0.5):
    """Same scheme as hwoas.pricing.pde.solve, with switchable features.

    record(kind, t, x, V, event): called with kind="step" after every time step and
    kind="call" with the continuation value just before each kink event is applied.
    theta = 0.5 is Crank-Nicolson; theta = 1 is implicit Euler (then Rannacher steps change nothing).
    """
    events = sorted(events, key=lambda e: e.t)
    T_end = events[-1].t
    a, sig2 = model.a, model.sigma ** 2
    L = grid.n_sd * np.sqrt(model.y(T_end))
    x = np.linspace(-L, L, grid.m + 1)
    dx = x[1] - x[0]
    xi = x[1:-1]

    def step(V, t_hi, t_lo, theta):
        dt = t_hi - t_lo
        tm = 0.5 * (t_hi + t_lo)
        mu = model.y(tm) - a * xi
        if exact_f:
            f = float(np.log(model.P0(t_lo) / model.P0(t_hi))) / dt
        else:
            f = float(model.f0(tm))
        r = xi + f + spread
        lo = sig2 / (2 * dx * dx) - mu / (2 * dx)
        di = -sig2 / (dx * dx) - r
        up = sig2 / (2 * dx * dx) + mu / (2 * dx)
        d_eff, u_eff, l_eff = di.copy(), up.copy(), lo.copy()
        d_eff[0] += 2 * lo[0]
        u_eff[0] -= lo[0]
        d_eff[-1] += 2 * up[-1]
        l_eff[-1] -= up[-1]
        Vi = V[1:-1]
        LV = d_eff * Vi
        LV[1:] += l_eff[1:] * Vi[:-1]
        LV[:-1] += u_eff[:-1] * Vi[1:]
        rhs = Vi + (1 - theta) * dt * LV
        new = solve_tridiagonal(-theta * dt * l_eff[1:], 1 - theta * dt * d_eff, -theta * dt * u_eff[:-1], rhs)
        out = np.empty_like(V)
        out[1:-1] = new
        out[0] = 2 * new[0] - new[1]
        out[-1] = 2 * new[-1] - new[-2]
        return out

    V = np.zeros_like(x)
    t_hi, idx, kink_pending = T_end, len(events) - 1, False
    while True:
        while idx >= 0 and abs(events[idx].t - t_hi) < 1e-12:
            ev = events[idx]
            if ev.kink and record:
                record("call", t_hi, x, V.copy(), ev)
            if ev.kink and grid.smooth:
                off = (np.arange(grid.n_sub) + 0.5) / grid.n_sub - 0.5
                xs = (x[:, None] + off[None, :] * dx).ravel()
                V = ev.apply(np.interp(xs, x, V), xs).reshape(len(x), grid.n_sub).mean(axis=1)
            else:
                V = ev.apply(V, x)
            kink_pending |= ev.kink or idx == len(events) - 1
            idx -= 1
        if t_hi <= 0:
            break
        t_next = events[idx].t if idx >= 0 and events[idx].t > 0 else 0.0
        n = max(1, int(np.ceil((t_hi - t_next) / grid.dt_max - 1e-9)))
        nodes = np.linspace(t_hi, t_next, n + 1)
        for k in range(n):
            if kink_pending and grid.rannacher:
                mid = 0.5 * (nodes[k] + nodes[k + 1])
                V = step(step(V, nodes[k], mid, 1.0), mid, nodes[k + 1], 1.0)
                kink_pending = False
            else:
                V = step(V, nodes[k], nodes[k + 1], theta)
            if record:
                record("step", nodes[k + 1], x, V, None)
        t_hi = t_next
    return float(V[grid.m // 2])


def fig_vcub(sws):
    E, T, V = read_vcub()
    ie = [i for i, e in enumerate(E) if e <= 5.0 + 1e-9]
    it = [j for j, t in enumerate(T) if t <= 10.0 + 1e-9]
    sub = 1e4 * V[np.ix_(ie, it)]
    elab = [f"{round(E[i] * 12)}M" if E[i] < 1 else f"{E[i]:g}Y" for i in ie]
    tlab = [f"{T[j]:g}Y" for j in it]
    # marker positions in index coordinates (linear in years between grid columns)
    pe = [np.interp(s.expiry, E[ie], np.arange(len(ie))) for s in sws]
    tenor = [max((s.pay_times[-1] - s.expiry), T[0]) for s in sws]
    pt = [np.interp(t, T[it], np.arange(len(it))) for t in tenor]
    with figure(figsize=(7.2, 4.6)) as fig:
        ax = fig.add_subplot(111)
        im = ax.imshow(sub, cmap="Blues", aspect="auto", origin="upper")
        for i in range(sub.shape[0]):
            for j in range(sub.shape[1]):
                ax.text(j, i, f"{sub[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if sub[i, j] > sub.mean() + 0.3 * sub.std() else "#1a1a1a")
        ax.plot(pt, pe, "o-", color=COLORS["red"], ms=7, mfc="none", mew=1.6, lw=1)
        ax.annotate("8 co-terminal swaptions: expiry = call date,\nswap ends 9/28/2029 (tenor < 1Y uses the 1Y column)",
                    xy=(pt[5], pe[5]), xytext=(len(it) - 0.55, len(ie) - 1.6), ha="right", va="center", fontsize=8.5,
                    color=COLORS["red"], bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLORS["red"], lw=0.6),
                    arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=0.9))
        ax.set_xticks(range(len(it)), tlab)
        ax.set_yticks(range(len(ie)), elab)
        ax.set(xlabel="Underlying swap tenor", ylabel="Option expiry")
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="bp")
        save(fig, FIG / "vcub_calibration_targets.png")


def fig_value_surface(hw, bond, s):
    snaps, calls = [], []

    def rec(kind, t, x, V, ev):
        if kind == "step" and (not snaps or snaps[-1][0] - t >= 7 / 365):
            snaps.append((t, V.copy()))
        if kind == "call":
            # the issuer calls where continuation > value of the called bond, i.e. x below x*
            d = V - ev.called(x)
            k = np.where((d[:-1] > 0) & (d[1:] <= 0))[0]
            xs = float(x[k[0]] - d[k[0]] * (x[k[0] + 1] - x[k[0]]) / (d[k[0] + 1] - d[k[0]])) if len(k) else np.nan
            calls.append((t, xs))

    pde_variant(hw, bond_events(hw, bond, s), s, Grid(), True, rec)
    x = np.linspace(-Grid().n_sd * np.sqrt(hw.y(snaps[0][0])), Grid().n_sd * np.sqrt(hw.y(snaps[0][0])), Grid().m + 1)
    snaps = snaps[::-1]
    t = np.array([a for a, _ in snaps])
    Vm = np.array([v for _, v in snaps])
    f = np.array([float(hw.f0(tt)) for tt in t])
    R = 100 * (x[None, :] + f[:, None] + s)            # short rate incl. OAS, %
    Tm = np.repeat(t[:, None], len(x), axis=1)
    # decisions are recorded backward in time: last call date first
    cb = pd.DataFrame([{"call_date": cd, "notice_date": bond.notice_date(cd), "notice_years": tn, "x_star": xs,
                        "r_star_pct": 100 * (xs + float(hw.f0(tn)) + s),
                        "r_star_ex_oas_pct": 100 * (xs + float(hw.f0(tn)))}
                       for cd, (tn, xs) in zip(reversed(bond.call_dates), calls, strict=True)])
    cb.to_csv(RES / "call_boundary.csv", index=False, float_format="%.4f")
    with figure(figsize=(7.6, 4.4)) as fig:
        ax = fig.add_subplot(111)
        mask = (R > -1) & (R < 10)
        Vp = np.where(mask, Vm, np.nan)
        pc = ax.pcolormesh(Tm, R, Vp, cmap="Blues", shading="gouraud", vmin=95, vmax=106)
        ax.plot(cb["notice_years"], cb["r_star_pct"], "o-", color=COLORS["red"], ms=5, lw=1.3,
                label="Call boundary r* on the notice dates: issuer calls below it")
        ax.plot(t, 100 * (f + s), color="#1a1a1a", lw=1, ls="--", label="Today's forward rate f(0,t) + OAS")
        for tc in cb["notice_years"]:
            ax.axvline(tc, color="#ffffff", lw=0.5, alpha=0.6)
        ax.set(xlim=(0, t[-1]), ylim=(-1, 10), xlabel="Years from 2026-11-23",
               ylabel="Short rate r = x + f(0,t) + OAS (%)")
        fig.colorbar(pc, ax=ax, fraction=0.035, pad=0.02, label="Value per 100")
        ax.text(2.05, 2.0, "Issuer calls\n(rates below r*)", color="white", fontsize=9, ha="center")
        ax.text(1.2, 7.5, "Bond stays outstanding\n(rates above r*)", color=COLORS["model"], fontsize=9, ha="center")
        ax.legend(loc="upper right", fontsize=8)
        save(fig, FIG / "pde_value_surface.png")
    return cb


def fig_ablation(hw, bond, s):
    """2x2 ablation + implicit Euler. European option: error vs the Jamshidian closed form.
    Callable bond at the OAS s: no closed form, so |P(m) - P(m/2)| between successive grids;
    for an order-p scheme these changes shrink by 2^p per halving."""
    t_exp = year(bond.call_dates[0])
    dates, amt = bond.cashflows()
    t_cf = np.array([year(d) for d in dates])
    keep = t_cf > t_exp
    exact = hw.coupon_bond_option(t_exp, t_cf[keep], amt[keep], 100.0, call=True)
    ev_euro = [cashflow(ti, ci) for ti, ci in zip(t_cf[keep], amt[keep])] + \
              [Event(t_exp, lambda V, x: np.maximum(V - 100.0, 0.0), kink=True)]
    ev_call = bond_events(hw, bond, s)
    # (label, smoothing, exact f, theta)
    variants = [("CN, no fixes", False, False, 0.5),
                ("CN + smoothing", True, False, 0.5),
                ("CN + exact f", False, True, 0.5),
                ("CN + both (final)", True, True, 0.5),
                ("Implicit Euler + both", True, True, 1.0)]
    rows = []
    for m, dt in [(50, 1 / 12), (100, 1 / 24), (200, 1 / 48), (400, 1 / 96), (800, 1 / 192), (1600, 1 / 384)]:
        for name, sm, ef, th in variants:
            g = Grid(m=m, dt_max=dt, rannacher=sm, smooth=sm)
            if sm and ef and th == 0.5:
                ve, vc = solve(hw, ev_euro, grid=g), solve(hw, ev_call, s, g)
            else:
                ve, vc = pde_variant(hw, ev_euro, 0.0, g, ef, theta=th), pde_variant(hw, ev_call, s, g, ef, theta=th)
            rows.append({"variant": name, "smoothing": sm, "exact_f": ef, "theta": th, "m": m,
                         "dt_days": 365 * dt, "euro_error": ve - exact, "callable_pv": vc})
    df = pd.DataFrame(rows)
    gb = df.groupby("variant", sort=False)
    df["euro_abs_error"] = df["euro_error"].abs()
    df["euro_ratio"] = gb["euro_abs_error"].shift(1) / df["euro_abs_error"]
    df["callable_change"] = gb["callable_pv"].diff().abs()
    df["callable_ratio"] = df.groupby("variant", sort=False)["callable_change"].shift(1) / df["callable_change"]
    df.to_csv(RES / "pde_convergence_ablation.csv", index=False, float_format="%.6e")
    styles = [dict(color=COLORS["benchmark"], lw=1.4, ls="--", marker="s", ms=4),
              dict(color="#7aa0d6", lw=1.4, marker="^", ms=5),
              dict(color="#d08c2a", lw=1.4, marker="v", ms=5),
              dict(**MODEL, marker="o", ms=5),
              dict(color=COLORS["red"], lw=1.4, ls="-.", marker="D", ms=4)]
    ms = np.array([50, 100, 200, 400, 800, 1600])
    with figure(figsize=(9.6, 5.4)) as fig:
        axes = fig.subplots(1, 2)
        for ax, col, xs, title in [
                (axes[0], "euro_abs_error", ms, "Option: |PDE − closed form| per 100"),
                (axes[1], "callable_change", ms[1:], "Callable: |P(m) − P(m/2)| per 100")]:
            for (name, *_), st in zip(variants, styles):
                d = df[df["variant"] == name].dropna(subset=[col])
                ax.loglog(d["m"], d[col], label=name, **st)
            fin = df[(df["variant"] == "CN + both (final)")].dropna(subset=[col])
            ie = df[(df["variant"] == "Implicit Euler + both")].dropna(subset=[col])
            y2 = fin[col].iloc[0] * (xs[0] / xs) ** 2
            y1 = ie[col].iloc[0] * (xs[0] / xs) ** 1
            ax.loglog(xs, y2 / 2.5, color=COLORS["guide"], lw=0.8, ls=":", label="slope −2 / −1 (reference)")
            ax.loglog(xs, y1 * 2.5, color=COLORS["guide"], lw=0.8, ls=":")
            ax.set_xticks(list(xs), [str(v) for v in xs])
            ax.minorticks_off()
            ax.set(xlabel="x intervals m (Δt halved with Δx)", ylabel=title)
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        save(fig, FIG / "pde_convergence_ablation.png")
    return df


def fig_oas_sigma(curve, bond, px, sigma):
    ks = np.round(np.arange(0.6, 1.401, 0.1), 2)
    rows = []
    for k in ks:
        hw = HullWhite(curve, A, k * sigma)
        for key in ("bid", "hp_mid", "ask"):
            r = solve_oas(hw, bond, px[key])
            rows.append({"sigma_multiple": k, "sigma_bp": 1e4 * k * sigma, "price": key, "clean": px[key],
                         "oas_bp": r.oas_bp, "option_value": r.option_value})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "oas_vs_sigma.csv", index=False, float_format="%.4f")
    p = df.pivot(index="sigma_bp", columns="price", values="oas_bp")
    with figure(figsize=(6.6, 4.2)) as fig:
        ax = fig.add_subplot(111)
        ax.fill_between(p.index, p["ask"], p["bid"], color=COLORS["shade"], label="Bid–ask price range")
        ax.plot(p.index, p["hp_mid"], **MODEL, marker="o", ms=4, label="Mid price (BVAL 99.3805)")
        ax.axvline(1e4 * sigma, color=COLORS["red"], lw=1, ls="--")
        base = p.loc[p.index[np.argmin(abs(p.index - 1e4 * sigma))], "hp_mid"]
        ax.annotate(f"calibrated σ = {1e4 * sigma:.1f} bp\nOAS = {base:.1f} bp", xy=(1e4 * sigma, base),
                    xytext=(1e4 * sigma + 8, base + 10), fontsize=8.5, color=COLORS["red"],
                    arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=0.9))
        ax.set(xlabel="Hull-White σ (bp), a = 0.03 fixed", ylabel="OAS (bp)")
        ax.legend(fontsize=8, loc="upper right")
        save(fig, FIG / "oas_vs_sigma.png")
    return df


def fig_takeaways():
    """Two summary figures for the answer slide (slide 2), from results already on disk."""
    ab = pd.read_csv(RES / "pde_convergence_ablation.csv")
    fin = ab[ab["variant"] == "CN + both (final)"].set_index("m")
    ms = list(fin.index)
    steps = [f"{ms[i - 1]}→{ms[i]}" for i in range(1, len(ms))]
    euro = fin["euro_ratio"].values[1:]
    call = fin["callable_ratio"].values[1:]          # first entry NaN: needs two differences
    with figure(figsize=(5.8, 4.1)) as fig:
        ax = fig.add_subplot(111)
        xx = np.arange(len(steps))
        w = 0.36
        b1 = ax.bar(xx - w / 2 - 0.01, euro, w, color=COLORS["model"], label="Option vs closed form")
        b2 = ax.bar(xx + w / 2 + 0.01, call, w, color="#7aa0d6", label="Callable, successive grids")
        for bars, vals in ((b1, euro), (b2, call)):
            for r, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(r.get_x() + r.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=9, color=COLORS["note"])
        xr = len(steps) - 0.45
        ax.axhline(4.0, color=COLORS["red"], lw=1.0, ls="--")
        ax.text(xr + 0.05, 4.0, "4 = second\norder", ha="left", va="center", fontsize=9, color=COLORS["red"])
        ax.axhline(2.0, color=COLORS["guide"], lw=0.8, ls=":")
        ax.text(xr + 0.05, 2.0, "2 = first\norder", ha="left", va="center", fontsize=9, color=COLORS["muted"])
        ax.set_xticks(xx, steps)
        ax.set(xlim=(-0.6, xr), ylim=(0, 5.0), ylabel="Error ratio per halving",
               xlabel="Grid refinement m")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
        save(fig, FIG / "takeaway_convergence_ratios.png")

    bud = pd.read_csv(RES / "oas_error_budget.csv").dropna(subset=["oas_low_bp"])
    keep = {"sigma +- 20% (stress)": "σ ± 20% (stress)",
            "BVAL bid/ask price": "BVAL bid / ask",
            "sigma +- calibration RMSE (1.13 bp)": "σ ± calibration RMSE",
            "a = 0.01 to 0.05 (sigma recalibrated)": "a = 0.01 to 0.05",
            "PDE discretization (direct, Richardson)": "PDE grid error"}
    bud = bud[bud["source"].isin(keep)].copy()
    bud["width"] = bud["oas_high_bp"] - bud["oas_low_bp"]
    bud = bud.sort_values("width")                    # widest at the top
    base = float(bud["oas_base_bp"].iloc[0])
    with figure(figsize=(5.8, 4.1)) as fig:
        ax = fig.add_subplot(111)
        y = np.arange(len(bud))
        ax.barh(y, bud["width"], left=bud["oas_low_bp"], height=0.55, color=COLORS["model"])
        for yi, lo, hi in zip(y, bud["oas_low_bp"], bud["oas_high_bp"]):
            if hi - lo > 1.5:
                ax.text(lo - 0.4, yi, f"{lo:.1f}", ha="right", va="center", fontsize=9, color=COLORS["note"])
                ax.text(hi + 0.4, yi, f"{hi:.1f}", ha="left", va="center", fontsize=9, color=COLORS["note"])
            else:
                ax.text(hi + 0.4, yi, f"{lo:.2f}–{hi:.2f}", ha="left", va="center", fontsize=9, color=COLORS["note"])
        ax.axvline(base, color=COLORS["red"], lw=1.0, ls="--")
        ax.text(base, len(bud) - 0.45, f"mid OAS {base:.1f} bp", ha="center", va="bottom", fontsize=9,
                color=COLORS["red"], bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.set_yticks(y, [keep[s] for s in bud["source"]])
        ax.set(xlim=(5, 41), ylim=(-0.6, len(bud) - 0.1), xlabel="OAS (bp)")
        save(fig, FIG / "takeaway_oas_ranges.png")


def fig_takeaway_spread():
    """Answer slide: mid-price Z-spread = OAS + option cost, from results/oas_deep_dive.csv."""
    d = pd.read_csv(RES / "oas_deep_dive.csv").set_index("price_source").loc["BVAL mid (HP)"]
    o, c, z = d["oas_bp"], d["option_cost_bp"], d["z_spread_bp"]
    with figure(figsize=(5.8, 2.9)) as fig:
        ax = fig.add_subplot(111)
        ax.barh(0, o, height=0.5, color=COLORS["model"])
        ax.barh(0, c, left=o, height=0.5, color=COLORS["benchmark"])
        ax.text(o / 2, 0, f"{o:.1f}", ha="center", va="center", fontsize=13, color="white", fontweight="bold")
        ax.text(o + c / 2, 0, f"{c:.1f}", ha="center", va="center", fontsize=13, color=COLORS["note"],
                fontweight="bold")
        ax.text(o / 2, -0.42, "OAS", ha="center", va="top", fontsize=10.5, color=COLORS["model"])
        ax.text(o + c / 2, -0.42, "Option cost\n(issuer's call)", ha="center", va="top", fontsize=10.5,
                color=COLORS["muted"])
        # bracket over the whole bar: Z-spread
        yb = 0.42
        ax.plot([0, 0, z, z], [yb - 0.06, yb, yb, yb - 0.06], color=COLORS["note"], lw=1.0)
        ax.text(z / 2, yb + 0.05, f"Z-spread {z:.1f} bp", ha="center", va="bottom", fontsize=10.5,
                color=COLORS["note"])
        ax.set(xlim=(0, 75), ylim=(-0.85, 0.75), xlabel="Spread over the SOFR zero curve, mid price (bp)")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        save(fig, FIG / "takeaway_spread.png")


def fig_spread_decomposition():
    """Z-spread = OAS + option cost at the bid, mid and ask prices, from results/oas_deep_dive.csv."""
    d = pd.read_csv(RES / "oas_deep_dive.csv").set_index("price_source")
    rows = [("BVAL bid", "Bid 99.273"), ("BVAL mid (HP)", "Mid 99.3805"), ("BVAL ask", "Ask 99.488")]
    with figure(figsize=(6.6, 3.4)) as fig:
        ax = fig.add_subplot(111)
        y = np.arange(len(rows))[::-1]
        for yi, (key, label) in zip(y, rows):
            o, c, z = d.loc[key, ["oas_bp", "option_cost_bp", "z_spread_bp"]]
            ax.barh(yi, o, height=0.55, color=COLORS["model"], label="OAS" if yi == y[0] else None)
            ax.barh(yi, c, left=o, height=0.55, color=COLORS["benchmark"],
                    label="Option cost" if yi == y[0] else None)
            ax.text(o / 2, yi, f"{o:.1f}", ha="center", va="center", fontsize=9.5, color="white")
            ax.text(o + c / 2, yi, f"{c:.1f}", ha="center", va="center", fontsize=9.5, color=COLORS["note"])
            ax.text(z + 1.2, yi, f"{z:.1f}", ha="left", va="center", fontsize=9.5, color=COLORS["note"])
        ax.set_yticks(y, [r[1] for r in rows])
        ax.set_xlim(0, 85)
        ax.set(xlabel="Spread over the SOFR zero curve (bp)")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False)
        save(fig, FIG / "spread_decomposition.png")


def fig_convergence_order():
    """Observed order p = log2(ratio of successive errors) per grid halving, from
    results/pde_convergence_ablation.csv. Cell colour = |p - 2| (white = second order)."""
    import matplotlib.colors as mcolors
    d = pd.read_csv(RES / "pde_convergence_ablation.csv")
    rows = ["CN, no fixes", "CN + smoothing", "CN + exact f", "CN + both (final)", "Implicit Euler + both"]
    ms = sorted(d["m"].unique())
    cols = [str(m) for m in ms[1:]]
    cmap = mcolors.LinearSegmentedColormap.from_list("dev", ["#ffffff", "#f4c7c1", COLORS["red"]])
    with figure(figsize=(7.6, 3.4)) as fig:
        axes = fig.subplots(1, 2, sharey=True)
        for ax, col, label in zip(axes, ["euro_ratio", "callable_ratio"],
                                  ["European option (error vs closed form)", "Callable bond (change between grids)"]):
            r = d.pivot(index="variant", columns="m", values=col).loc[rows, ms[1:]]
            p = np.log2(r.abs().to_numpy(dtype=float))
            ax.imshow(np.clip(np.abs(p - 2), 0, 3), cmap=cmap, vmin=0, vmax=3, aspect="auto")
            for i in range(len(rows)):
                for j in range(len(cols)):
                    v = p[i, j]
                    txt = "–" if np.isnan(v) else f"{v:.2f}"
                    dark = not np.isnan(v) and abs(v - 2) > 2.0
                    ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                            color="white" if dark else COLORS["note"],
                            fontweight="bold" if rows[i] == "CN + both (final)" else "normal")
            ax.set_xticks(range(len(cols)), cols)
            ax.set_xlabel(f"Finer grid m in each halving\n{label}", fontsize=9)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.add_patch(__import__("matplotlib").patches.Rectangle((-0.5, 2.5), len(cols), 1, fill=False,
                                                                     ec=COLORS["model"], lw=1.6))
        axes[0].set_yticks(range(len(rows)), rows)
        axes[0].get_yticklabels()[rows.index("CN + both (final)")].set_fontweight("bold")
        fig.subplots_adjust(wspace=0.08)
        save(fig, FIG / "pde_convergence_order.png")


def main():
    RES.mkdir(exist_ok=True)
    ci = formal_inputs()
    curve = bootstrap(ci.instruments, ci.knots, ci.constraints, cutoff=ci.cutoff)
    bond, px = load_deep_dive()
    sws = coterminal_swaptions(bond.call_dates, END)
    cal = calibrate_sigma(curve, A, sws)
    hw = HullWhite(curve, A, cal.sigma)
    s = solve_oas(hw, bond, px["hp_mid"]).oas_bp / 1e4
    print(f"sigma {1e4 * cal.sigma:.2f} bp, OAS {1e4 * s:.2f} bp")
    which = set(sys.argv[1:]) or {"vcub", "surface", "ablation", "oas", "takeaways", "spread", "order"}
    if which <= {"takeaways", "spread", "order"}:
        if "order" in which:
            fig_convergence_order()
        if "takeaways" in which:
            fig_takeaways()
            fig_takeaway_spread()
        if "spread" in which:
            fig_spread_decomposition()
        return
    if "vcub" in which:
        fig_vcub(sws)
    if "surface" in which:
        print(fig_value_surface(hw, bond, s).to_string(index=False), flush=True)
    if "ablation" in which:
        print(fig_ablation(hw, bond, s).to_string(index=False), flush=True)
    if "takeaways" in which:
        fig_takeaways()
        fig_takeaway_spread()
    if "spread" in which:
        fig_spread_decomposition()
    if "order" in which:
        fig_convergence_order()
    if "oas" in which:
        print(fig_oas_sigma(curve, bond, px, cal.sigma).pivot(index="sigma_bp", columns="price", values="oas_bp").round(2))


if __name__ == "__main__":
    main()
