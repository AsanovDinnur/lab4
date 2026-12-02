"""Runs every experiment of the lab, saves figures to figs/ and numbers to results.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rssi_swarm as L

os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
R = {}

# ---------- Task 1 ----------
data = np.loadtxt("calibration_data.csv", delimiter=",", skiprows=1)
d, r = data[:, 0], data[:, 1]
n_hat, p0_hat, s_hat = L.fit_path_loss(d, r)
R["t1"] = dict(n=n_hat, p0=p0_hat, sigma=s_hat, m=len(d))
order = np.argsort(d)
near, far = order[:50], order[-50:]
R["t1_near"] = dict(zip(["n", "p0", "sigma"], L.fit_path_loss(d[near], r[near])))
R["t1_far"] = dict(zip(["n", "p0", "sigma"], L.fit_path_loss(d[far], r[far])))
R["t1_near"]["range"] = [d[near].min(), d[near].max()]
R["t1_far"]["range"] = [d[far].min(), d[far].max()]

x = 10 * np.log10(d / L.D0)
xs = np.linspace(0, x.max() * 1.02, 100)
fit = p0_hat - n_hat * xs
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.fill_between(xs, fit - s_hat, fit + s_hat, color="tab:orange", alpha=0.25, label=rf"$\pm\sigma_{{est}}$ = ±{s_hat:.2f} dB")
ax.scatter(x, r, s=10, color="tab:blue", alpha=0.7, label="measurements (n=200)")
ax.plot(xs, fit, color="tab:orange", lw=2, label=f"fit: RSSI = {p0_hat:.2f} − {n_hat:.2f}·x")
ax.set_xlabel("x = 10·log10(d / 1 m)  [dB]"); ax.set_ylabel("RSSI [dBm]")
ax.set_title("Task 1: path-loss calibration"); ax.legend(fontsize=8)
sec = ax.secondary_xaxis("top", functions=(lambda v: 10 ** (v / 10), lambda v: 10 * np.log10(np.maximum(v, 1e-9))))
sec.set_xticks([1, 2, 5, 10, 20, 50]); sec.set_xlabel("distance d [m]")
fig.tight_layout(); fig.savefig("figs/t1_fit.png"); plt.close(fig)

# ---------- Task 2 ----------
R["t2_check"] = L.localisation_error(0, 2.7)
R["t2_table"] = {f"{s}_{na}": L.localisation_error(s, na) for s in (0, 3, 6, 9) for na in (2.0, 2.7, 3.5)}
# what the wrong-n estimate actually looks like (noise-free)
dd = np.linalg.norm(L.ANCHORS - L.SRC, axis=1)
r0 = L.rssi(dd, sigma=0)
R["t2_wrong_n_points"] = {str(na): L.locate(r0, na).tolist() for na in (2.0, 2.7, 3.5)}
R["t2_wrong_n_dist"] = {str(na): L.rssi_to_distance(r0, na).tolist() for na in (2.0, 2.7, 3.5)}
R["true_dist"] = dd.tolist()
Ks = [1, 4, 16, 64]
R["t2_K"] = {s: [L.localisation_error(s, 2.7, K=K) for K in Ks] for s in (3, 6)}
R["t2_slope"] = {s: np.polyfit(np.log10(Ks), np.log10([v[0] for v in R["t2_K"][s]]), 1)[0] for s in (3, 6)}
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for s, c in ((3, "tab:blue"), (6, "tab:red")):
    m = [v[0] for v in R["t2_K"][s]]
    ax.loglog(Ks, m, "o-", color=c, label=f"σ = {s} dB (slope {R['t2_slope'][s]:.2f})")
    ax.loglog(Ks, m[0] / np.sqrt(Ks), "--", color=c, alpha=0.5)
ax.plot([], [], "k--", alpha=0.5, label="ideal 1/√K (slope −0.5)")
ax.set_xlabel("K = readings averaged per anchor"); ax.set_ylabel("mean localisation error [m]")
ax.set_xticks(Ks); ax.set_xticklabels(Ks); ax.set_title("Task 2: error vs averaging (n = 2.7, 300 trials)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("figs/t2_K.png"); plt.close(fig)

# ---------- Task 3 ----------
def run_swarm_tracked(N, R_, steps=150, step_len=2.0, offs=1.0, sigma=6.0, seed=0, momentum=0.7):
    """Same algorithm and RNG order as L.run_swarm, but also returns the trajectory."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, L.FIELD, (N, 2)); dirs = np.zeros((N, 2))
    ex, ey = np.array([offs, 0.0]), np.array([0.0, offs])
    hist = [pos.copy()]
    for t in range(steps):
        g = np.zeros((N, 2))
        for i in range(N):
            meas = lambda p: L.rssi(np.linalg.norm(p - L.SRC), sigma=sigma, rng=rng)
            g[i, 0] = meas(pos[i] + ex) - meas(pos[i] - ex)
            g[i, 1] = meas(pos[i] + ey) - meas(pos[i] - ey)
        if R_ > 0:
            g = np.array([g[np.linalg.norm(pos - pos[i], axis=1) <= R_].mean(axis=0) for i in range(N)])
        unit = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        dirs = momentum * dirs + (1 - momentum) * unit
        dn = np.linalg.norm(dirs, axis=1, keepdims=True)
        pos = np.clip(pos + step_len * dirs / np.maximum(dn, 1e-9), 0, L.FIELD)
        hist.append(pos.copy())
    return np.array(hist)  # (steps+1, N, 2)

assert np.allclose(np.linalg.norm(run_swarm_tracked(10, 15)[-1] - L.SRC, axis=1), L.run_swarm(10, 15))
# sharing check: R = 0 equals no sharing (sharing branch is skipped); compare against hand-written no-share loop
R["t3_R0_equals_noshare"] = bool(np.allclose(L.run_swarm(5, 0), np.linalg.norm(run_swarm_tracked(5, 0)[-1] - L.SRC, axis=1)))

# single agent paths: show seed 0 plus a few others
fig, ax = plt.subplots(figsize=(4.6, 4.4))
single = {}
for s, c in zip([0, 2, 6, 16], ["tab:blue", "tab:purple", "tab:green", "tab:brown"]):
    h = run_swarm_tracked(1, 0, seed=s)[:, 0]
    single[s] = float(np.linalg.norm(h[-1] - L.SRC))
    ax.plot(h[:, 0], h[:, 1], "-", color=c, lw=0.9, label=f"seed {s}: ends {single[s]:.1f} m away")
    ax.plot(*h[0], "o", color=c, ms=5); ax.plot(*h[-1], "s", color=c, ms=5)
ax.plot(*L.SRC, "r*", ms=16, label="source (70, 60)")
ax.add_patch(plt.Circle(L.SRC, 8, fill=False, ls="--", color="r", alpha=0.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")
ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_title("Task 3: single agent (N=1, σ=6 dB)\n○ start, □ end, dashed = 8 m")
ax.legend(fontsize=6.5, loc="lower left"); fig.tight_layout(); fig.savefig("figs/t3_single_path.png"); plt.close(fig)
R["t3_single_final"] = single

R["t3_table"] = {f"{N}_{Rr}": L.swarm_stats(N, Rr) for N in (1, 5, 10, 20) for Rr in (0, 15, 40)}
best = max(R["t3_table"], key=lambda k: (R["t3_table"][k][0], -R["t3_table"][k][1]))
bN, bR = map(int, best.split("_")); R["t3_best"] = [bN, bR]

def mean_curve(N, R_, seeds=20):
    return np.mean([np.linalg.norm(run_swarm_tracked(N, R_, seed=s) - L.SRC, axis=2).mean(axis=1) for s in range(seeds)], axis=0)
curves = {(1, 0): mean_curve(1, 0), (bN, 0): mean_curve(bN, 0), (bN, bR): mean_curve(bN, bR), (bN, 40): mean_curve(bN, 40)}
fig, ax = plt.subplots(figsize=(6, 3.4))
for (N, Rr), c in curves.items():
    ax.plot(c, label=f"N = {N}, R = {Rr} m  (final {c[-1]:.1f} m)", lw=2 if (N, Rr) == (bN, bR) else 1.2)
ax.axhline(8, color="gray", ls=":", label="8 m success radius")
ax.set_xlabel("iteration"); ax.set_ylabel("mean distance to source [m]")
ax.set_title("Task 3: convergence (σ = 6 dB, mean over agents and 20 seeds)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figs/t3_convergence.png"); plt.close(fig)
R["t3_curves_final"] = {f"{k[0]}_{k[1]}": float(v[-1]) for k, v in curves.items()}

# Q5 evidence: angle between true gradient directions of two agents at distance D apart
def true_dir(p): v = L.SRC - p; return v / np.linalg.norm(v)
rng = np.random.default_rng(7); angs = {}
for D in (15, 40, 60):
    a = []
    while len(a) < 2000:
        p = rng.uniform(0, 100, 2); th = rng.uniform(0, 2 * np.pi); q = p + D * np.array([np.cos(th), np.sin(th)])
        if (0 <= q).all() and (q <= 100).all() and np.linalg.norm(p - L.SRC) > 1 and np.linalg.norm(q - L.SRC) > 1:
            a.append(np.degrees(np.arccos(np.clip(true_dir(p) @ true_dir(q), -1, 1))))
    angs[D] = [float(np.median(a)), float(np.mean(np.array(a) > 90))]
R["t3_angles"] = angs
# example: agent at (40,40) vs one 60 m away at (100,40)
R["t3_angle_example"] = float(np.degrees(np.arccos(true_dir(np.array([40., 40.])) @ true_dir(np.array([100., 40.])))))
# gradient magnitude vs noise: SNR at 10/30/60 m (true front-back difference vs noise std sqrt(2)*6)
R["t3_snr"] = {D: float((10 * 2.7 * (np.log10(D + 1) - np.log10(D - 1))) / (np.sqrt(2) * 6)) for D in (5, 10, 30, 60)}
# R = 100 (whole field) for completeness
R["t3_R100"] = {N: L.swarm_stats(N, 150) for N in (10, 20)}

# ---------- Task 4: option A (noise) ----------
sig = [2, 4, 6, 9, 12]
R["t4"] = {f"{N}_{Rr}": [L.swarm_stats(N, Rr, sigma=s) for s in sig] for N, Rr in ((1, 0), (10, 0), (10, 15))}
fig, axs = plt.subplots(1, 2, figsize=(7, 3))
for key, mk in zip(R["t4"], "os^"):
    N, Rr = key.split("_")
    axs[0].plot(sig, [v[0] for v in R["t4"][key]], mk + "-", label=f"N={N}, R={Rr} m")
    axs[1].plot(sig, [v[1] for v in R["t4"][key]], mk + "-", label=f"N={N}, R={Rr} m")
axs[0].set_ylabel("fraction within 8 m"); axs[1].set_ylabel("median final distance [m]")
for a in axs: a.set_xlabel("shadowing σ [dB]"); a.set_xticks(sig)
axs[0].set_ylim(0, 1); axs[0].legend(fontsize=7)
fig.suptitle("Task 4 (option A): swarm vs noise, 20 seeds per setting, 150 steps", fontsize=9)
fig.tight_layout(); fig.savefig("figs/t4_noise.png"); plt.close(fig)

json.dump(R, open("results.json", "w"), indent=1, default=lambda o: float(o) if np.isscalar(o) else o.tolist())
print(json.dumps(R, indent=1, default=lambda o: float(o) if np.isscalar(o) else o.tolist()))
