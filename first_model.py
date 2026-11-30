import numpy as np
import yaml
import matplotlib.pyplot as plt
from collections import defaultdict, OrderedDict

# ---------- Utilities ----------
def circadian(t, mu0, a1, b1):
    phi = 2*np.pi*(t % 24)/24.0
    return mu0 + a1*np.sin(phi) + b1*np.cos(phi)

def ou_step(x, mu, kappa, sigma, dt, rng):
    # Euler-Maruyama for OU
    dx = -kappa*(x - mu)*dt + sigma*np.sqrt(dt)*rng.normal()
    return max(0.0, x + dx)

def impulse_train(t, doses, width=1e-3):
    s = 0.0
    for d in doses:
        tk, amt = d["time"], d["amount"]
        if tk <= t < tk + width: s += amt/width
    return s

# ---------- PK ----------
def pk_rhs(t, y, ka, ke, V, doses):
    Agut, C = y
    inp = impulse_train(t, doses)
    dAg = -ka*Agut + inp
    dC  =  ka*Agut/V - ke*C
    return dAg, dC

def simulate_pk(t, lig_cfg):
    y = np.array([0.0, 0.0])
    out = np.zeros_like(t)
    for k in range(1, len(t)):
        dt = t[k]-t[k-1]
        dAg, dC = pk_rhs(t[k-1], y, lig_cfg["ka"], lig_cfg["ke"], lig_cfg["V"], lig_cfg.get("doses", []))
        y = y + dt*np.array([dAg, dC])
        out[k] = y[1]
    return out

# ---------- Occupancy ----------
def occupancy(conc_map, Ki_map, n_occ=1.0):
    # conc_map: ligand->conc in nM; Ki_map: ligand->Ki
    terms = {l: (conc_map[l]/Ki_map[l])**n_occ for l in Ki_map.keys()}
    denom = 1.0 + sum(terms.values())
    return {l: terms[l]/denom for l in terms.keys()}, sum(terms.values())/denom

# ---------- Pathway activation (Hill on occupancy) ----------
def hill(theta, E_max, EC50, n):
    thn = theta**n
    return E_max * thn / (EC50**n + thn) if theta>0 else 0.0

def pathway_signal(theta_rt, path_params_for_r):
    # theta_rt: dict (r,t)->theta; path_params_for_r: dict r->{E_max,EC50,n}
    sig = 0.0
    for (r,t), th in theta_rt.items():
        p = path_params_for_r.get(r, None)
        if p is None: continue
        sig += th * hill(th, p["E_max"], p["EC50"], p["n"])
    return sig

# ---------- Low-rank mixer W ≈ U⋅V ----------
def build_W_UV(cfg):
    U = cfg["mixer"]["U"]  # path->vec(K)
    V = cfg["mixer"]["V"]  # "receptor:tissue"->vec(K)
    rank = cfg["mixer"]["rank"]
    # Normalize lightly to keep scales tame
    def vec_norm(x): 
        s = np.linalg.norm(x) + 1e-12
        return (np.array(x)/s).tolist()
    Uv = {p: vec_norm(v) for p, v in U.items()}
    Vv = {k: vec_norm(v) for k, v in V.items()}
    return Uv, Vv, rank

def mix_weight(Uv, Vv, path, r, t):
    key = f"{r}:{t}"
    if path not in Uv or key not in Vv: return 0.0
    return float(np.dot(np.array(Uv[path]), np.array(Vv[key])))

# ---------- Receptor regulation ----------
def receptor_step(Ravail, Rtot, kdes, krec, theta_tot, dt):
    dR = krec*(Rtot - Ravail) - kdes*theta_tot*Ravail
    Rn = Ravail + dt*dR
    return min(max(Rn, 0.0), Rtot)

# ---------- Effect integration ----------
def effect_step(E, inst, Rin, kon, koff, dt):
    dE = kon * Rin * inst - koff * E
    return max(0.0, E + dt*dE)

# ---------- Main simulation ----------
def simulate(config):
    cfg = config
    # time
    t0 = cfg["time"]["t_start_h"]; t1 = cfg["time"]["t_end_h"]; dt = cfg["time"]["dt_h"]
    t = np.arange(t0, t1+dt, dt)

    # PK: ligands -> concentration per time
    conc_tissue = defaultdict(lambda: defaultdict(lambda: np.zeros_like(t)))  # tissue->ligand->curve
    # exogenous ligands same profile across tissues (scaled by distribution if нужно)
    for lig, lig_cfg in cfg["pk"]["ligands"].items():
        C = simulate_pk(t, lig_cfg)
        for tissue in cfg["pk"]["five_ht"]["tissue_scale"].keys(): conc_tissue[tissue][lig] = C.copy()

    # endogenous 5-HT as OU with circadian drift, then tissue scaling
    five_cfg = cfg["pk"]["five_ht"]
    mu0, a1, b1 = five_cfg["circadian"]["mu0"], five_cfg["circadian"]["a1"], five_cfg["circadian"]["b1"]
    kappa, sigma = five_cfg["ou"]["kappa"], five_cfg["ou"]["sigma"]
    rng = np.random.default_rng(42)
    X = np.zeros_like(t)
    X[0] = max(0.0, mu0)  # init
    for k in range(1,len(t)):
        mu = circadian(t[k-1], mu0, a1, b1)
        X[k] = ou_step(X[k-1], mu, kappa, sigma, dt, rng)
    for tissue, scale in five_cfg["tissue_scale"].items(): conc_tissue[tissue]["5HT"] = scale * X

    # Receptors, binding Ki
    Ki = cfg["binding"]["Ki"]
    n_occ_default = cfg["binding"].get("n_occ_default", 1.0)

    # Build per (receptor,tissue) pools and states
    pools = []  # list of (r,t,Rtot,kdes,krec)
    for r, tmap in cfg["receptors"]["pool"].items():
        for tissue, pars in tmap.items(): pools.append((r, tissue, pars["Rtot"], pars["kdes"], pars["krec"]))

    # Paths params per receptor
    paths = list(cfg["paths"].keys())
    path_params = cfg["paths"]   # path -> receptor -> params

    # Mixer
    Uv, Vv, rank = build_W_UV(cfg)

    # State holders
    Ravail = {(r,t): cfg["receptors"]["pool"][r][t]["Rtot"] for (r,t,_,_,_) in pools}
    E = 0.0

    # Traces for plotting
    traces = {
        "E": np.zeros_like(t),
        "Sinst": np.zeros_like(t),
        "Ravail_sum": np.zeros_like(t),
        "theta_tot_sum": np.zeros_like(t),
    }
    # keep some path signals
    for p in paths: traces[f"S_{p}"] = np.zeros_like(t)

    # main loop
    for k in range(len(t)):
        tk = t[k]
        # occupancy per (r,t)
        theta_rt = {}
        theta_tot_rt = {}
        for (r,tissue,_,_,_) in pools:
            conc_map = {}
            if r in Ki:
                for lig in Ki[r].keys():
                    conc_map[lig] = conc_tissue[tissue][lig][k]
                theta_l, theta_tot = occupancy(conc_map, Ki[r], n_occ_default)
                # по рецептору считаем итоговую занятость суммарно (вклад лиганда уже заложен в theta_l)
                # здесь берём долю именно рецептором занятых (theta_tot)
                theta_rt[(r,tissue)] = theta_tot
                theta_tot_rt[(r,tissue)] = theta_tot

        # pathway signals via mixer
        S_path = {p: 0.0 for p in paths}
        for p in paths:
            # локальные вклады (рецептор-специфичные кривые)
            base_sig = pathway_signal(theta_rt, path_params[p])
            # миксер раскладывает чувствительность по (r,t)
            mix_sum = 0.0
            for (r,tissue) in theta_rt.keys():
                mix_sum += mix_weight(Uv, Vv, p, r, tissue)
            S_path[p] = base_sig * max(0.0, mix_sum)  # не допускаем отрицательных весов после низкоранга

        # combine with beta inhibition
        w_paths = cfg["effect"]["w_paths"]
        pos_sum = 0.0
        for p, w in w_paths.items():
            pos_sum += w * S_path.get(p, 0.0)
        alpha_beta = cfg["effect"]["alpha_beta"]
        Sbeta = S_path.get("beta", 0.0)
        Sinst = max(0.0, pos_sum * (1.0 - alpha_beta * Sbeta))

        # receptor availability (sum for Rin)
        Rav_sum = 0.0
        Rtot_sum = 0.0
        for (r,tissue,Rtot,kdes,krec) in pools:
            Ravail[(r,tissue)] = receptor_step(Ravail[(r,tissue)], Rtot, kdes, krec, theta_tot_rt[(r,tissue)], dt if k>0 else 0.0)
            Rav_sum += Ravail[(r,tissue)]
            Rtot_sum += Rtot
        Rin = (Rav_sum/Rtot_sum) if Rtot_sum>0 else 0.0

        # effect
        kon, koff = cfg["effect"]["kon"], cfg["effect"]["koff"]
        E = effect_step(E, Sinst, Rin, kon, koff, dt if k>0 else 0.0)

        # record
        traces["E"][k] = E
        traces["Sinst"][k] = Sinst
        traces["Ravail_sum"][k] = Rav_sum/Rtot_sum if Rtot_sum>0 else 0.0
        traces["theta_tot_sum"][k] = np.mean(list(theta_tot_rt.values())) if theta_tot_rt else 0.0
        for p in paths:
            traces[f"S_{p}"][k] = S_path[p]

    # Risk: probability of exceeding threshold over rolling window (deterministic run → частота превышений)
    thr = cfg["risk"]["effect_threshold"]; win = cfg["risk"]["window_h"]
    win_n = max(1, int(win/dt))
    exceed = np.convolve((traces["E"]>thr).astype(float), np.ones(win_n), mode="same")/win_n

    out = {
        "t": t,
        "conc": conc_tissue,
        "traces": traces,
        "exceed_prob": exceed
    }
    return out

# ---------- Plots ----------
def plot_all(out, cfg):
    t = out["t"]; tr = out["traces"]
    fig, axs = plt.subplots(3, 2, figsize=(13, 10), constrained_layout=True)
    # Concentrations (example for heart/cortex)
    ax = axs[0,0]
    for tissue in ["heart", "cortex"]:
        for lig in ["LSD", "METAB0LITE_1", "5HT"]: 
            ax.plot(t, out["conc"][tissue][lig], label=f"{tissue}:{lig}")
    ax.set_title("Concentrations (nM)")
    ax.legend(ncol=2, fontsize=8)
    ax.set_xlabel("h"); ax.set_ylabel("nM")

    # Occupancy proxy
    axs[0,1].plot(t, tr["theta_tot_sum"], color="tab:green")
    axs[0,1].set_title("Mean receptor occupancy (total)")
    axs[0,1].set_xlabel("h"); axs[0,1].set_ylabel("θ (avg)")

    # Path signals
    ax = axs[1,0]
    for p in cfg["paths"].keys(): ax.plot(t, tr[f"S_{p}"], label=p)
    ax.set_title("Pathway signals")
    ax.legend()
    ax.set_xlabel("h"); ax.set_ylabel("a.u.")

    # Receptor availability
    axs[1,1].plot(t, tr["Ravail_sum"], color="tab:orange")
    axs[1,1].set_title("Receptor availability (pool‑avg)")
    axs[1,1].set_xlabel("h"); axs[1,1].set_ylabel("Ravail/Rtot")

    # Instant drive vs effect
    axs[2,0].plot(t, tr["Sinst"], label="S_inst", alpha=0.8)
    axs[2,0].plot(t, tr["E"], label="E(t)", alpha=0.8)
    thr = cfg["risk"]["effect_threshold"]
    axs[2,0].axhline(thr, color="r", ls="--", lw=1, label="risk threshold")
    axs[2,0].legend()
    axs[2,0].set_title("Instant drive vs integrated effect")
    axs[2,0].set_xlabel("h"); axs[2,0].set_ylabel("a.u.")

    # Risk exceedance (rolling window frequency)
    axs[2,1].plot(t, out["exceed_prob"], color="tab:red")
    axs[2,1].set_title("Exceedance frequency in rolling window")
    axs[2,1].set_xlabel("h"); axs[2,1].set_ylabel("freq")

    plt.show()

# ---------- Sensitivity & model selection placeholders ----------
def quick_sensitivity(cfg, base_out_metric):
    # Пример «что‑если»: варьируем alpha_beta и смотрим на E_max
    vals = np.linspace(0.0, 0.9, 6)
    results = []
    for a in vals:
        cfg2 = yaml.safe_load(yaml.dump(cfg))
        cfg2["effect"]["alpha_beta"] = a
        out = simulate(cfg2)
        E_max = out["traces"]["E"].max()
        results.append((a, E_max))
    return results

def main():
    with open("./configs/first_model_config.yaml", "r", encoding="utf-8") as f: cfg = yaml.safe_load(f)
    out = simulate(cfg)
    plot_all(out, cfg)

    # quick sensitivity example
    sens = quick_sensitivity(cfg, base_out_metric="E_max")
    print("Sensitivity (alpha_beta -> E_max):")
    for a, em in sens: print(f"{a:.2f} -> {em:.3f}")

if __name__ == "__main__": main()
