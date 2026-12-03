"""Deterministic scenario splits, loading waveforms, acoustic shifts, and noise corruptions."""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
AUDIO = RUNS / "audio_only_from_scratch_20261116"
MECH = RUNS / "contact_mechanics_dual_frequency_4096"
sys.path.insert(0, str(RUNS / "contact_response_20261006"))
import scene

SPLITS = {"train": (2048, 20261116011, 200000), "dev": (256, 20261116012, 300000),
          "test": (4096, 20261116013, 400000)}
WEIGHTS = np.array([[1., .65, .30], [.72, .88, .38]])
BRANCHES = np.array(scene.CFG["branches"])
WINDOW = slice(80, 801)
AWINDOW = slice(640, 6401)


def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        np.savez(f, **arrays)
    os.replace(tmp, path)


def parameters(split, case, limit=None):
    n, seed, offset = SPLITS[split]
    rng = np.random.default_rng(seed)
    cells = np.array(np.unravel_index(rng.integers(0, 256, n), (4,)*4)).T
    keys = ("k", "c", "amplitude", "width")
    levels = ("stiffness_levels_N_m", "damping_levels_N_s_m", "amplitude_levels_N", "width_levels_s")
    p = {}
    for j, (key, field) in enumerate(zip(keys, levels)):
        vals = np.asarray(scene.CFG[field])
        edges = np.r_[vals[0], (vals[:-1]+vals[1:])/2, vals[-1]]
        p[key] = rng.uniform(edges[cells[:, j]], edges[cells[:, j]+1])
    p["gap"] = np.array(scene.CFG["gap_levels_s"])[(cells[:, 1]+cells[:, 2]) % 4]
    p["onset"] = rng.uniform(.045, .065, n)
    p["group"] = offset + np.arange(n)
    if split == "train" and case not in ("shift5", "equilibrium5"):
        # Only the original 160 nominal scenes belong to this training pool.
        rows = json.loads((scene.DATA/"manifest.json").read_text())
        rows = [r for r in rows if r["split"] == "train"][:limit]
        p = {k: np.r_[[r[k] for r in rows], v[:limit]] for k, v in p.items()}
    else:
        p = {k: v[:limit] for k, v in p.items()}
    p["t0"] = np.full(len(p["k"]), .3)
    p["preload"] = np.full(len(p["k"]), scene.F0)
    # One draw per scene, independent of branch, chunking and split subsampling.
    for i, group in enumerate(p["group"]):
        r = np.random.default_rng([18112026, int(group)])
        if case in ("equilibrium", "equilibrium5"):
            p["preload"][i] = r.uniform(.8, 2.)
        elif case == "single":
            p["onset"][i], p["amplitude"][i], p["width"][i] = r.uniform(.08,.18), r.uniform(.4,1.6), r.uniform(.02,.06)
        elif case in ("hold", "ramp"):
            p["onset"][i], p["amplitude"][i] = r.uniform(.06,.10), r.uniform(.4,1.4)
    return p


def load_force(t, p, case):
    t = t[:, None]
    u = t - p["onset"]
    if case == "single":
        shape = scene.pulse(t, p["onset"], p["width"])
    elif case == "hold":
        shape = np.clip(np.minimum(u/.03, (.18-u)/.03), 0., 1.)
    elif case == "ramp":
        release = .5*(1+np.cos(np.pi*np.clip((u-.14)/.02, 0., 1.)))
        shape = np.clip(u/.14, 0., 1.) * release
    else:
        return scene.hand(t[:, 0], p) + (p["preload"] - scene.F0)
    return p["preload"] + p["amplitude"]*shape


def dynamics(p, branches, case):
    if case not in ("equilibrium", "single", "hold", "ramp"):
        _, x, _, h, w = scene.simulate(p, branches)
        return x, h, w
    # Same midpoint treatment of rectangular branches and RK4 as frozen scene.simulate.
    dt = 1/32000
    t = np.arange(16001)/32000
    controls = load_force(np.arange(32001)/64000, p, case)
    def offset(ts):
        elapsed = ts[:, None]
        return (branches * scene.CFG["epsilon_N"] * ((elapsed >= p["t0"]) &
                (elapsed < p["t0"] + scene.CFG["perturbation_duration_s"])))
    bias = offset((t[:-1]+t[1:])/2)
    x = np.empty((len(t), len(p["k"])))
    v = np.zeros_like(x)
    x[0] = p["preload"]/p["k"] if case == "equilibrium" else scene.X0
    def acc(pos, vel, force):
        return (force-scene.wall(pos, vel, p["k"], p["c"]))/scene.M
    for i in range(len(t)-1):
        f1, f2, f3 = controls[2*i:2*i+3]+bias[i]
        pos, vel = x[i], v[i]
        a1 = acc(pos, vel, f1)
        v2 = vel+dt*a1/2
        a2 = acc(pos+dt*vel/2, v2, f2)
        v3 = vel+dt*a2/2
        a3 = acc(pos+dt*v2/2, v3, f2)
        v4 = vel+dt*a3
        a4 = acc(pos+dt*v3, v4, f3)
        x[i+1] = pos+dt*(vel+2*v2+2*v3+v4)/6
        v[i+1] = vel+dt*(a1+2*a2+2*a3+a4)/6
    return x, controls[::2]+offset(t), scene.wall(x, v, p["k"], p["c"])


def kernels(case, group=None):
    factor = {"shift2p5":1.025, "shift5":1.05, "shift10":1.1}.get(case, 1.)
    freq = factor*np.asarray(scene.CFG["acoustic_frequency_prior_Hz"])
    decay = np.array([scene.CFG["acoustic_hand_decay_prior_s"], scene.CFG["acoustic_wall_decay_prior_s"]])
    weights = WEIGHTS
    if case == "jitter":
        r = np.random.default_rng([17112026, int(group)])
        weights = weights*r.uniform(.85, 1.15, (2,3))
        decay *= r.uniform(.85, 1.15, (2,3))
    omega = 2*np.pi*freq[:, None]
    lam = 1/decay[..., None]
    t = np.arange(3200)/16000
    env = np.exp(-lam*t)
    b = env*(np.cos(omega*t)-lam/omega*np.sin(omega*t))
    b -= env*(b.sum(-1)/env.sum(-1))[..., None]
    return np.einsum("sm,smt->st", weights, b)


def mixed(h, w, paths):
    return (scene.source_audio(h[::2][:-1], paths[0][:,None]) +
            scene.source_audio(w[::2][:-1], paths[1][:,None])).T


def recordings(p, case):
    wave = "equilibrium" if case == "equilibrium5" else case
    _, _, base = dynamics(p, 0, wave)
    candidates = np.array(scene.CFG["t0_candidates_s"])
    margin = np.stack([base[int(t*32000):int((t+.012)*32000)+1].min(0) for t in candidates])
    p = dict(p, t0=candidates[margin.argmax(0)])
    ex = {k: np.repeat(v, 3) for k,v in p.items()}
    branch = np.tile(BRANCHES, len(p["k"]))
    x,h,w = dynamics(ex, branch, wave)
    if case == "jitter":
        audio = np.concatenate([mixed(h[:,i:i+3], w[:,i:i+3], kernels(case, ex["group"][i]))
                                for i in range(0, len(branch), 3)])
    else:
        audio = mixed(h, w, kernels("shift5" if case == "equilibrium5" else case))
    return dict(audio=audio.astype("f4"), x=x[::32].T.astype("f4"),
                w=w[::16].T.astype("f4"), group=ex["group"].astype("i8"), branch=branch)


def corrupted(d, case):
    if case in ("masked", "masked5"):
        a = d["audio"].copy()
        a[:, :640] = 0
        return dict(d, audio=a)
    if not case.startswith("snr"):
        return d
    snr = int(case[3:])
    a, x = d["audio"].copy(), d["x"].copy()
    for i, (group, branch) in enumerate(zip(d["group"], d["branch"])):
        r = np.random.default_rng([19112026, int(group), int(branch)+1])
        phase = r.uniform(0, 2*np.pi, 3)
        servo = np.sin(2*np.pi*scene.TA[:, None]*[120,240,360]+phase).sum(1)
        noise = .7*r.standard_normal(8000)+.3*servo
        noise -= noise[AWINDOW].mean()
        gain = np.linalg.norm(a[i,AWINDOW])/np.linalg.norm(noise[AWINDOW])*10**(-snr/20)
        a[i] += noise*gain
        x[i] += r.normal(0, 5e-6, len(x[i]))
    return dict(d, audio=a, x=x)


def batches(root, split, case, limit):
    source = {"masked":"nominal", "masked5":"shift5"}.get(case, case)
    if case.startswith("snr"):
        source = "nominal"
    p = parameters(split, source, limit)
    for start in range(0, len(p["k"]), 32):
        path = root/"data"/split/source/f"{start:05d}.npz"
        if not path.exists():
            rows = {k:v[start:start+32] for k,v in p.items()}
            save(path, **recordings(rows, source))
        with np.load(path) as z:
            yield start, corrupted(dict(z), case)
