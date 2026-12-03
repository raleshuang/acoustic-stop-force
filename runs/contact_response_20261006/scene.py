"""Coupled 1-D axial contact and modal-acoustic fixture simulator."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'FROZEN.json').read_text(encoding='utf-8'))
DATA = ROOT.parent.parent / 'data' / 'contact_response_20261006'
M = CFG['mass_kg']
X0 = CFG['initial_position_m']
F0 = CFG['hand_preload_N']
TP = np.arange(51) / 100
TF = np.arange(1001) / 2000
TA = np.arange(8000) / 16000


def pulse(time, onset, width):
    phase = (time - onset) / width
    return np.where((phase >= 0) & (phase <= 1), .5 * (1 - np.cos(2 * np.pi * phase)), 0.)


def hand(time, pars, branch=0, epsilon=None):
    time = np.asarray(time)[..., None]
    onset, width = pars['onset'], pars['width']
    value = F0 + pars['amplitude'] * pulse(time, onset, width)
    value += .8 * pars['amplitude'] * pulse(time, onset + pars['gap'], 1.15 * width)
    if np.any(np.asarray(branch) != 0):
        value += np.asarray(branch) * (CFG['epsilon_N'] if epsilon is None else epsilon) * (
            (time >= pars['t0']) & (time < pars['t0'] + CFG['perturbation_duration_s']))
    return value


def wall(x, v, k, c):
    return np.where(x > 0., np.maximum(k * x + c * v, 0.), 0.)


def simulate(pars, branch=0, rate=32000, epsilon=None):
    """RK4; discontinuity boundaries belong to the next interval.

    Midpoint control is exact for rectangular offsets, avoiding a spurious
    endpoint impulse at t0. Smooth pulse control is evaluated at all RK stages.
    """
    count = int(.5 * rate)
    dt = 1 / rate
    times = np.arange(count + 1) / rate
    controls = hand(np.arange(2 * count + 1) / (2 * rate), pars, 0)
    biases = hand((times[:-1] + times[1:]) / 2, pars, branch, epsilon) - hand(
        (times[:-1] + times[1:]) / 2, pars, 0)
    x = np.full((count + 1, len(pars['k'])), X0)
    v = np.zeros_like(x)
    k, c = pars['k'], pars['c']
    for i in range(count):
        f1, f2, f3 = (controls[2*i] + biases[i], controls[2*i+1] + biases[i],
                      controls[2*i+2] + biases[i])
        p, u = x[i], v[i]
        a1 = (f1 - wall(p, u, k, c)) / M
        p2, u2 = p + dt*u/2, u + dt*a1/2
        a2 = (f2 - wall(p2, u2, k, c)) / M
        p3, u3 = p + dt*u2/2, u + dt*a2/2
        a3 = (f2 - wall(p3, u3, k, c)) / M
        p4, u4 = p + dt*u3, u + dt*a3
        a4 = (f3 - wall(p4, u4, k, c)) / M
        x[i+1] = p + dt*(u + 2*u2 + 2*u3 + u4)/6
        v[i+1] = u + dt*(a1 + 2*a2 + 2*a3 + a4)/6
    fh = hand(times, pars, branch, epsilon)
    fw = wall(x, v, k, c)
    return times, x, v, fh, fw


def acoustic_basis():
    t = np.arange(3200) / 16000
    result = []
    for decays in (CFG['acoustic_hand_decay_prior_s'], CFG['acoustic_wall_decay_prior_s']):
        modes = []
        for frequency, decay in zip(CFG['acoustic_frequency_prior_Hz'], decays):
            omega, lam = 2*np.pi*frequency, 1/decay
            h = np.exp(-lam*t) * (np.cos(omega*t) - lam/omega*np.sin(omega*t))
            # Finite FIR convention with exactly zero DC response.
            h -= h.sum() * np.exp(-lam*t) / np.exp(-lam*t).sum()
            modes.append(h)
        result.append(np.stack(modes))
    return np.stack(result)


def source_audio(source, kernel):
    return fftconvolve(source - source[0], kernel, axes=0)[:len(source)] / 16000


def integrate_force(force, t=TF):
    impulse = cumulative_trapezoid(force, t, axis=0, initial=0)
    return cumulative_trapezoid(impulse, t, axis=0, initial=0)


def sampled_wall_fit(position, force):
    """Train-only system ID from observed P/F, with integral dynamics.

    Uses neither hidden wall labels nor generator parameter values. Contact law
    and fixed mass are the shared engineering prior. Interpolation error remains.
    """
    spline = CubicSpline(TP, position, bc_type=((1, 0.), (2, 0.)))
    p, v = spline(TF), spline(TF, 1)
    observed_integral = np.interp(TP, TF, integrate_force(force)) - M*(position-X0)
    def residual(q):
        fw = wall(p, v, *q)
        return np.interp(TP, TF, integrate_force(fw)) - observed_integral
    fitted = least_squares(residual, [350., 3.], bounds=([20., 0.], [1500., 30.]),
                           x_scale=[350., 3.], ftol=1e-10, xtol=1e-10, gtol=1e-12)
    return fitted.x, wall(p, v, *fitted.x), float(np.sqrt(np.mean(fitted.fun**2)))


def response_intercept(values, t0, epsilon, rate=2000):
    # Branch order is original, plus, minus. A quadratic resolves the first
    # damping term and the elastic second-order term without forcing either off.
    t = np.arange(values.shape[-1]) / rate
    ids = np.flatnonzero((t >= t0-1e-10) & (t <= t0+CFG['response_window_s']+1e-10))
    tau = t[ids] - t0
    response = (values[1, ids] - values[2, ids]) / (2*epsilon)
    coefficients = np.polynomial.polynomial.polyfit(tau, response, 2)
    return float(coefficients[0]), float(response[0])


def create():
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(CFG['data_seed'])
    indices = np.array(list(itertools.product(range(4), repeat=4)))
    holdout = np.array([tuple(q[2:]) in [tuple(p) for p in CFG['held_out_amplitude_width_pairs']]
                       for q in indices])
    regular = rng.permutation(np.flatnonzero(~holdout))
    combo = rng.permutation(np.flatnonzero(holdout))
    split = np.empty(256, dtype=object)
    split[regular[:160]] = 'train'
    split[regular[160:176]] = 'val_id'
    split[regular[176:]] = 'test_id'
    split[combo[:16]] = 'val_combo'
    split[combo[16:]] = 'test_combo'
    pars = {'k': np.array(CFG['stiffness_levels_N_m'])[indices[:, 0]],
            'c': np.array(CFG['damping_levels_N_s_m'])[indices[:, 1]],
            'amplitude': np.array(CFG['amplitude_levels_N'])[indices[:, 2]],
            'width': np.array(CFG['width_levels_s'])[indices[:, 3]],
            'gap': np.array(CFG['gap_levels_s'])[(indices[:, 1]+indices[:, 2]) % 4],
            'onset': rng.uniform(.045, .065, 256), 't0': np.full(256, .3)}
    tb, xb, vb, hb, wb = simulate(pars)
    # Choose a safe interval by simulation physics alone, before any model runs.
    candidates = np.array(CFG['t0_candidates_s'])
    margin = np.stack([wb[int(t*32000):int((t+.012)*32000)+1].min(0) for t in candidates])
    pars['t0'] = candidates[margin.argmax(0)]
    expanded = {key: np.repeat(value, 3) for key, value in pars.items()}
    branches = np.tile(CFG['branches'], 256)
    times, x, v, fh, fw = simulate(expanded, branches)
    basis = acoustic_basis()
    # True amplitudes are simulator-only; the fitted dictionary never reads them.
    amplitudes = np.array([[1., .65, .3], [.72, .88, .38]])
    kernels = np.einsum('sm,smt->st', amplitudes, basis)
    audio_hand = source_audio(fh[::2][:-1], kernels[0][:, None])
    audio_wall = source_audio(fw[::2][:-1], kernels[1][:, None])
    observations = {'trajectory': x[::320].T.astype('float32'),
                    'force': fh[::16].T.astype('float32'),
                    'audio': (audio_hand+audio_wall).T.astype('float32'),
                    'group': np.repeat(np.arange(256), 3), 'branch': branches,
                    't0': np.repeat(pars['t0'], 3),
                    'epsilon': np.full(768, CFG['epsilon_N'])}
    hidden = {'wall_force': fw[::16].T.astype('float32'),
              'audio_hand': audio_hand.T.astype('float32'),
              'audio_wall': audio_wall.T.astype('float32'),
              'velocity': v[::16].T.astype('float32')}
    manifest = []
    for g, row in enumerate(indices):
        manifest.append({'group': g, 'split': str(split[g]), 'factor_indices': row.tolist(),
                         **{key: float(value[g]) for key, value in pars.items()}})
    for name in CFG['splits']:
        selected = np.repeat(split == name, 3)
        np.savez_compressed(DATA / f'{name}.npz', **{k: value[selected] for k, value in observations.items()})
        np.savez_compressed(DATA / f'{name}_diagnostic.npz', **{k: value[selected] for k, value in hidden.items()})
    (DATA / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (DATA / 'config.json').write_text(json.dumps(CFG, indent=2), encoding='utf-8')
    # Data validity checks cover physics, not predictive test performance.
    initial_audio = float(np.abs(audio_hand[0]+audio_wall[0]).max())
    history_error, source_intercepts, hand_intercepts = 0., [], []
    direct_wall_response, minimum_margin = [], []
    for g in range(256):
        start, stop = int(pars['t0'][g]*32000), int((pars['t0'][g]+.008)*32000)
        cols = slice(3*g, 3*g+3)
        for values in (x, v, fh, fw, audio_hand, audio_wall):
            boundary = start if len(values) == len(x) else start//2
            history_error = max(history_error, float(np.abs(values[:boundary, cols]-values[:boundary, 3*g:3*g+1]).max()))
        minimum_margin.append(float(fw[start:stop+1, cols].min()))
        hand_intercepts.append(response_intercept(observations['force'][cols], pars['t0'][g], CFG['epsilon_N'])[0])
        intercept, direct = response_intercept(hidden['wall_force'][cols], pars['t0'][g], CFG['epsilon_N'])
        source_intercepts.append(intercept)
        direct_wall_response.append(direct)
    sample_ids = np.array([0, 53, 127, 255])
    small = {key: value[sample_ids] for key, value in pars.items()}
    q = {key: np.repeat(value, 3) for key, value in small.items()}
    _, xs, _, hs, ws = simulate(q, np.tile(CFG['branches'], 4), rate=64000)
    _, xe, _, he, we = simulate(q, np.tile(CFG['branches'], 4), epsilon=CFG['epsilon_N']/2)
    selected = np.concatenate([np.arange(3*g, 3*g+3) for g in sample_ids])
    convergence = float(np.abs(xs[::2] - x[:, selected]).max())
    half_epsilon_response = [], []
    for i, g in enumerate(sample_ids):
        cols = slice(3*i, 3*i+3)
        half_epsilon_response[0].append(response_intercept(ws[::32].T[cols], pars['t0'][g], CFG['epsilon_N'])[0])
        half_epsilon_response[1].append(response_intercept(we[::16].T[cols], pars['t0'][g], CFG['epsilon_N']/2)[0])
    net = fh-fw
    momentum_error = float(np.abs(cumulative_trapezoid(net, times, axis=0, initial=0)-M*v).max())
    report = {'records': 768, 'groups': 256, 'split_groups': CFG['splits'],
              'initial_state_max_error': float(np.abs(x[0]-X0).max()),
              'branch_history_max_error': history_error, 'initial_audio_max_abs': initial_audio,
              'minimum_response_window_wall_force_N': min(minimum_margin),
              'hand_response_intercept_max_error': float(np.max(np.abs(np.array(hand_intercepts)-1))),
              'wall_response_at_tau_zero_max_abs': float(np.max(np.abs(direct_wall_response))),
              'quadratic_wall_intercept_max_abs': float(np.max(np.abs(source_intercepts))),
              'half_dt_position_max_difference_m': convergence,
              'half_dt_wall_intercepts': half_epsilon_response[0],
              'half_epsilon_wall_intercepts': half_epsilon_response[1],
              'representative_groups': sample_ids.tolist(),
              'trapezoid_momentum_residual_max_Ns': momentum_error,
              'wall_unilateral_clipping_fraction': float(np.mean(fw <= 0)),
              'source_sum_error': float(np.abs(observations['audio'].T-(audio_hand+audio_wall)).max()),
              'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    report['passed'] = bool(history_error < 1e-12 and min(minimum_margin) > 0 and convergence < 1e-7
                            and report['wall_response_at_tau_zero_max_abs'] < 1e-6
                            and report['hand_response_intercept_max_error'] < 1e-5)
    (ROOT / 'data_checks.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)
    if not report['passed']:
        raise RuntimeError('Physics/data gate did not pass; do not train.')


if __name__ == '__main__':
    create()
