"""Ordinary baselines and train-only calibration; no response loss."""
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
import torch
from torch import nn
from torch.nn import functional as F

from scene import (ROOT, DATA, CFG, M, X0, F0, TP, TF, TA, acoustic_basis,
                   source_audio, sampled_wall_fit, wall, integrate_force)

MODALITIES = ('trajectory', 'audio', 'force')
SIZES = {'trajectory': 51, 'audio': 8000, 'force': 1001}
EVENT = (TF >= .04) & (TF <= .40)


def load(name, diagnostic=False):
    # Deliberately allow only the development partitions in this script.
    if name not in ('train', 'val_id', 'val_combo'):
        raise ValueError('Formal test partitions are sealed during development.')
    suffix = '_diagnostic' if diagnostic else ''
    with np.load(DATA / (name + suffix + '.npz')) as file:
        return {key: file[key] for key in file.files}


def motion_matrix():
    # Same piecewise-linear 2 kHz force integration used by every readout.
    table = integrate_force(np.eye(1001), TF)
    return table[::20]


def calibration():
    observed = load('train')
    basis = acoustic_basis()
    gram, rhs, parameters, residuals = np.zeros((6, 6)), np.zeros(6), [], []
    for i, (p, fh, audio) in enumerate(zip(observed['trajectory'], observed['force'], observed['audio'])):
        q, fw, residual = sampled_wall_fit(p.astype(float), fh.astype(float))
        ha = np.interp(TA, TF, fh)
        wa = np.interp(TA, TF, fw)
        design = np.stack([source_audio(source, kernel) for source, modes in
                           ((ha, basis[0]), (wa, basis[1])) for kernel in modes], 1)
        gram += design.T @ design
        rhs += design.T @ audio
        parameters.append(q)
        residuals.append(residual)
        if i % 80 == 0:
            print(f'calibration {i}/{len(observed["force"])}', flush=True)
    weights = np.linalg.solve(gram, rhs).reshape(2, 3)
    kernels = np.einsum('sm,smt->st', weights, basis)
    force_scale = float(np.sqrt(np.mean((observed['force'][:, EVENT]-F0)**2)))
    position_scale = float(np.sqrt(np.mean((observed['trajectory']-X0)**2)))
    audio_scale = float(np.sqrt(np.mean(observed['audio']**2)))
    stats = {'trajectory': {'mean': X0, 'std': position_scale},
             'force': {'mean': F0, 'std': force_scale},
             'audio': {'mean': 0., 'std': audio_scale}}
    np.savez_compressed(ROOT / 'calibration.npz', kernels=kernels, weights=weights,
                        fitted_contact_parameters=parameters, motion_matrix=motion_matrix())
    (ROOT / 'calibration.json').write_text(json.dumps({
        'source': 'train observed trajectory, hand force, mixed audio ONLY',
        'hidden_sources_used': False, 'true_acoustic_amplitudes_used': False,
        'method': 'per-record integral-dynamics contact system ID, then shared six-coefficient acoustic least squares',
        'estimated_acoustic_amplitudes': weights.tolist(),
        'contact_integral_residual_mean_N_s2': float(np.mean(residuals)),
        'stats': stats, 'motion_readout': 'piecewise-linear 2 kHz net force, twice integrated, sampled at 100 Hz',
        'acoustic_readout': 'linear 2 kHz source interpolation to 16 kHz, fixed train-fitted FIR; constant prehistory'}
        , indent=2), encoding='utf-8')
    print(json.dumps(stats), flush=True)


class OrdinaryModel(nn.Module):
    def __init__(self, structured=False, width=128):
        super().__init__()
        self.structured = structured
        stats = json.loads((ROOT / 'calibration.json').read_text(encoding='utf-8'))['stats']
        self.encoders = nn.ModuleDict({m: nn.Sequential(nn.Linear(SIZES[m], width), nn.GELU())
                                       for m in MODALITIES})
        self.fusion = nn.Sequential(nn.Linear(3*width+3, width), nn.GELU(),
                                    nn.Linear(width, width), nn.GELU())
        if structured:
            # Hand and net force are just coordinates for the two sources:
            # wall = hand - net. They are anchored by distinct physical readouts.
            self.sources = nn.Linear(width, 2002)
            nn.init.zeros_(self.sources.weight)
            nn.init.zeros_(self.sources.bias)
        else:
            self.outputs = nn.ModuleDict({m: nn.Linear(width, SIZES[m]) for m in MODALITIES})
        for m in MODALITIES:
            self.register_buffer(m+'_mean', torch.tensor(stats[m]['mean']))
            self.register_buffer(m+'_std', torch.tensor(stats[m]['std']))
        with np.load(ROOT / 'calibration.npz') as file:
            self.register_buffer('motion', torch.tensor(file['motion_matrix'], dtype=torch.float32))
            self.register_buffer('kernels', torch.tensor(file['kernels'], dtype=torch.float32))
        self.register_buffer('kernel_fft', torch.fft.rfft(self.kernels, n=16384))

    def raw(self, value, m):
        return value*getattr(self, m+'_std')+getattr(self, m+'_mean')

    def normalized(self, value, m):
        return (value-getattr(self, m+'_mean'))/getattr(self, m+'_std')

    def latent(self, observations, missing):
        reference = next(value for m, value in observations.items() if m != missing)
        pieces, masks = [], []
        for m in MODALITIES:
            present = m != missing
            pieces.append(self.encoders[m](observations[m]) if present else
                          reference.new_zeros(len(reference), CFG['width']))
            masks.append(reference.new_full((len(reference), 1), float(present)))
        return self.fusion(torch.cat(pieces+masks, 1))

    def sources_from_latent(self, latent):
        hand_delta, net = self.sources(latent).chunk(2, -1)
        fh = F0 + hand_delta*self.force_std
        net = net*self.force_std
        return torch.stack((fh, fh-net), 1)

    def decode_sources(self, sources, target):
        if target == 'force':
            value = sources[:, 0]
        elif target == 'trajectory':
            value = X0 + (sources[:, 0]-sources[:, 1]) @ self.motion.T / M
        else:
            waveform = F.interpolate(sources, size=8001, mode='linear', align_corners=True)[..., :-1]
            waveform = waveform-waveform[..., :1]
            spectrum = torch.fft.rfft(waveform, n=16384)*self.kernel_fft[None]
            value = torch.fft.irfft(spectrum, n=16384)[..., :8000].sum(1)/16000
        return self.normalized(value, target)

    def forward(self, observations, missing):
        latent = self.latent(observations, missing)
        if self.structured:
            sources = self.sources_from_latent(latent)
            return self.decode_sources(sources, missing), sources
        return self.outputs[missing](latent), None


def acoustic_matrix(kernel):
    """Linear FIR readout for 2 kHz source samples, including endpoint history."""
    impulse = np.zeros(8000)
    impulse[:8] = np.arange(8)/8
    impulse[8:17] = 1-np.arange(9)/8
    response = fftconvolve(impulse, kernel)[:8000]/16000
    offsets = np.arange(8000)[:, None]-8*np.arange(1001)[None, :]+8
    matrix = response[np.clip(offsets, 0, 7999)]
    matrix[(offsets < 0) | (offsets >= 8000)] = 0.
    initial = np.maximum(1-np.arange(8000)/8, 0.)-1
    matrix[:, 0] = source_audio(initial, kernel)  # source_audio subtracts initial[0]=0
    return matrix


class PhysicsInversion:
    """P/A -> hand force. Eliminates hand samples by ridge least squares.

    Contact k,c are inferred per record from its P/A, not provided as metadata.
    A fixed weak first-difference prior stabilizes the sampled inverse. No hidden
    sources, target force, branch identity, t0 or epsilon enter predict().
    """
    def __init__(self):
        info = json.loads((ROOT / 'calibration.json').read_text(encoding='utf-8'))
        self.stats = info['stats']
        with np.load(ROOT / 'calibration.npz') as file:
            self.motion = file['motion_matrix']
            self.kernels = file['kernels']
        self.audio = acoustic_matrix(self.kernels[0])[:, 1:]
        self.position = self.motion[:, 1:]/M
        self.design = np.concatenate((self.audio/self.stats['audio']['std'],
                                      self.position/self.stats['trajectory']['std']), 0)
        # Row-count balancing matches the neural per-modality mean objectives.
        self.design[:8000] /= np.sqrt(8000)
        self.design[8000:] /= np.sqrt(51)
        regularizer = np.eye(1000)-np.eye(1000, k=-1)
        self.penalty = 1e-5/self.stats['force']['std']**2
        gram = self.design.T@self.design+self.penalty*(regularizer.T@regularizer)
        self.factor = cho_factor(gram)
        self.regularizer = regularizer

    def predict(self, position, audio):
        from scipy.interpolate import CubicSpline
        spline = CubicSpline(TP, position, bc_type=((1, 0.), (2, 0.)))
        p, v = spline(TF), spline(TF, 1)
        def solve(q, return_values=False):
            fw = wall(p, v, *q)
            wall_sound = source_audio(np.interp(TA, TF, fw), self.kernels[1])
            desired_position = position-X0-self.motion@(np.full(1001, F0)-fw)/M
            y = np.concatenate(((audio-wall_sound)/(self.stats['audio']['std']*np.sqrt(8000)),
                                desired_position/(self.stats['trajectory']['std']*np.sqrt(51))))
            delta = cho_solve(self.factor, self.design.T@y)
            if return_values:
                return np.r_[F0, F0+delta], fw
            return np.r_[self.design@delta-y, np.sqrt(self.penalty)*(self.regularizer@delta)]
        fitted = least_squares(solve, [350., 3.], bounds=([20., 0.], [1500., 30.]),
                               x_scale=[350., 3.], max_nfev=35, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        fh, fw = solve(fitted.x, True)
        return fh, fw, fitted.x, fitted.nfev


if __name__ == '__main__':
    calibration()
