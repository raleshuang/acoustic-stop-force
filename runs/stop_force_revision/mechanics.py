"""Equation (4) with optional sensor, mask and initial-force prior."""
import json
import sys
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares

from cases import MECH, scene
from baselines import acoustic_matrix

sys.path.insert(0, str(MECH/"pure_1p05_6144"))
from predict_structured6144 import StructuredProduct


class Solver:
    def __init__(self, calibration, mode, masked):
        folder = MECH/"calibration" if calibration == "nominal" else MECH/"pure_1p05_6144/calibration"
        tag = "1p00" if calibration == "nominal" else "1p05"
        path = folder/f"calibration_{tag}.npz"
        with np.load(path) as z:
            self.kernels = z["kernels"]
        stats = json.loads(path.with_suffix(".json").read_text())
        rate = 1000 if mode.startswith("high") else 100
        self.tp = np.arange(rate//2+1)/rate
        self.motion = scene.integrate_force(np.eye(len(scene.TF)))[::2000//rate]/scene.M
        self.pnorm = stats["trajectory_rms_about_X0"]*np.sqrt(len(self.tp))
        self.start = 8000 if mode == "position" else (640 if masked else 0)
        self.anorm = stats["audio_rms"]*np.sqrt(8000)
        self.prior = 1e-3/stats["pusher_force_rms_about_F0_event"]**2 if mode == "high_prior" else 0.
        self.penalty = 1e-5/stats["pusher_force_rms_about_F0_event"]**2
        audio = (acoustic_matrix(self.kernels[0])[self.start:,1:]/self.anorm
                 if self.start < 8000 else np.empty((0,1000)))
        design = np.vstack([audio, self.motion[:,1:]/self.pnorm])
        difference = np.eye(1000)-np.eye(1000,k=-1)
        self.factor = cho_factor(design.T@design+self.penalty*(difference.T@difference))
        self.design = StructuredProduct(design) if self.start == 0 else design
        self.offset = np.r_[np.zeros(len(audio)), self.motion.sum(1)/self.pnorm]
        offset_fit = cho_solve(self.factor, self.design.T@self.offset)
        self.offset_residual = self.offset-self.design@offset_fit
        slope = np.diff(offset_fit, prepend=0.)
        self.info = self.offset_residual@self.offset_residual+self.penalty*(slope@slope)

    def predict(self, x, audio, variable_initial):
        position = x[::500//(len(self.tp)-1)].astype(float)
        curve = CubicSpline(self.tp, position, bc_type=((1,0.), (2,0.)))
        p, v = curve(scene.TF), curve(scene.TF, 1)
        disp = position-(position[0] if variable_initial else scene.X0)
        def render(force, path):
            return scene.source_audio(np.interp(scene.TA, scene.TF, force), self.kernels[path])
        def residual(q, output=False):
            wall = scene.wall(p, v, *q)
            a = ((audio[self.start:] - render(wall, 1)[self.start:])/self.anorm
                 if self.start < 8000 else np.empty(0))
            target = np.r_[a, (disp+self.motion@wall)/self.pnorm]
            h0 = (self.offset_residual@target+self.prior*scene.F0)/(self.info+self.prior)
            centered = target-self.offset*h0
            delta = cho_solve(self.factor, self.design.T@centered)
            if output:
                # Position-only diagnostics do not need reconstructed sound.
                recon = render(wall,1)+render(np.r_[h0,h0+delta],0) if self.start < 8000 else None
                return wall, recon
            return np.r_[self.design@delta-centered, np.sqrt(self.penalty)*np.diff(delta, prepend=0.),
                         np.sqrt(self.prior)*(h0-scene.F0)]
        fit = least_squares(residual, [350.,3.], bounds=([20.,0.],[1500.,30.]),
                            x_scale=[350.,3.], max_nfev=35, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        return *residual(fit.x, True), fit.status


@lru_cache(maxsize=2)
def solver(calibration, mode, masked):
    return Solver(calibration, mode, masked)
