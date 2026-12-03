"""Train and evaluate the E1-E5 stop-force estimation benchmarks."""
import argparse
import csv
import hashlib
import json
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_FORCE_PTX_JIT"] = "0"
from functools import lru_cache

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from cases import AUDIO, MECH, HERE, BRANCHES, WINDOW, batches, save, scene
from mechanics import solver
from networks import DEVICE, Network, fit, model_file, predict

SEEDS = tuple(range(2026111601,2026111606))
SCALE = .7221055626869202
METRICS = ("NRMSE_pct","peak_MAE_mN","delta_NRMSE_pct")
TRAIN_CASES = {"joint":("nominal","shift5"),"nominal":("nominal",),
               "masked":("masked","masked5"),"equilibrium":("equilibrium","equilibrium5")}


def scene_errors(w, truth, groups, branches):
    ids = groups[::3]
    if not (np.array_equal(groups,np.repeat(ids,3)) and len(np.unique(ids)) == len(ids)
            and np.array_equal(branches,np.tile(BRANCHES,len(ids)))):
        raise ValueError("Expected one ordered baseline/plus/minus triplet per scene")
    e = w[:,WINDOW].astype(float)-truth[:,WINDOW]
    rmse = lambda a: np.sqrt(np.mean(a*a,axis=1))*100/SCALE
    delta = e-(w[:,:1].astype(float)-truth[:,:1])
    peak = np.abs(w[:,WINDOW].max(1).astype(float)-truth[:,WINDOW].max(1))*1000
    scores = np.stack([rmse(e),peak,rmse(delta)],axis=1).reshape(len(ids),3,3).mean(1)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite force score")
    return scores


class Experiment:
    def __init__(self, smoke):
        self.limit = 2 if smoke else None
        self.root = HERE/("smoke" if smoke else "formal")
        self.root.mkdir(exist_ok=True)
        self.seeds = SEEDS[:1] if smoke else SEEDS
        self.rows = {}

    def inverse(self, split, case, start, d, mode="base", nominal_only=False):
        shifted = case in ("masked5","equilibrium5","shift5") and not nominal_only
        calibration = "shift5" if shifted else "nominal"
        path = self.root/"inverse"/split/case/f"{mode}_{calibration}"/f"{start:05d}.npz"
        if not path.exists():
            engine = solver(calibration, mode, case.startswith("masked"))
            out = [engine.predict(x,a,case.startswith("equilibrium")) for x,a in zip(d["x"],d["audio"])]
            w,recon,status = zip(*out)
            if min(status) <= 0:
                print(f"{path}: {sum(s<=0 for s in status)} unconverged fits; predictions retained",flush=True)
            arrays = dict(w=np.asarray(w,dtype="f4"),status=status,group=d["group"],branch=d["branch"])
            if mode == "base":
                arrays["audio"] = np.asarray(recon,dtype="f4")
            save(path,**arrays)
        with np.load(path) as z:
            return dict(z)

    def inputs(self, split, case, start, d, kind, protocol):
        a = d["audio"]
        if kind == "hybrid":
            m = self.inverse(split,case,start,d,nominal_only=protocol=="nominal")
            return np.stack([a,a-m["audio"]],axis=1), m["w"]
        if kind == "multimodal":
            x = CubicSpline(scene.TP,d["x"][:,::10],axis=1,
                            bc_type=((1,np.zeros(len(a))),(2,np.zeros(len(a)))))(scene.TA)
            return np.stack([a,x.astype("f4")],axis=1), 0.
        return a[:,None,:], 0.

    def pool(self, split, kind, protocol):
        inputs, targets = [],[]
        for case in TRAIN_CASES[protocol]:
            for start,d in batches(self.root,split,case,self.limit):
                x,base = self.inputs(split,case,start,d,kind,protocol)
                inputs.append(x)
                targets.append(d["w"]-base)
        return np.concatenate(inputs), np.concatenate(targets)

    def ensure_models(self, kind, protocol, seeds):
        missing = []
        for seed in seeds:
            path = model_file(self.root,kind,protocol,seed)
            if not path.exists() or "finished_epoch" not in torch.load(path,map_location="cpu",weights_only=False):
                missing.append(seed)
        if missing:
            train,dev = self.pool("train",kind,protocol),self.pool("dev",kind,protocol)
            for seed in missing:
                print("training",kind,protocol,seed,len(train[0]),len(dev[0]),flush=True)
                fit(self.root,kind,protocol,seed,train,dev,bool(self.limit))

    @lru_cache(maxsize=100)
    def measure(self, kind, protocol, case):
        learned = kind in ("audio","causal","multimodal","hybrid")
        seeds = self.seeds if learned else (0,)
        if kind == "audio" and protocol in ("masked","equilibrium"):
            seeds = seeds[:3]
        if learned:
            self.ensure_models(kind,protocol,seeds)
        results = []
        for seed in seeds:
            path = self.root/"scores"/f"{kind}_{protocol}_{case}_{seed}.npz"
            if not path.exists():
                if learned:
                    state = torch.load(model_file(self.root,kind,protocol,seed),map_location="cpu",weights_only=False)
                    model = Network(kind).to(DEVICE).eval()
                    model.load_state_dict(state["net"])
                scores,groups = [],[]
                for start,d in batches(self.root,"test",case,self.limit):
                    if learned:
                        x,base = self.inputs("test",case,start,d,kind,protocol)
                        w = predict(model,state,x)+base
                    else:
                        w = self.inverse("test",case,start,d,kind,protocol=="nominal")["w"]
                    scores.append(scene_errors(w,d["w"],d["group"],d["branch"]))
                    groups.append(d["group"][::3])
                save(path, group=np.concatenate(groups),errors=np.concatenate(scores),metrics=METRICS)
            with np.load(path) as z:
                results.append(z["errors"].mean(0))
        return np.array(results)

    def record(self, slot, values, metric, sd_only=False):
        a = values[:,metric]
        sd = a.std(ddof=1) if len(a)>1 else None
        self.rows[slot] = dict(slot=slot,metric=METRICS[metric],mean=(sd if sd_only else a.mean()),
                               seed_sd=None if sd_only else sd,runs=len(a))

    def legacy(self):
        ctrl = HERE/"formal/baseline_scores"
        n_scenes = self.limit or 4096
        scores = []
        for s in self.seeds[:3]:
            with np.load(ctrl/f"legacy_fixed_lr_audio_nominal_{s}.npz") as z:
                scores.append(z["errors"][:n_scenes].mean(0))
        with np.load(ctrl/"legacy_mechanics_dual_nominal.npz") as z:
            m = z["errors"][:n_scenes].mean(0)[None,:]
        if not self.limit:
            np.testing.assert_allclose([np.mean(scores,axis=0)[0],m[0,0]],[.3762,.4551],atol=.00005)
        self.record("E2.0b",np.array(scores),2)
        self.record("E2.0d",m,2)

    def group(self, group):
        if group == "baseline":
            self.legacy()
        elif group == "E1":
            for i,kind in enumerate(("audio","causal","position","high_prior","multimodal","hybrid"),1):
                for j,case in enumerate(("nominal","shift5")):
                    scores = self.measure(kind,"joint",case)
                    for m in (0,1):
                        self.record(f"E1.{i}"+chr(97+2*j+m),scores,m)
                    if i == 1 and not j:
                        self.record("E1.1e",scores,0,sd_only=True)
            for case in ("nominal","shift5"):
                self.record("control.1kHz_without_prior."+case,self.measure("high","joint",case),0)
        elif group == "E2":
            self.legacy()
            self.record("E2.0f",self.measure("multimodal","joint","nominal"),2)
            for i,case in enumerate(("masked","equilibrium"),1):
                for j,kind in enumerate(("audio","base","multimodal")):
                    scores = self.measure(kind,case,case)
                    for k,m in enumerate((0,2)):
                        self.record(f"E2.{i}"+chr(97+2*j+k),scores,m)
        else:
            cases = {"E3":("single","hold","ramp"),"E4":("nominal","shift2p5","shift5","shift10","jitter"),
                     "E5":("nominal","snr40","snr30","snr20","snr10")}[group]
            protocol = "nominal" if group=="E4" else "joint"
            for i,case in enumerate(cases, int(group=="E3")):
                for j,kind in enumerate(("audio","base","hybrid")):
                    scores = self.measure(kind,protocol,case)
                    for k in (0,1):
                        self.record(f"{group}.{i}"+chr(97+2*j+k),scores,k)
        path = self.root/f"{group}_slots.csv"
        with path.open("w",newline="",encoding="utf-8") as f:
            writer = csv.DictWriter(f,fieldnames=("slot","metric","mean","seed_sd","runs"))
            writer.writeheader()
            writer.writerows(self.rows.values())
        print(path,flush=True)
        self.rows.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["baseline","E1","E2","E3","E4","E5","all"])
    parser.add_argument("--smoke",action="store_true",help="two expanded scenes per split, one seed and one epoch")
    args = parser.parse_args()
    exp = Experiment(args.smoke)
    for group in (("E1","E2","E3","E4","E5") if args.group=="all" else (args.group,)):
        exp.group(group)
