"""Offline, causal streaming, multimodal, and residual hybrid TCN estimators."""
import os
import sys
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cases import AUDIO
sys.path.insert(0, str(AUDIO))
from train_models import AudioForceNet, loss_fn, DEVICE


class LeftConv(nn.Conv1d):
    def forward(self, x):
        left = (self.kernel_size[0]-1)*self.dilation[0]
        return super().forward(F.pad(x, (left, 0)))


class FrameNorm(nn.GroupNorm):
    def forward(self, x):
        # GroupNorm on channels only; each timestamp has its own statistics.
        n,c,t = x.shape
        return super().forward(x.transpose(1,2).reshape(n*t,c,1)).reshape(n,t,c).transpose(1,2)


def causal_layers(module):
    for name, layer in module.named_children():
        if isinstance(layer, nn.Conv1d) and layer.kernel_size != (1,):
            setattr(module, name, LeftConv(layer.in_channels, layer.out_channels,
                                          layer.kernel_size, layer.stride, dilation=layer.dilation))
        elif isinstance(layer, nn.GroupNorm):
            setattr(module, name, FrameNorm(layer.num_groups, layer.num_channels))
        else:
            causal_layers(layer)


class Network(AudioForceNet):
    def __init__(self, kind):
        super().__init__(32 if kind == "hybrid" else 96)
        self.kind = kind
        if kind in ("multimodal", "hybrid"):
            self.front[0] = nn.Conv1d(2,48,9,stride=2,padding=4)
        elif kind == "causal":
            causal_layers(self)

    def forward(self, x):
        y = self.head(self.blocks(self.front(x)))
        if self.kind == "causal":
            # Frame j ends at audio sample 8*j. The 500 ms endpoint holds frame 999.
            return F.pad(y[:,0], (0,1), mode="replicate")
        return F.interpolate(y,size=1001,mode="linear",align_corners=False)[:,0]

    def stream(self, chunk, history, final=False):
        """Emit 2 kHz predictions; pass a fresh history dict for each recording."""
        if self.kind != "causal" or chunk.shape[-1] % 8 or chunk.shape[-1] == 0:
            raise ValueError("Streaming requires a causal model and a positive multiple of 8 audio samples")
        def apply(layer,x):
            if isinstance(layer,LeftConv):
                n = (layer.kernel_size[0]-1)*layer.dilation[0]
                prev = history.get(layer)
                if prev is None:
                    prev = x.new_zeros((*x.shape[:-1],n))
                joined = torch.cat((prev,x),dim=-1)
                history[layer] = joined[:,:,-n:].detach().clone()
                return F.conv1d(joined,layer.weight,layer.bias,layer.stride,dilation=layer.dilation)
            return layer(x)
        def sequence(layers,x):
            for layer in layers:
                x = apply(layer,x)
            return x
        x = sequence(self.front,chunk)
        for block in self.blocks:
            x = x+.25*sequence(block.net,block.norm(x))
        y = sequence(self.head,x)[:,0]
        if final:
            history.clear()
            y = F.pad(y,(0,1),mode="replicate")
        return y


def model_file(root, kind, protocol, seed):
    return root/"models"/f"{kind}_{protocol}_{seed}.pt"


def write_model(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        torch.save(state, file)
    os.replace(file.name,path)


def fit(root, kind, protocol, seed, training, validation, smoke):
    path = model_file(root,kind,protocol,seed)
    torch.manual_seed(seed)
    net = Network(kind).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-4)
    fixed = kind == "audio" and protocol in ("masked","equilibrium")
    schedule = None if fixed else torch.optim.lr_scheduler.CosineAnnealingLR(opt,300,eta_min=1e-6)
    last_epoch = 1 if smoke else (400 if fixed else 300)
    x,y = training
    # Channel scales come exclusively from the training pool. Both hybrid inputs use s_A.
    scales = np.sqrt(np.mean(np.square(x,dtype=np.float64),axis=(0,2)))
    if kind == "hybrid":
        scales[1] = scales[0]
    stats = dict(scales=scales.astype("f4"), mu=float(y.mean()), sigma=float(y.std()))
    def tensors(pair):
        x,y = pair
        return torch.from_numpy(x/stats["scales"][None,:,None]), torch.from_numpy((y-stats["mu"])/stats["sigma"])
    x,y = tensors(training)
    vx,vy = tensors(validation)
    best,best_epoch = np.inf,0
    resume = path.with_suffix(".resume")
    start = 1
    if resume.exists():
        s = torch.load(resume,map_location="cpu",weights_only=False)
        net.load_state_dict(s["net"])
        opt.load_state_dict(s["optimizer"])
        if schedule is not None:
            schedule.load_state_dict(s["scheduler"])
        torch.set_rng_state(s["rng"])
        best,best_epoch,start = s["best"],s["best_epoch"],s["epoch"]+1
    epoch = start-1
    for epoch in range(start,last_epoch+1):
        net.train()
        for ids in torch.randperm(len(x)).split(64):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(x[ids].to(DEVICE)),y[ids].to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        if schedule is not None:
            schedule.step()
        net.eval()
        with torch.no_grad():
            val = sum(float(loss_fn(net(a.to(DEVICE)),b.to(DEVICE)))*len(a)
                      for a,b in zip(vx.split(32),vy.split(32)))/len(vy)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite validation loss at epoch {epoch}")
        if not np.isfinite(best) or val < best-1e-5*max(1.,abs(best)):
            best,best_epoch = val,epoch
            write_model(path,dict(net=net.state_dict(),kind=kind,seed=seed,protocol=protocol,
                                  epoch=epoch,validation_loss=val,**stats))
        if fixed and epoch >= 100 and epoch-best_epoch >= 45:
            break
        if epoch%5 == 0:
            write_model(resume,dict(net=net.state_dict(),optimizer=opt.state_dict(),
                        scheduler=schedule.state_dict() if schedule else None,rng=torch.get_rng_state(),
                        epoch=epoch,best=best,best_epoch=best_epoch))
        if epoch%10 == 0:
            print(kind,protocol,seed,"epoch",epoch,"validation loss",val,flush=True)
    # Only completed training is eligible for use by the frozen evaluations.
    state = torch.load(path,map_location="cpu",weights_only=False)
    state["finished_epoch"] = epoch
    write_model(path,state)
    resume.unlink(missing_ok=True)


def predict(net, state, x):
    with torch.inference_mode():
        x = torch.from_numpy(x/state["scales"][None,:,None])
        y = torch.cat([net(batch.to(DEVICE)).cpu() for batch in x.split(32)]).numpy()
    return y*state["sigma"]+state["mu"]
