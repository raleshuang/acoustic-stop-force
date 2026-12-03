from pathlib import Path
import os,json,time,csv,hashlib,traceback
os.environ.setdefault("OMP_NUM_THREADS","4");os.environ.setdefault("MKL_NUM_THREADS","4");os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"runs/audio_only_from_scratch_20261116";DATA=OUT/"data"
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(4);DEVICE="cuda" if torch.cuda.is_available() else "cpu"
SEEDS=[2026111601,2026111602,2026111603];SW=.7221055626869202
def log(s):
 x=time.strftime("%Y-%m-%dT%H:%M:%S")+" "+s;print(x,flush=True)
 with open(OUT/"logs"/"training.log","a",encoding="utf-8") as f:f.write(x+"\n")
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
 return h.hexdigest()
def load_allowed(path):
 with np.load(path,allow_pickle=False) as z:
  return z["audio"],z["wall_force"]
class Block(nn.Module):
 def __init__(self,c,d):
  super().__init__();self.net=nn.Sequential(nn.Conv1d(c,c,5,padding=2*d,dilation=d),nn.GELU(),nn.Conv1d(c,c,1));self.norm=nn.GroupNorm(8,c)
 def forward(self,x):return x+.25*self.net(self.norm(x))
class AudioForceNet(nn.Module):
 def __init__(self,width=96):
  super().__init__();self.front=nn.Sequential(nn.Conv1d(1,48,9,stride=2,padding=4),nn.GELU(),nn.Conv1d(48,width,9,stride=2,padding=4),nn.GELU(),nn.Conv1d(width,width,5,stride=2,padding=2),nn.GELU());self.blocks=nn.Sequential(*[Block(width,d) for d in (1,2,4,8,16,32,1,2)]);self.head=nn.Sequential(nn.Conv1d(width,width//2,3,padding=1),nn.GELU(),nn.Conv1d(width//2,1,1))
 def forward(self,a):
  x=self.front(a[:,None,:]);x=self.blocks(x);y=self.head(x)[:,0,:]
  return F.interpolate(y[:,None,:],size=1001,mode="linear",align_corners=False)[:,0,:]
def loss_fn(p,y):
 return .35*F.mse_loss(p,y)+.45*F.mse_loss(p[:,80:801],y[:,80:801])+.15*F.mse_loss(p[:,80:801].amax(1),y[:,80:801].amax(1))+.05*F.mse_loss(p[:,1:]-p[:,:-1],y[:,1:]-y[:,:-1])
def metrics(p,y):
 e=p[:,80:801]-y[:,80:801];n=100*np.sqrt(np.mean(e*e,axis=1))/SW;pk=np.abs(np.max(p[:,80:801],axis=1)-np.max(y[:,80:801],axis=1));return float(n.mean()),float(pk.mean())
def fit(tag,seed,xa,ya,va,vy,max_epochs=400):
 torch.manual_seed(seed);np.random.seed(seed%2**32)
 am=float(np.sqrt(np.mean(xa.astype(np.float64)**2)));ym=float(ya.mean());ys=float(ya.std())
 x=torch.from_numpy(xa/am).float().to(DEVICE);y=torch.from_numpy((ya-ym)/ys).float().to(DEVICE)
 vx=torch.from_numpy(va/am).float().to(DEVICE);vy=torch.from_numpy((vy-ym)/ys).float().to(DEVICE)
 model=AudioForceNet().to(DEVICE);opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
 best=float("inf");best_epoch=0;bad=0;rows=[];ck=OUT/"models"/f"{tag}_seed_{seed}.pt";latest=OUT/"checkpoints"/f"{tag}_seed_{seed}_latest.pt";start_epoch=1
 if latest.exists():
  state=torch.load(latest,map_location=DEVICE,weights_only=False)
  if state.get("seed")==seed and abs(state.get("audio_rms",am)-am)<1e-12 and abs(state.get("target_mean",ym)-ym)<1e-12 and abs(state.get("target_std",ys)-ys)<1e-12:
   model.load_state_dict(state["state_dict"]);opt.load_state_dict(state["optimizer"]);best=state["best"];best_epoch=state["best_epoch"];bad=state["bad"];rows=state["rows"];start_epoch=int(state["epoch"])+1;log(f"resume {tag} seed={seed} from epoch {start_epoch-1}")
 for epoch in range(start_epoch,max_epochs+1):
  model.train();order=torch.randperm(len(x),device=DEVICE);ls=[]
  for ids in order.split(64):
   opt.zero_grad(set_to_none=True);p=model(x[ids]);loss=loss_fn(p,y[ids]);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();ls.append(float(loss.detach()))
  model.eval()
  with torch.no_grad():
   vp=model(vx);vl=float(loss_fn(vp,vy));pred=vp.cpu().numpy()*ys+ym;nrm,pk=metrics(pred,vy.cpu().numpy()*ys+ym)
  rows.append({"epoch":epoch,"train_loss":float(np.mean(ls)),"val_loss":vl,"val_nrmse_pct":nrm,"val_peak_mae_N":pk})
  if not np.isfinite(best) or vl<best-1e-5*max(1.,abs(best)):
   best=vl;best_epoch=epoch;bad=0;torch.save({"state_dict":model.state_dict(),"seed":seed,"epoch":epoch,"audio_rms":am,"target_mean":ym,"target_std":ys,"width":96,"architecture":"AudioForceNet-v1"},ck)
  else:bad+=1
  if epoch%5==0:
   torch.save({"epoch":epoch,"state_dict":model.state_dict(),"optimizer":opt.state_dict(),"best":best,"best_epoch":best_epoch,"bad":bad,"rows":rows,"audio_rms":am,"target_mean":ym,"target_std":ys,"seed":seed},latest)
   with open(OUT/"logs"/f"{tag}_seed_{seed}.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  if epoch%10==0:log(f"{tag} seed={seed} epoch={epoch} train={np.mean(ls):.6g} dev={vl:.6g} nrmse={nrm:.4f}% peak={pk:.6f} best_epoch={best_epoch}")
  if epoch>=100 and bad>=45:break
 with open(OUT/"logs"/f"{tag}_seed_{seed}.csv","w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 z=torch.load(ck,map_location="cpu",weights_only=False)
 log(f"{tag} seed={seed} selected epoch={best_epoch} dev_loss={best:.8g} weights_sha={sha(ck)}")
 return {"seed":seed,"checkpoint":str(ck),"sha256":sha(ck),"best_epoch":best_epoch,"best_dev_loss":best,"audio_rms":am,"target_mean":ym,"target_std":ys}
def main():
 # Original-data reference.
 xa,ya=load_allowed(DATA/"original_train_allowed.npz")
 v1,y1=load_allowed(DATA/"original_val_id_allowed.npz");v2,y2=load_allowed(DATA/"original_val_combo_allowed.npz")
 va=np.concatenate([v1,v2]);vy=np.concatenate([y1,y2])
 ref=[fit("original480",s,xa,ya,va,vy) for s in SEEDS]
 (OUT/"original480_reference.json").write_text(json.dumps({"train_records":480,"train_scenes":160,"dev_records":96,"dev_scenes":32,"models":ref},indent=2),encoding="utf-8")
 # Expanded training. No group, trajectory, source audio, or physical parameters read.
 xe,ye=load_allowed(DATA/"expanded_train_allowed.npz")
 xa2=np.concatenate([xa,xe]);ya2=np.concatenate([ya,ye])
 vd,yd=load_allowed(DATA/"expanded_dev_allowed.npz")
 log(f"expanded training arrays: audio={xa2.shape}, wall_force={ya2.shape}; dev={vd.shape}; GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
 final=[fit("expanded",s,xa2,ya2,vd,yd) for s in SEEDS]
 manifest={"seeds":final,"train_records":len(xa2),"train_audio_rms":float(np.sqrt(np.mean(xa2.astype(np.float64)**2))),"dev_records":len(vd),"dev_conditions":[1.0,1.05],"architecture":"AudioForceNet-v1: Conv1D stem stride 2x2x2, width 96, 8 residual dilated blocks [1,2,4,8,16,32,1,2], linear interpolation to 1001 outputs","optimizer":"AdamW(lr=3e-4, weight_decay=1e-4), batch=64, gradient norm clip=1.0","max_epochs":400,"early_stop":"after epoch 100, 45 epochs without >=1e-5 absolute composite validation-loss improvement threshold","loss":"0.35 full-curve MSE + 0.45 window 80:801 MSE + 0.15 peak MSE + 0.05 first-difference MSE","normalization":"single training-set audio RMS divisor; training-label global mean and standard deviation; all fixed per model at inference","training_inputs":["audio [N,8000]"],"training_targets":["wall_force [N,1001]"],"not_read":["trajectory","push-head force","velocity","source-separated audio","physical parameters","inverse outputs","blind data"],"selection":"lowest validation composite loss checkpoint independently within each fixed seed; no ensemble"}
 (OUT/"model_selection.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
 log("all three expanded models trained and checkpoints selected")
if __name__=="__main__":main()
