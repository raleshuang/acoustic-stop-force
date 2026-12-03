"""Self-checks for dataset splits, preload observability, SNR scaling, masking, and causal streaming."""
import json

from run import Experiment, Network, scene, AUDIO, MECH, torch, np
from cases import AWINDOW, HERE, batches, corrupted, dynamics, kernels, mixed, parameters, SPLITS
from mechanics import solver


def main():
    exp = Experiment(smoke=True)
    stats = {}
    for split,expected in (("train",(6624,6144)),("dev",(768,768)),("test",(12288,12288))):
        sizes = tuple(3*len(parameters(split,case)["group"]) for case in ("nominal","shift5"))
        assert sizes == expected
        stats[split+"_nominal_shifted_records"] = sizes
    full_dev = SPLITS["dev"][0]*3
    dev_obs = AUDIO/"data/expanded_dev_inverse_observations.npz"
    dev_truth = AUDIO/"data/expanded_dev_sealed_truth.npz"
    if dev_obs.exists() and dev_truth.exists():
        for case,offset in (("nominal",0),("shift5",full_dev)):
            _,d = next(batches(exp.root,"dev",case,exp.limit))
            with np.load(dev_obs) as z:
                for key in ("group","branch"):
                    np.testing.assert_array_equal(d[key],z[key][offset:offset+len(d[key])])
                archived_audio = z["audio"][offset:offset+len(d["audio"])]
                np.testing.assert_allclose(d["audio"][:,0],archived_audio[:,0],atol=1e-16,rtol=0)
                np.testing.assert_array_equal(d["audio"][:,1:],archived_audio[:,1:])
                stats[case+"_audio_max_abs_difference"] = float(np.max(abs(archived_audio-d["audio"])))
                np.testing.assert_array_equal(d["x"][:,::10],z["trajectory"][offset:offset+len(d["x"])])
            with np.load(dev_truth) as z:
                np.testing.assert_array_equal(d["w"],z["wall_force"][offset:offset+len(d["w"])])
        stats["dev_force_position_group_branch_exact_match"] = True
    _,d = next(batches(exp.root,"dev","nominal",exp.limit))
    pred,_,status = solver("nominal","base",False).predict(d["x"][0],d["audio"][0],False)
    assert status>0
    ref = MECH/"mechanics/dev_1p00.npz"
    if ref.exists():
        with np.load(ref) as z:
            old = z["wall_force"][0]
        np.testing.assert_allclose(pred,old,atol=2e-6,rtol=0)
        stats["dev_mechanics_max_difference_N"] = float(np.max(abs(pred-old)))

    p = parameters("dev","equilibrium",1)
    p = {k:np.repeat(v,2) for k,v in p.items()}
    p.update(k=np.array([400.,400.]),preload=np.array([1.,1.8]))
    x,h,w = dynamics(p,0,"equilibrium")
    a = mixed(h,w,kernels("nominal"))
    assert np.min(w)>0
    np.testing.assert_allclose(x[:,1]-x[:,0],.002,atol=1e-12,rtol=0)
    np.testing.assert_allclose(w[:,1]-w[:,0],.8,atol=1e-10,rtol=0)
    np.testing.assert_allclose(a[0],a[1],atol=1e-13,rtol=0)
    stats["paired_preload_max_audio_difference"] = float(np.max(abs(a[0]-a[1])))
    stats["paired_preload_mean_wall_difference_N"] = float(np.mean(w[:,1]-w[:,0]))
    for snr in (40,30,20,10):
        noisy = corrupted(d,"snr"+str(snr))
        noise = (noisy["audio"]-d["audio"])[:,AWINDOW]
        observed = 20*np.log10(np.linalg.norm(d["audio"][:,AWINDOW],axis=1)/np.linalg.norm(noise,axis=1))
        np.testing.assert_allclose(observed,snr,atol=1e-4)
    stats["snr_checks_dB"] = [40,30,20,10]
    stats["encoder_noise_sd_um"] = float((noisy["x"][:,::10]-d["x"][:,::10]).std()*1e6)
    assert 4 < stats["encoder_noise_sd_um"] < 6
    masked = corrupted(d,"masked")
    assert not masked["audio"][:,:640].any()
    np.testing.assert_array_equal(masked["audio"][:,640:],d["audio"][:,640:])
    engine = solver("nominal","base",True)
    w_mask,_,_ = engine.predict(d["x"][0],masked["audio"][0],False)
    w_raw,_,_ = engine.predict(d["x"][0],d["audio"][0],False)
    np.testing.assert_array_equal(w_mask,w_raw)
    stats["masked_mechanics_ignores_first_640_samples"] = True
    _,reference = next(batches(exp.root,"test","nominal",exp.limit))
    for case in ("shift2p5","shift5","shift10","jitter"):
        _,shifted = next(batches(exp.root,"test",case,exp.limit))
        for key in ("group","branch","x","w"):
            np.testing.assert_array_equal(reference[key],shifted[key])
        assert not np.array_equal(reference["audio"],shifted["audio"])
    stats["E4_paired_trajectories_verified"] = True

    torch.manual_seed(1234)
    net = Network("causal").eval()
    with torch.inference_mode():
        a = torch.randn(1,1,8000)
        pred = net(a)
        later = a.clone()
        later[...,3200:] = torch.randn_like(later[...,3200:])
        torch.testing.assert_close(net(later)[:,:400],pred[:,:400],atol=0,rtol=0)
        chunks = a.split(256,dim=-1)
        history = {}
        streaming = torch.cat([net.stream(v,history,i==len(chunks)-1) for i,v in enumerate(chunks)],dim=1)
        torch.testing.assert_close(streaming,pred,atol=1e-5,rtol=1e-5)
        assert not history and pred.shape == (1,1001)
        stats["stream_vs_full_max_difference_normalized"] = (streaming-pred).abs().max().item()
    path = HERE/"smoke"/"checks.json"
    path.write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()
