"""Stage 3 addendum: S2 (E3-gain minus E3-comp) on clean tokens, derived (not part of the frozen D1 output).
Uses the independent mask from stage3_d1_verify.py; same bootstrap stream (Philox 20261210, B = 10,000)."""
import numpy as np, pandas as pd
R="D:/cfamoa/"; m=np.load(R+"results/phase6_stage3/out/d1_mask_independent.npy"); keep=~m; N=m.shape[0]
rows=[]
for r in ["moa_s1","moa_s2","moa_s3"]:
    L=lambda c: np.load(R+f"results/qa/{r}/test/conds/{c}.npz")["dnll"].astype(np.float64)
    x=L("E3_gain_fixed")-L("E3_comp_fixed"); s_all=x.sum(1); s_cl=np.where(keep,x,0).sum(1); c_cl=keep.sum(1).astype(float)
    rng=np.random.Generator(np.random.Philox(20261210)); a=[];cl=[]
    for i in range(10):
        idx=rng.integers(0,N,size=(1000,N)); a.append(s_all[idx].sum(1)/(256*N)); cl.append(s_cl[idx].sum(1)/c_cl[idx].sum(1))
    a=np.concatenate(a); cl=np.concatenate(cl)
    rows.append(dict(run=r,test="S2_gain_minus_comp (derived)",mean_all=s_all.sum()/(256*N),mean_clean=s_cl.sum()/c_cl.sum(),
        ci_low_clean=np.quantile(cl,.025),ci_high_clean=np.quantile(cl,.975),diff=s_cl.sum()/c_cl.sum()-s_all.sum()/(256*N),
        diff_lo=np.quantile(cl-a,.025),diff_hi=np.quantile(cl-a,.975)))
d=pd.DataFrame(rows); d.to_csv(R+"results/phase6_stage3/out/d1_s2_derived.csv",index=False); print(d.round(5).to_string())
