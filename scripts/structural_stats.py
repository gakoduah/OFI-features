"""Significance of the impact-depth relation (Section 5): correlation of the half-hour
impact coefficient with inverse depth, its t-test, a bootstrap interval, and the
coefficient of variation of lambda*D. Same specification as ofi_rigor.py.
Run: python3 scripts/structural_stats.py xi_data"""
import sys, glob, os, json, numpy as np, pandas as pd
from scipy import stats
D = sys.argv[1] if len(sys.argv) > 1 else "xi_data"; LEVELS = 10; BUCKET = 1.0
def load(tk):
    mp=glob.glob(f"{D}/{tk}_*_message_10.csv")[0]; bp=glob.glob(f"{D}/{tk}_*_orderbook_10.csv")[0]
    msg=pd.read_csv(mp,header=None,names=["time","type","oid","size","price","dir"])
    book=pd.read_csv(bp,header=None).values.astype(float); t=msg["time"].values
    def lvl(m): o=4*(m-1); return book[:,o],book[:,o+1],book[:,o+2],book[:,o+3]
    def ofi_level(m):
        ap,asz,bp2,bsz=lvl(m)
        dWb=np.where(bp2>np.roll(bp2,1),bsz,np.where(bp2<np.roll(bp2,1),-np.roll(bsz,1),bsz-np.roll(bsz,1)))
        dWa=np.where(ap<np.roll(ap,1),asz,np.where(ap>np.roll(ap,1),-np.roll(asz,1),asz-np.roll(asz,1)))
        e=dWb-dWa; e[0]=0.0; return e
    E=np.column_stack([ofi_level(m) for m in range(1,11)])
    a1,as1,b1,bs1=lvl(1); mid=(a1+b1)/2/1e4; depth=(as1+bs1)/2.0
    bk=np.floor(t/BUCKET).astype(int)
    df=pd.DataFrame(E,columns=[f"o{m}" for m in range(1,11)]); df["bk"]=bk; df["mid"]=mid; df["dep"]=depth; df["sod"]=t
    g=df.groupby("bk")
    agg=g.agg({**{f"o{m}":"sum" for m in range(1,11)},"mid":["first","last"],"dep":"mean","sod":"first"})
    agg.columns=[f"o{m}" for m in range(1,11)]+["mf","ml","dep","sod"]; agg=agg.reset_index().iloc[1:-1]
    agg["dmid"]=(agg["ml"]-agg["mf"])*100; agg["ret"]=(agg["ml"]-agg["mf"])/agg["mf"]*1e4
    Z=agg[[f"o{m}" for m in range(1,11)]].values; Zs=(Z-Z.mean(0))/Z.std(0)
    w,V=np.linalg.eigh(np.cov(Zs.T)); pc1=V[:,-1]; pc1=pc1 if pc1.mean()>=0 else -pc1
    agg["ofi"]=Zs@pc1
    return agg, float(w[-1]/w.sum())

def nw_cov(X1,resid,L=10):
    n,k=X1.shape; S=(X1*resid[:,None]).T@(X1*resid[:,None])
    for l in range(1,L+1):
        wl=1-l/(L+1); Xu=X1*resid[:,None]; G=Xu[l:].T@Xu[:-l]; S+=wl*(G+G.T)
    XtXi=np.linalg.inv(X1.T@X1); return XtXi@S@XtXi


aapl, _ = load("AAPL")
aapl["hh"] = ((aapl["sod"] - 34200) // 1800).astype(int)
L, Dp = [], []
for hh, g in aapl.groupby("hh"):
    if len(g) < 50: continue
    L.append(np.polyfit(g["o1"], g["dmid"], 1)[0]); Dp.append(g["dep"].mean())
L, Dp = np.array(L), np.array(Dp)
r = float(np.corrcoef(L, 1 / Dp)[0, 1]); n = len(L)
t = r * np.sqrt((n - 2) / (1 - r ** 2)); p = 2 * stats.t.sf(abs(t), n - 2)
rng = np.random.default_rng(0); bs = []
for _ in range(10000):
    i = rng.integers(0, n, n)
    if np.std(L[i]) > 0: bs.append(np.corrcoef(L[i], 1 / Dp[i])[0, 1])
LD = L * Dp
os.makedirs("outputs", exist_ok=True)
out = {"corr": r, "n": int(n), "t": float(t), "p": float(p),
       "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
       "lamD_cv": float(LD.std() / LD.mean())}
json.dump(out, open("outputs/struct_stats.json", "w"), indent=1)
print(json.dumps(out, indent=1))
