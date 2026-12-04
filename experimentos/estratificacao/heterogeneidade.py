import cv2, numpy as np, csv, os, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import imagens, labels, RAINY_INDEX

IMG = str(imagens("val"))
CSV = str(RAINY_INDEX)
LAB = str(labels("val"))
import json

rainy=[]
with open(CSV, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["split"]=="val" and r["timeofday"]=="daytime": rainy.append(r["name"])

# pool clear daytime da val (mesmo split, mesma hora do dia)
clear=[]
for fn in os.listdir(LAB):
    j=json.load(open(os.path.join(LAB,fn),encoding="utf-8"))
    a=j.get("attributes") or {}
    if a.get("weather")=="clear" and a.get("timeofday")=="daytime": clear.append(fn[:-5])
random.seed(0); clear=random.sample(clear, len(rainy))

def feats(name):
    im = cv2.imread(os.path.join(IMG, name+".jpg"))
    if im is None: return None
    im = im[:400]                                    # recorta capo/painel do carro
    g  = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # veu: dark channel prior (alto = mais veu atmosferico)
    dark = cv2.erode(im.min(axis=2).astype(np.float32), np.ones((15,15),np.uint8)).mean()
    # contraste global
    rms = g.std()
    # energia de alta frequencia (proxy grosseiro de rastros/textura)
    lap = cv2.Laplacian(g, cv2.CV_32F).var()
    # saturacao media (chuva dessatura a cena)
    sat = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:,:,1].mean()
    return dark, rms, lap, sat

names=["dark_channel(veu)","contraste_RMS","energia_alta_freq","saturacao"]
out={}
for lbl, lst in (("rainy",rainy),("clear",clear)):
    vals=[]
    for n in lst:
        f=feats(n)
        if f: vals.append(f)
    A=np.array(vals); out[lbl]=A
    print(f"\n[{lbl}]  n={len(A)}")
    for i,nm in enumerate(names):
        c=A[:,i]
        cv_=c.std()/c.mean()*100
        print(f"  {nm:<20} media={c.mean():8.2f}  dp={c.std():7.2f}  CV={cv_:5.1f}%  "
              f"p10={np.percentile(c,10):7.2f}  p90={np.percentile(c,90):7.2f}  "
              f"amplitude_p10-p90={np.percentile(c,90)-np.percentile(c,10):7.2f}")

print("\n=== Dispersao INTERNA: chuva e mais heterogenea que tempo claro? ===")
for i,nm in enumerate(names):
    r=out["rainy"][:,i]; c=out["clear"][:,i]
    razao_dp = r.std()/c.std()
    # razao das amplitudes interdecis
    ar=np.percentile(r,90)-np.percentile(r,10); ac=np.percentile(c,90)-np.percentile(c,10)
    print(f"  {nm:<20} dp_rainy/dp_clear={razao_dp:5.2f}   amplitude_rainy/amplitude_clear={ar/ac:5.2f}")

print("\n=== Correlacao entre os eixos DENTRO do grupo rainy (co-ocorrem?) ===")
R=out["rainy"]
for i in range(4):
    for j in range(i+1,4):
        print(f"  corr({names[i]}, {names[j]}) = {np.corrcoef(R[:,i],R[:,j])[0,1]:+.2f}")

np.save("feats_rainy.npy", out["rainy"]); np.save("feats_clear.npy", out["clear"])
