import json, os, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import LABELS

ROOT = str(LABELS)

def load(sp, fn):
    with open(os.path.join(ROOT, sp, fn), encoding="utf-8") as f: return json.load(f)

def boxes(j):
    o=[]
    for fr in j.get("frames") or []: o.extend(fr.get("objects") or [])
    return [x for x in o if "box2d" in x]

# --- val: rainy vs clear, tamanho dos objetos e oclusao ---
sp="val"
stats=defaultdict(lambda: {"n_img":0,"cats":Counter(),"small":0,"med":0,"large":0,"occ":0,"trunc":0,"tot":0})
pair=Counter()
for fn in os.listdir(os.path.join(ROOT,sp)):
    j=load(sp,fn); att=j.get("attributes") or {}
    w=att.get("weather"); t=att.get("timeofday"); sc=att.get("scene")
    if w not in ("rainy","clear"): continue
    key=w
    s=stats[key]; s["n_img"]+=1
    if w=="clear": pair[(t,sc)]+=1
    for b in boxes(j):
        d=b["box2d"]; a=(d["x2"]-d["x1"])*(d["y2"]-d["y1"])
        s["cats"][b["category"]]+=1; s["tot"]+=1
        s["small"]+= a<32*32; s["med"]+= 32*32<=a<96*96; s["large"]+= a>=96*96
        at=b.get("attributes") or {}
        s["occ"]+= bool(at.get("occluded")); s["trunc"]+= bool(at.get("truncated"))

for k in ("clear","rainy"):
    s=stats[k]; tot=max(s["tot"],1)
    print(f"\n[{sp} / {k}] imagens={s['n_img']}  caixas={s['tot']}  ({s['tot']/max(s['n_img'],1):.1f}/img)")
    print(f"   pequenos(<32px2)={100*s['small']/tot:.1f}%  medios={100*s['med']/tot:.1f}%  grandes={100*s['large']/tot:.1f}%")
    print(f"   ocluidos={100*s['occ']/tot:.1f}%  truncados={100*s['trunc']/tot:.1f}%")

# --- projecao: caixas por classe em amostras de N imagens rainy DIURNAS (val) ---
rain_day=[]
for fn in os.listdir(os.path.join(ROOT,sp)):
    j=load(sp,fn); att=j.get("attributes") or {}
    if att.get("weather")=="rainy" and att.get("timeofday")=="daytime":
        rain_day.append(Counter(b["category"] for b in boxes(j)))
tot=Counter()
for c in rain_day: tot.update(c)
n=len(rain_day)
print(f"\n=== val rainy+daytime: {n} imagens, {sum(tot.values())} caixas ===")
print(f"{'classe':<15}{'total':>8}{'por 250 img':>13}{'por 500 img':>13}")
for k,v in tot.most_common():
    print(f"{k:<15}{v:>8}{v/n*250:>13.0f}{v/n*500:>13.0f}")

print("\n=== val clear: pool para grupo de controle pareado (timeofday, scene) ===")
for k,v in pair.most_common(6): print(f"   {k}  ->  {v}")
