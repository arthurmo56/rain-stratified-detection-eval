import json, os, sys, csv
from collections import Counter, defaultdict

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import IMAGENS, LABELS

ROOT = str(LABELS)
IMGS = str(IMAGENS)
OUT  = os.path.dirname(os.path.abspath(__file__))

DET_CATS = {"car","bus","person","bike","truck","motor","train","rider","traffic sign","traffic light"}

splits = sys.argv[1:] or ["train","val","test"]
rows = []
weather = defaultdict(Counter)      # split -> weather
wxt     = defaultdict(Counter)      # split -> (weather,timeofday)
scene_rain = Counter()
cats_all = Counter()
cats_rain = Counter()
empty_obj = defaultdict(int)
missing_img = defaultdict(int)
nbox_rain = []

for sp in splits:
    d = os.path.join(ROOT, sp)
    files = os.listdir(d)
    for i, fn in enumerate(files):
        if not fn.endswith(".json"): continue
        with open(os.path.join(d, fn), "r", encoding="utf-8") as f:
            try: j = json.load(f)
            except Exception: continue
        att = j.get("attributes") or {}
        w = att.get("weather","<none>"); t = att.get("timeofday","<none>"); sc = att.get("scene","<none>")
        weather[sp][w] += 1
        wxt[sp][(w,t)] += 1
        objs = []
        for fr in j.get("frames") or []:
            objs.extend(fr.get("objects") or [])
        boxes = [o for o in objs if "box2d" in o]
        if not boxes: empty_obj[sp] += 1
        c = Counter(o["category"] for o in boxes)
        cats_all.update(c)
        if w == "rainy":
            cats_rain.update(c)
            scene_rain[sc] += 1
            nbox_rain.append(len(boxes))
            if not os.path.exists(os.path.join(IMGS, sp, fn.replace(".json",".jpg"))):
                missing_img[sp] += 1
            rows.append([sp, j.get("name",fn[:-5]), w, t, sc, len(boxes)])
        if (i+1) % 10000 == 0:
            print(f"  {sp}: {i+1}/{len(files)}", flush=True)

print("\n=== WEATHER por split ===")
for sp in splits:
    tot = sum(weather[sp].values())
    print(f"\n[{sp}] total={tot}")
    for k,v in weather[sp].most_common():
        print(f"   {k:<20} {v:>7}  ({100*v/tot:5.2f}%)")

print("\n=== RAINY x TIMEOFDAY ===")
for sp in splits:
    r = {t:n for (w,t),n in wxt[sp].items() if w=="rainy"}
    print(f"[{sp}] rainy={sum(r.values())} -> {r}")

print("\n=== RAINY x SCENE (todos splits) ===")
for k,v in scene_rain.most_common(): print(f"   {k:<20} {v}")

print("\n=== Imagens sem box2d (por split) ===", dict(empty_obj))
print("=== Imagens rainy sem .jpg correspondente ===", dict(missing_img))

print("\n=== Categorias (todas as imagens) ===")
for k,v in cats_all.most_common(): print(f"   {k:<20} {v}")
print("\n=== Categorias (somente rainy) ===")
tr = sum(cats_rain.values())
for k,v in cats_rain.most_common(): print(f"   {k:<20} {v:>7} ({100*v/max(tr,1):5.2f}%)")
if nbox_rain:
    nbox_rain.sort()
    print(f"\nboxes/imagem rainy: media={sum(nbox_rain)/len(nbox_rain):.1f} mediana={nbox_rain[len(nbox_rain)//2]} min={nbox_rain[0]} max={nbox_rain[-1]}")

with open(os.path.join(OUT,"rainy_index.csv"),"w",newline="",encoding="utf-8") as f:
    wcsv = csv.writer(f); wcsv.writerow(["split","name","weather","timeofday","scene","n_boxes"]); wcsv.writerows(rows)
print(f"\nCSV -> {os.path.join(OUT,'rainy_index.csv')}  ({len(rows)} linhas)")
