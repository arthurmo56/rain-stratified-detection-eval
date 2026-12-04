"""Avalia as predicoes de uma run contra a verdade do BDD100K, com o mapeamento de classes do COCO.

Le o manifest e o predictions.json de uma run (ou de um smoke test), leva as
classes COCO para as oito classes do BDD100K que tem equivalente, roda o
COCOeval do pycocotools no conjunto inteiro e em cada recorte, e grava
metrics.json ao lado do manifest. Run de verdade (resultados/runs/) ganha
tambem linhas no index.csv; smoke nunca entra no indice.

    python experimentos/deteccao/avaliar.py resultados/smoke/<run_id>
    python experimentos/deteccao/avaliar.py resultados/runs/<run_id>

Mapeamento:
- avaliadas: person, car, truck, bus, train, motor, bike e traffic light;
- traffic sign sai da verdade;
- rider vira regiao ignorada de person (iscrowd=1 no pycocotools): deteccao
  person sobre um ciclista nao conta como acerto nem como falso positivo, e
  ciclista nao detectado nao conta como perda;
- predicao de classe COCO sem equivalente (stop sign, bird, ...) sai da
  avaliacao e entra na contagem de descartes, por grupo e por classe. E' ali
  que aparecem as gotas detectadas como bird, que o mAP nao enxerga.

Recortes: o conjunto inteiro, cada grupo (chuva, controle) e cada grupo por
timeofday. O recorte por periodo nao e' eixo de analise: existe para
conferir se a noite encobre a chuva. O recorte por tipo de degradacao fica
no avaliar_tipos.py.

No conjunto coco_val2017 (conferencia do pipeline) a verdade e' a do
COCO val2017 e a avaliacao e' a do mAP publicado: as 80 classes, sem
mapeamento, so o recorte do conjunto inteiro.
"""

import argparse
import csv
import hashlib
import importlib.metadata as md
import io
import json
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CODIGO_RUN, CONJUNTOS, INDICE_RUNS, REPO, base  # noqa: E402
from deteccao.coco import NOMES_COCO  # noqa: E402

# classe COCO -> classe BDD100K, pelos nomes, para nao depender de numeracao
COCO_PARA_BDD = {
    "person": "person", "bicycle": "bike", "car": "car", "motorcycle": "motor",
    "bus": "bus", "train": "train", "truck": "truck", "traffic light": "traffic light",
}

# Regras de classe de cada base. "para": classe prevista (nome COCO) -> classe
# da verdade; prevista fora dela vai para os descartes. "ignorada_como": classe
# da verdade que vira regiao ignorada de outra. "fora": classe que sai da verdade.
REGRAS = {
    "BDD100K": {
        "para": COCO_PARA_BDD, "ignorada_como": {"rider": "person"}, "fora": {"traffic sign"},
        "descricao": "COCO para 8 classes do BDD100K, rider como regiao ignorada de person, "
                     "traffic sign fora",
        "indice": "BDD100K-8",
    },
    "COCO": {
        "para": {n: n for n in NOMES_COCO.values()}, "ignorada_como": {}, "fora": set(),
        "descricao": "nenhum: as 80 classes do COCO, como no mAP publicado",
        "indice": "COCO-80",
    },
}

# score a partir do qual um descarte e' contado a parte. So descreve os
# descartes, nao filtra nada da avaliacao (o desenhar_caixas.py usa o mesmo).
LIMIAR_DESCARTE = 0.3

RESUMO = ["mAP", "mAP_50", "mAP_75", "AP_pequeno", "AP_medio", "AP_grande",
          "AR_1", "AR_10", "AR_100", "AR_pequeno", "AR_medio", "AR_grande"]


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def conferir_familia(manifests: list[dict]) -> None:
    """Recusa juntar na mesma tabela runs de familias diferentes.

    Familia: mesmo tipo de checkpoint (COCO ou fine-tune), mesmo treino, mesmo
    mapeamento de classes, mesmo conjunto congelado e mesmo split. Runs COCO
    nao tem o campo treino.
    """
    for campo in ("checkpoint_treino", "treino", "mapeamento_classes", "subconjunto_sha256", "split"):
        valores = {m.get(campo) for m in manifests}
        if len(valores) > 1:
            raise SystemExit(f"runs com {campo} diferente nao entram na mesma tabela: "
                             f"{', '.join(m['run_id'] for m in manifests)}")


def numero(v: float) -> float | None:
    """O pycocotools devolve -1 quando nao ha verdade para medir."""
    return None if v < 0 else round(float(v), 4)


def montar_verdade(doc: dict, ids: set[int], regras: dict) -> COCO:
    nome = {c["id"]: c["name"] for c in doc["categories"]}
    id_cat = {c["name"]: c["id"] for c in doc["categories"]}
    ignorada_como = regras["ignorada_como"]
    anotacoes = []
    for a in doc["annotations"]:
        if a["image_id"] not in ids or nome[a["category_id"]] in regras["fora"]:
            continue
        if nome[a["category_id"]] in ignorada_como:
            a = {**a, "category_id": id_cat[ignorada_como[nome[a["category_id"]]]], "iscrowd": 1}
        anotacoes.append(a)
    avaliadas = set(regras["para"].values())
    coco = COCO()
    coco.dataset = {"images": [i for i in doc["images"] if i["id"] in ids],
                    "annotations": anotacoes,
                    "categories": [c for c in doc["categories"] if c["name"] in avaliadas]}
    with redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def avaliar_recorte(gt: COCO, dt: COCO, ids: list[int]) -> dict:
    e = COCOeval(gt, dt, "bbox")
    e.params.imgIds = sorted(ids)
    with redirect_stdout(io.StringIO()):
        e.evaluate()
        e.accumulate()
        e.summarize()

    anots = gt.loadAnns(gt.getAnnIds(imgIds=ids))
    n_verdade = Counter(a["category_id"] for a in anots if not a["iscrowd"])
    precisao, revocacao = e.eval["precision"], e.eval["recall"]  # [T,R,K,A,M] e [T,K,A,M]
    por_classe = {}
    for k, cid in enumerate(e.params.catIds):
        p, p50, r = precisao[:, :, k, 0, -1], precisao[0, :, k, 0, -1], revocacao[:, k, 0, -1]
        por_classe[gt.cats[cid]["name"]] = {
            "n_verdade": n_verdade[cid],
            "AP": numero(p[p > -1].mean()) if (p > -1).any() else None,
            "AP_50": numero(p50[p50 > -1].mean()) if (p50 > -1).any() else None,
            "AR_100": numero(r[r > -1].mean()) if (r > -1).any() else None,
        }
    return {
        "n_imagens": len(ids),
        "n_verdade": sum(n_verdade.values()),
        "n_regioes_ignoradas": sum(a["iscrowd"] for a in anots),
        "n_predicoes": len(dt.getAnnIds(imgIds=ids)),
        **{k: numero(v) for k, v in zip(RESUMO, e.stats)},
        "por_classe": por_classe,
    }


def base_da_run(manifest: dict) -> tuple[dict, dict]:
    """Base do conjunto da run (config.caminhos.base) e as regras de classe dela."""
    b = base(manifest["subconjunto"])
    return b, REGRAS[b["dataset"]]


def familia(manifest: dict) -> str | None:
    """Subpasta das tabelas de uma familia de runs, dentro da pasta do conjunto.

    Nenhuma para os pesos COCO, o treino_id para um fine-tune e o nome do
    modelo para um modelo de outra origem, como o LocateAnything.
    """
    if manifest.get("treino"):
        return manifest["treino"]
    return None if manifest["checkpoint_treino"] == "COCO" else manifest["detector"]


def recortar(imagem: dict, conjunto: str) -> dict:
    """As linhas de `imagem` que estao no conjunto congelado `conjunto`, um recorte do conjunto da run.

    Serve para avaliar runs ja feitas num conjunto menor sem rodar o detector
    de novo, como o pareado_3para1_sem_descarte. Cada linha do recorte
    tem de ser igual a do conjunto da run, grupo inclusive.
    """
    with open(CONJUNTOS / conjunto, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    saida = {}
    for l in linhas:
        i = int(l["image_id"])
        if imagem.get(i) != l:
            raise SystemExit(f"{conjunto}: a imagem {i} nao esta no conjunto da run, ou esta com outros atributos")
        saida[i] = l
    return saida


def carregar(pasta: Path, manifest: dict, conjunto: str | None = None) -> tuple[dict, COCO, COCO, dict]:
    """Conjunto, verdade e predicoes de uma run, com as regras de classe da base aplicadas.

    Devolve a linha do conjunto de cada image_id, a verdade, as predicoes
    mantidas e os descartes (grupo -> classe COCO -> contagem). Com `conjunto`,
    so as imagens desse recorte do conjunto da run entram (recortar).
    """
    arquivo_conjunto = CONJUNTOS / manifest["subconjunto"]
    if sha256(arquivo_conjunto) != manifest["subconjunto_sha256"]:
        raise SystemExit(f"{arquivo_conjunto.name} mudou desde a inferencia: o conjunto deveria ser congelado")
    with open(arquivo_conjunto, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))[: manifest["n_imagens"]]  # smoke roda as N primeiras
    imagem = {int(l["image_id"]): l for l in linhas}
    da_run = set(imagem)
    if conjunto:
        imagem = recortar(imagem, conjunto)

    b, regras = base_da_run(manifest)
    doc = json.loads(b["verdade"].read_text(encoding="utf-8"))
    gt = montar_verdade(doc, set(imagem), regras)
    id_cat = {c["name"]: c["id"] for c in doc["categories"]}

    mantidas = []
    descartes = defaultdict(lambda: defaultdict(Counter))  # grupo -> classe COCO -> contagem
    for d in json.loads((pasta / "predictions.json").read_text(encoding="utf-8")):
        if d["image_id"] not in imagem:
            if d["image_id"] in da_run:
                continue  # imagem da run fora do recorte
            raise SystemExit(f"predicao para a imagem {d['image_id']}, fora do conjunto {arquivo_conjunto.name}")
        classe = NOMES_COCO[d["category_id"]]
        if classe in regras["para"]:
            mantidas.append({**d, "category_id": id_cat[regras["para"][classe]]})
        else:
            c = descartes[imagem[d["image_id"]].get("grupo", "todas")][classe]
            c["total"] += 1
            c[f"score_ge_{LIMIAR_DESCARTE}"] += d["score"] >= LIMIAR_DESCARTE
    if not mantidas:
        raise SystemExit("nenhuma predicao com classe avaliada: o mapeamento ou o detector estao errados")
    with redirect_stdout(io.StringIO()):
        dt = gt.loadRes(mantidas)
    return imagem, gt, dt, descartes


def avaliar_run(pasta: Path, indexar: bool = True) -> dict:
    manifest = json.loads((pasta / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "concluida":
        raise SystemExit(f"run {manifest['run_id']} nao esta concluida (status {manifest.get('status')})")
    smoke = manifest["smoke_test"]
    destino = pasta / "metrics.json"
    if destino.exists() and not smoke:
        raise SystemExit(f"{destino} ja existe. Run avaliada nunca e' reavaliada por cima.")
    # antes de gravar qualquer coisa: metrics.json gravado e recusado depois
    # deixaria a run sem como ser avaliada de novo
    alterado = bool(git("status", "--porcelain", *map(str, CODIGO_RUN)))
    if alterado and not smoke:
        raise SystemExit("codigo da deteccao com alteracao nao comitada: o numero de uma run tem que ser reproduzivel")
    b, regras = base_da_run(manifest)
    if manifest["split"] != b["split"]:
        raise SystemExit(f"split {manifest['split']}, a avaliacao no {b['dataset']} e' so em {b['split']}")

    imagem, gt, dt, descartes = carregar(pasta, manifest)
    linhas = list(imagem.values())

    recortes = {"todas": list(imagem)}
    # o conjunto do COCO nao tem grupo nem periodo: fica so o recorte "todas"
    grupos = sorted({l["grupo"] for l in linhas}) if "grupo" in linhas[0] else []
    for g in grupos:
        if len(grupos) > 1:
            recortes[f"grupo={g}"] = [i for i, l in imagem.items() if l["grupo"] == g]
        for t in sorted({l["timeofday"] for l in linhas if l["grupo"] == g}):
            recortes[f"grupo={g}|timeofday={t}"] = [
                i for i, l in imagem.items() if l["grupo"] == g and l["timeofday"] == t]

    metricas = {
        "run_id": manifest["run_id"],
        "avaliado_em": datetime.now().isoformat(timespec="seconds"),
        "smoke_test": smoke,
        "avaliacao": {
            "script": "experimentos/deteccao/avaliar.py",
            "commit_codigo": git("rev-parse", "HEAD"),
            "codigo_com_alteracoes_nao_comitadas": alterado,
            "verdade": b["verdade"].name,
            "verdade_sha256": sha256(b["verdade"]),
            "mapeamento_classes": regras["descricao"],
            "classes_avaliadas": sorted(set(regras["para"].values())),
            "pycocotools": md.version("pycocotools"),
            "max_det": 100,
        },
        "descartes": {g: {"total": sum(c["total"] for c in por.values()),
                          "por_classe_coco": {k: dict(v) for k, v in sorted(por.items(),
                                                                            key=lambda kv: -kv[1]["total"])}}
                      for g, por in sorted(descartes.items())},
        "recortes": {nome: avaliar_recorte(gt, dt, ids) for nome, ids in recortes.items()},
    }
    destino.write_text(json.dumps(metricas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if indexar and not smoke:
        indexar_run(manifest, metricas)
    return metricas


def indexar_run(manifest: dict, metricas: dict) -> None:
    """Uma linha por recorte de grupo. Os recortes por periodo ficam so no metrics.json."""
    with open(INDICE_RUNS, encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        colunas, existentes = leitor.fieldnames, {l["run_id"] for l in leitor}
    if manifest["run_id"] in existentes:
        raise SystemExit(f"{manifest['run_id']} ja esta no index.csv")
    with open(INDICE_RUNS, "a", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=colunas)
        for nome, r in metricas["recortes"].items():
            if "timeofday=" in nome:
                continue
            escritor.writerow({
                "run_id": manifest["run_id"], "data": manifest["data"][:10],
                "detector": manifest["detector"], "checkpoint_treino": manifest["checkpoint_treino"],
                "mapeamento_classes": base_da_run(manifest)[1]["indice"],
                "preprocessamento": manifest["preprocessamento"],
                "split": manifest["split"], "subconjunto": manifest["subconjunto"],
                "n_imagens": r["n_imagens"], "estrato": nome, "mAP": r["mAP"], "mAP_50": r["mAP_50"],
                "commit_codigo": manifest["commit_codigo"][:7],
                "observacao": f"avaliar.py em {metricas['avaliacao']['commit_codigo'][:7]}",
            })


def imprimir(m: dict) -> None:
    print(f"{m['run_id']}{' (smoke, fora do indice)' if m['smoke_test'] else ''}")
    print(f"  {'recorte':38} {'imagens':>7} {'verdade':>7} {'mAP':>6} {'mAP_50':>6} {'AR_100':>6}")
    for nome, r in m["recortes"].items():
        print(f"  {nome:38} {r['n_imagens']:7} {r['n_verdade']:7} {r['mAP']!s:>6} {r['mAP_50']!s:>6} "
              f"{r['AR_100']!s:>6}")
    for g, d in m["descartes"].items():
        top = ", ".join(f"{k} {v['total']}" for k, v in list(d["por_classe_coco"].items())[:5])
        print(f"  descartes em {g}: {d['total']} ({top})")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run", help="pasta da run: resultados/runs/<run_id> ou resultados/smoke/<run_id>")
    args = p.parse_args()
    imprimir(avaliar_run(Path(args.run)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
