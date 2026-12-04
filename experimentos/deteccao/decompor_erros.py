"""Decompoe os erros de deteccao das runs com o TIDE (Bolya et al., ECCV 2020).

A pergunta: o detector nao acha o objeto, ou acha e classifica errado? O TIDE
separa cada erro num tipo, a IoU 0,5 e com limiar de fundo 0,1:

- Cls: caixa no lugar de um objeto (IoU >= 0,5), com a classe errada;
- Loc: classe certa, caixa mal posicionada (0,1 <= IoU < 0,5);
- Both: classe errada e caixa mal posicionada;
- Dupe: segunda caixa num objeto ja achado;
- Bkg: caixa onde nao ha objeto (IoU < 0,1 com tudo);
- Miss: objeto da verdade que nenhuma caixa achou nem explicou.

dAP e' quanto o AP50 subiria se aquele tipo de erro fosse corrigido. O Cls
do TIDE junta dois casos: o objeto achado so com a classe errada, e o objeto
achado com a classe certa e tambem com outra (o YOLO11n da' mais de um rotulo
por caixa). Por isso sai tambem o destino de cada objeto da verdade, por
tamanho, em destino_objetos.csv: achado (alguma caixa da classe certa com IoU
>= 0,5), so com a classe errada, so com a caixa mal posicionada, ou sem caixa
nenhuma. Sai com todas as caixas da run, como o AP as ve, e so com as de score
>= 0,3, como a figura do ver_imagem.py as mostra. Com score >= 0,3 sai tambem
a conta de cada imagem (erros_por_imagem.csv), que escolhe os casos extremos
das folhas (folhas_casos.py).

Regras de classe: as do avaliar.py, pelo carregar(). O AP e os erros
sao das oito classes avaliadas. As caixas de classe sem equivalente (bird,
umbrella, ...) saem do AP e ficam numa conta a parte, contra a verdade
inteira, com traffic sign e rider: sobre um objeto (IoU >= 0,5 com alguma
caixa da verdade), no fundo (IoU < 0,1) ou entre os dois. E' ali que aparecem
as gotas marcadas como bird.

Recortes: a chuva e o controle inteiros e os estratos exclusivos de
degradacao da chuva (avaliar_tipos.py). O estrato nao tem controle proprio
aqui: o AP em poucas imagens sai inflado, entao o estrato se le contra
os outros estratos e contra a chuva inteira, nao como diferenca absoluta.

Nao e' run nova. Confere que o AP50 do TIDE nos grupos bate com o mAP_50 do
metrics.json, que e' a prova de que as regras de classe foram respeitadas.

    python experimentos/deteccao/decompor_erros.py resultados/runs/<run_id> [...] --anotador arthur
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from pycocotools import mask as mask_utils
from tidecv.data import Data
from tidecv.errors.main_errors import (BackgroundError, BoxError, ClassError, DuplicateError, MissedError,
                                       OtherError)
from tidecv.quantify import TIDE, TIDERun

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import ANOTACAO, CODIGO_RUN, REPO, tabela  # noqa: E402
from deteccao.avaliar import LIMIAR_DESCARTE, base_da_run, carregar, conferir_familia, familia, git  # noqa: E402
from deteccao.avaliar_tipos import estrato_exclusivo, estratos, ler_rotulos  # noqa: E402
from deteccao.coco import NOMES_COCO  # noqa: E402

IOU_POSITIVO, IOU_FUNDO = 0.5, 0.1  # padrao do TIDE
TIPOS = [ClassError, BoxError, OtherError, DuplicateError, BackgroundError, MissedError]
assert TIPOS == TIDE._error_types
ESTRATOS = ["sem_tipo", "so_gota", "so_nevoa", "combinacao"]  # exclusivos; so_rastro tem 0 imagens
FAIXAS = {"pequeno": (0, 32 ** 2), "medio": (32 ** 2, 96 ** 2), "grande": (96 ** 2, math.inf)}  # as do COCO
TOLERANCIA_AP50 = 0.005
COLUNAS_IMAGEM = [f"{d}_{t}" for t in ("pequeno", "medio_grande")
                  for d in ("n", "achado", "classe_errada", "caixa_ruim", "sem_caixa")]
COLUNAS_IMAGEM += ["caixas_no_fundo", "caixas_no_fundo_sem_equivalente"]


def faixa(bbox) -> str:
    area = bbox[2] * bbox[3]
    return next(n for n, (a, b) in FAIXAS.items() if a <= area < b)


def rodar_tide(gt, dt, ids: list[int], limiar: float = 0.0) -> tuple[TIDERun, Data]:
    """TIDE num recorte, com as predicoes de score >= limiar. iscrowd (o rider) vira regiao ignorada."""
    verdade, predicao = Data("verdade"), Data("predicao")
    for c in gt.loadCats(gt.getCatIds()):
        verdade.add_class(c["id"], c["name"])
        predicao.add_class(c["id"], c["name"])
    for i in ids:
        verdade.add_image(i, str(i))
        predicao.add_image(i, str(i))
        for a in gt.imgToAnns[i]:
            if a["iscrowd"]:
                verdade.add_ignore_region(i, a["category_id"], a["bbox"])
            else:
                verdade.add_ground_truth(i, a["category_id"], a["bbox"])
        for d in dt.imgToAnns[i]:
            if d["score"] >= limiar:
                predicao.add_detection(i, d["category_id"], d["score"], d["bbox"])
    return TIDERun(verdade, predicao, IOU_POSITIVO, IOU_FUNDO, "bbox", 100, True), verdade


def destino_de_cada_objeto(run: TIDERun) -> list[tuple[int, str, str]]:
    """(imagem, faixa de tamanho, destino) de cada objeto da verdade: achado, classe_errada, caixa_ruim ou sem_caixa.

    Objeto nao achado que nenhuma caixa explica e' o Miss do TIDE. Os outros nao
    achados foram reivindicados por um erro Cls ou Loc (o 'usable' do TIDE); se
    os dois reivindicam o mesmo objeto, conta como classe errada.
    """
    nao_achados = {t["_id"] for v in run.false_negatives.values() for t in v}
    sem_caixa = {e.gt["_id"] for e in run.error_dict[MissedError]}
    classe_errada = {e.gt["_id"] for e in run.error_dict[ClassError] if e.match is not None}
    caixa_ruim = {e.gt["_id"] for e in run.error_dict[BoxError] if e.match is not None} - classe_errada
    if classe_errada | caixa_ruim | sem_caixa != nao_achados or sem_caixa & (classe_errada | caixa_ruim):
        raise SystemExit("o destino dos objetos nao fecha com os falsos negativos do TIDE")

    def destino(i: int) -> str:
        return ("sem_caixa" if i in sem_caixa else "classe_errada" if i in classe_errada
                else "caixa_ruim" if i in caixa_ruim else "achado")

    return [(a["image"], faixa(a["bbox"]), destino(a["_id"])) for a in run.gt.annotations if not a["ignore"]]


def resumo_por_faixa(objetos: list[tuple[int, str, str]]) -> list[dict]:
    """Fracao de cada destino, em todos os objetos e por faixa de tamanho."""
    linhas = []
    for f in ("todos", *FAIXAS):
        conta = Counter(d for _, fx, d in objetos if f == "todos" or fx == f)
        n = sum(conta.values())
        linhas.append({"faixa": f, "n_objetos": n,
                       **{k: conta[k] / n if n else None for k in ("achado", "classe_errada", "caixa_ruim", "sem_caixa")}})
    return linhas


def decompor(gt, dt, ids: list[int]) -> tuple[dict, list[dict], list[tuple[int, str, str]]]:
    run, verdade = rodar_tide(gt, dt, ids)
    dap = {t.short_name: v for t, v in run.fix_main_errors().items()}
    especial = {t.short_name: v for t, v in run.fix_special_errors().items()}
    contagem = {t.short_name: n for t, n in run.count_errors().items()}
    nome = verdade.classes
    trocas = Counter(f"{nome[e.gt['class']]} como {nome[e.pred['class']]}"
                     for e in run.error_dict[ClassError] if e.match is not None)

    linha = {"n_imagens": len(ids), "n_verdade": sum(1 for a in verdade.annotations if not a["ignore"]),
             "n_predicoes": sum(len(dt.imgToAnns[i]) for i in ids), "AP50_tide": run.ap / 100}
    linha.update({f"dAP_{k}": v / 100 for k, v in {**dap, **especial}.items()})
    linha.update({f"n_{k}": v for k, v in contagem.items()})
    linha["trocas_so_com_classe_errada"] = "; ".join(f"{k} {v}" for k, v in trocas.most_common(5))

    destinos = [{"limiar_score": "todas", **d} for d in resumo_por_faixa(destino_de_cada_objeto(run))]
    run_03, _ = rodar_tide(gt, dt, ids, LIMIAR_DESCARTE)
    objetos_03 = destino_de_cada_objeto(run_03)
    destinos += [{"limiar_score": LIMIAR_DESCARTE, **d} for d in resumo_por_faixa(objetos_03)]
    return linha, destinos, objetos_03


def onde_caem(pasta: Path, doc: dict) -> list[tuple[int, str, str]]:
    """(imagem, classe COCO, lugar) de cada caixa com score >= LIMIAR_DESCARTE, de qualquer classe.

    O lugar e' contra a verdade inteira, com traffic sign e rider: sobre_objeto
    (IoU >= 0,5 com alguma caixa), fundo (IoU < 0,1 com todas) ou parcial.
    """
    verdade = {}
    for a in doc["annotations"]:
        verdade.setdefault(a["image_id"], []).append(a["bbox"])
    saida = []
    for d in json.loads((pasta / "predictions.json").read_text(encoding="utf-8")):
        if d["score"] < LIMIAR_DESCARTE:
            continue
        caixas = verdade.get(d["image_id"], [])
        iou = max(mask_utils.iou([d["bbox"]], caixas, [0] * len(caixas))[0]) if caixas else 0.0
        lugar = "sobre_objeto" if iou >= IOU_POSITIVO else "fundo" if iou < IOU_FUNDO else "parcial"
        saida.append((d["image_id"], NOMES_COCO[d["category_id"]], lugar))
    return saida


def sem_equivalente(lugares: list[tuple[int, str, str]], regras: dict, ids: list[int]) -> dict:
    """Onde caem, no recorte, as caixas de classe sem equivalente: objeto, fundo ou entre os dois."""
    conjunto = set(ids)
    caixas = [(classe, lugar) for i, classe, lugar in lugares if i in conjunto and classe not in regras["para"]]
    lugar = Counter(l for _, l in caixas)
    classes_no_fundo = Counter(c for c, l in caixas if l == "fundo")
    return {"n_sem_equivalente": len(caixas), **{k: lugar[k] for k in ("sobre_objeto", "parcial", "fundo")},
            "classes_no_fundo": "; ".join(f"{k} {v}" for k, v in classes_no_fundo.most_common(5))}


def por_imagem(objetos_03: list[tuple[int, str, str]], lugares: list[tuple[int, str, str]], regras: dict,
               ids: list[int]) -> dict[int, Counter]:
    """Erros de cada imagem, com score >= LIMIAR_DESCARTE: objetos por destino e tamanho, e caixas no fundo."""
    conta = {i: Counter() for i in ids}
    for i, f, d in objetos_03:
        tamanho = "pequeno" if f == "pequeno" else "medio_grande"
        conta[i][f"n_{tamanho}"] += 1
        conta[i][f"{d}_{tamanho}"] += 1
    for i, classe, lugar in lugares:
        if i in conta and lugar == "fundo":
            conta[i]["caixas_no_fundo"] += 1
            conta[i]["caixas_no_fundo_sem_equivalente"] += classe not in regras["para"]
    return conta


def avaliar_run(pasta: Path, rotulos: dict, conjunto: str | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    """Erros do TIDE, destino dos objetos e conta por imagem de uma run.

    Run sem score por caixa (LocateAnything, metrics.json com mAP nulo) nao
    tem AP: as linhas do TIDE saem vazias e ficam o destino e a conta.
    """
    manifest = json.loads((pasta / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((pasta / "metrics.json").read_text(encoding="utf-8"))
    sem_score = "mAP" in metrics and metrics["mAP"] is None
    imagem, gt, dt, _ = carregar(pasta, manifest, conjunto)
    b, regras = base_da_run(manifest)
    lugares = onde_caem(pasta, json.loads(b["verdade"].read_text(encoding="utf-8")))

    ids = {g: sorted(i for i, l in imagem.items() if l["grupo"] == g) for g in ("chuva", "controle")}
    por_estrato = estratos(rotulos, ids["chuva"])
    recortes = {"grupo=chuva": ids["chuva"], "grupo=controle": ids["controle"]}
    recortes.update({e: [ids["chuva"][n] for n in por_estrato[e]] for e in ESTRATOS})

    linhas, destinos, imagens = [], [], []
    run = {"run_id": manifest["run_id"], "detector": manifest["detector"],
           "preprocessamento": manifest["preprocessamento"]}
    for nome, r in recortes.items():
        chave = {**run, "recorte": nome}
        linha, destino, objetos_03 = decompor(gt, dt, r)
        linha = {**chave, **linha}
        if nome in metrics["recortes"] and not conjunto:  # no conjunto da run, o AP50 bate com o metrics.json
            linha["mAP_50_metrics"] = metrics["recortes"][nome]["mAP_50"]
            if abs(linha["AP50_tide"] - linha["mAP_50_metrics"]) > TOLERANCIA_AP50:
                raise SystemExit(f"{manifest['run_id']} {nome}: AP50 do TIDE {linha['AP50_tide']:.4f} contra "
                                 f"mAP_50 {linha['mAP_50_metrics']:.4f} do metrics.json")
        linha.update(sem_equivalente(lugares, regras, r))
        if not sem_score:
            linhas.append(linha)
        destinos += [{**chave, **d} for d in destino]
        if nome.startswith("grupo="):  # os estratos sao subconjuntos da chuva: cada imagem uma vez so
            for i, conta in por_imagem(objetos_03, lugares, regras, r).items():
                l = imagem[i]
                r_i = rotulos.get(i)
                estrato = ("controle" if l["grupo"] == "controle" else "sem_anotacao" if r_i is None
                           else "descartada" if r_i["descartar"] else estrato_exclusivo(r_i))
                imagens.append({**run, "image_id": i, "file_name": l["file_name"], "grupo": l["grupo"],
                                "estrato": estrato, "timeofday": l["timeofday"],
                                **{k: conta[k] for k in COLUNAS_IMAGEM}})
    return linhas, destinos, imagens


def gravar(linhas: list[dict], arquivo: Path) -> None:
    colunas = list(dict.fromkeys(k for l in linhas for k in l))
    with open(arquivo, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in l.items()} for l in linhas)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path, help="pastas resultados/runs/<run_id>")
    p.add_argument("--anotador", default="arthur")
    p.add_argument("--processos", type=int, default=3, help="runs ao mesmo tempo; cada uma ocupa uns GB de memoria")
    p.add_argument("--conjunto", default=None,
                   help="recorte congelado do conjunto das runs, em resultados/conjuntos/")
    args = p.parse_args()

    manifests = [json.loads((r / "manifest.json").read_text(encoding="utf-8")) for r in args.runs]
    conferir_familia(manifests)
    arquivo = ANOTACAO / f"{args.anotador}.csv"
    rotulos = ler_rotulos(arquivo)

    n = len(args.runs)
    with ProcessPoolExecutor(max_workers=args.processos) as ex:
        resultados = list(ex.map(avaliar_run, args.runs, [rotulos] * n, [args.conjunto] * n))
    linhas = [l for res, _, _ in resultados for l in res]
    destinos = [d for _, res, _ in resultados for d in res]
    imagens = [i for _, _, res in resultados for i in res]

    subconjunto = args.conjunto or manifests[0]["subconjunto"]
    saida = tabela("erros_tide.csv", subconjunto, familia(manifests[0]))
    if linhas:  # run sem score (LocateAnything) nao tem AP do TIDE
        gravar(linhas, saida)
    gravar(destinos, saida.with_name("destino_objetos.csv"))
    gravar(imagens, saida.with_name("erros_por_imagem.csv"))
    origem = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve().relative_to(REPO)).replace("\\", "/"),
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": bool(git("status", "--porcelain", *map(str, CODIGO_RUN))),
        "tidecv": "1.0.1",
        "iou_positivo": IOU_POSITIVO, "iou_fundo": IOU_FUNDO,
        "runs": [m["run_id"] for m in manifests],
        "conjunto": subconjunto,
        "anotacao": arquivo.name,
        "saidas": [*([saida.name] if linhas else []), "destino_objetos.csv", "erros_por_imagem.csv"],
        "unidades": "AP50, dAP e fracoes de 0 a 1, como o metrics.json; n_* sao contagens de erro do TIDE, "
                    "com todas as predicoes da run; sem_equivalente so com score >= "
                    f"{LIMIAR_DESCARTE}; destino_objetos com todas as predicoes e com score >= {LIMIAR_DESCARTE}; "
                    f"erros_por_imagem em contagens, so com score >= {LIMIAR_DESCARTE}",
    }
    saida.with_suffix(".json").write_text(json.dumps(origem, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{saida.relative_to(REPO)}, destino_objetos.csv e erros_por_imagem.csv: "
          + ("recorte de outro conjunto, sem conferencia contra o metrics.json" if args.conjunto
             else "AP50 do TIDE conferido contra o metrics.json"))
    print("x 100 | recorte | n | AP50 | dAP Cls Loc Both Dupe Bkg Miss")
    for l in linhas:
        print(f"{l['detector']:12} {l['preprocessamento']:7} {l['recorte']:15} {l['n_imagens']:5} "
              f"{100 * l['AP50_tide']:6.2f} | " + " ".join(f"{100 * l[f'dAP_{t.short_name}']:5.2f}" for t in TIPOS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
