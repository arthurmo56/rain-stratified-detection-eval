"""Precisao, cobertura e F1 no ponto de operacao, chuva contra controle, com bootstrap.

A fracao de objetos achados (comparar_destino.py) e' so a cobertura. Este script
conta tambem as caixas. No COCOeval do pycocotools, com IoU 0,5 e as regras de
classe do avaliar.py, separa em cada imagem as caixas que acertam um objeto, as
caixas validas e os objetos, por faixa de tamanho. Detectores entram com
score >= 0,3; o LocateAnything, com score 1 em toda caixa, entra inteiro.

- precisao = acertos / caixas; cobertura = acertos / objetos;
  F1 = 2 x acertos / (caixas + objetos).
- Faixas pela regra do COCO: o objeto da' a faixa da caixa que o acha, a caixa
  que nao acha nada entra pela propria area, e caixa sobre regiao ignorada
  (rider) nao conta.
- Bootstrap igual ao do comparar_destino.py: no grupo, imagens reamostradas
  dentro de cada celula scene x timeofday; no estrato, o controle e' sorteado
  com a mesma composicao e o valor dele e' a media dos sorteios.

A cobertura original tem de bater com o destino_objetos.csv, que sai do TIDE
com o mesmo corte. Nao roda detector.

    python experimentos/deteccao/comparar_precisao.py resultados/tabelas/pareado_3para1_sem_descarte/erros_por_imagem.csv
"""

import argparse
import csv
import io
import json
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CODIGO_RUN, REPO, SEED, run, tabela  # noqa: E402
from deteccao.avaliar import LIMIAR_DESCARTE, carregar, conferir_familia, familia, git  # noqa: E402
from deteccao.bootstrap import celulas, p_bootstrap, reamostrar  # noqa: E402
from deteccao.comparar_destino import ESTRATOS, GRUPOS, REAMOSTRAGEM, ler  # noqa: E402

IOU = 0.5
FAIXAS = ("todos", "pequeno", "medio_grande")
PEQUENO = 32 ** 2  # area < 32x32 e' pequeno, como no decompor_erros.py
TOLERANCIA, TOLERANCIA_EMPATE = 5e-5, 5e-4
MEDIDAS = ("precisao", "cobertura", "f1")
CHAVES = ("acertos", "caixas", "objetos")
COLUNAS = ["run_id", "detector", "preprocessamento", "recorte", "n_imagens_chuva", "faixa", "medida",
           *[f"{k}_{g}" for g in GRUPOS for k in CHAVES], "chuva", "chuva_ic95_inf", "chuva_ic95_sup",
           "controle", "controle_ic95_inf", "controle_ic95_sup", "diferenca", "diferenca_ic95_inf",
           "diferenca_ic95_sup"]
UNIDADES = "precisao, cobertura e F1 em fracao de 0 a 1; acertos, caixas e objetos em contagem"


def faixa(area: float) -> str:
    return "pequeno" if area < PEQUENO else "medio_grande"


def casar(gt, dt, ids: list[int], iou: float = IOU) -> COCOeval:
    """COCOeval com um limiar de IoU (0,5 por padrao, ou 0,7), uma faixa de area e 100 caixas
    por imagem e classe, so o evaluate.

    Um casamento so, com todos os objetos, como o TIDE do decompor_erros.py;
    `e.evalImgs` guarda, por imagem e classe, as caixas e o objeto de cada uma.
    """
    e = COCOeval(gt, dt, "bbox")
    e.params.imgIds = ids
    e.params.iouThrs = np.array([iou])
    e.params.areaRng = [[0, 1e10]]
    e.params.areaRngLbl = ["todos"]
    e.params.maxDets = [100]
    with redirect_stdout(io.StringIO()):
        e.evaluate()
    return e


def contar(gt, dt, ids: list[int], iou: float = IOU) -> dict:
    """Acertos, caixas validas e objetos de cada imagem, na ordem de `ids`, por (chave, faixa).

    Um casamento so, com todos os objetos, como o TIDE do decompor_erros.py; a
    faixa vem depois. O COCOeval por faixa refaria o casamento dentro de cada
    faixa, e a cobertura nao bateria com o destino_objetos.csv.
    """
    area_gt = {a["id"]: a["bbox"][2] * a["bbox"][3] for a in gt.dataset["annotations"]}
    area_dt = {d["id"]: d["bbox"][2] * d["bbox"][3] for d in dt.dataset["annotations"]}
    e = casar(gt, dt, ids, iou)
    pos = {i: n for n, i in enumerate(ids)}
    c = {(k, f): np.zeros(len(ids), dtype=np.int64) for k in CHAVES for f in FAIXAS}
    for r in e.evalImgs:
        if r is None:
            continue
        n = pos[r["image_id"]]
        for d_id, gid, ignorada in zip(r["dtIds"], r["dtMatches"][0], r["dtIgnore"][0]):
            if ignorada:  # caixa sobre regiao ignorada (rider)
                continue
            gid = int(gid)
            for f in ("todos", faixa(area_gt[gid] if gid else area_dt[d_id])):
                c["caixas", f][n] += 1
                c["acertos", f][n] += gid > 0
        for gid, ignorado in zip(r["gtIds"], r["gtIgnore"]):
            if not ignorado:
                for f in ("todos", faixa(area_gt[gid])):
                    c["objetos", f][n] += 1
    return c


def somas(c: dict, pos: np.ndarray) -> dict:
    return {k: int(v[pos].sum()) for k, v in c.items()}


def medir(s: dict) -> dict:
    """(medida, faixa) -> valor; nan quando nao ha denominador."""
    m = {}
    for f in FAIXAS:
        a, cx, ob = s["acertos", f], s["caixas", f], s["objetos", f]
        m["precisao", f] = a / cx if cx else np.nan
        m["cobertura", f] = a / ob if ob else np.nan
        m["f1", f] = 2 * a / (cx + ob) if cx + ob else np.nan
    return m


def ic95(x) -> tuple[float, float]:
    inf, sup = np.nanpercentile(np.asarray(x, dtype=float), [2.5, 97.5])
    return float(inf), float(sup)


def bootstrap(run_id: str, ids: dict, estrato: dict, imagem: dict, reamostras: int, estatistica) -> tuple:
    """Reamostragem do comparar_destino.comparar_run, com a estatistica que o chamador der.

    `estatistica(recorte, lado, pos)` recebe o recorte ("grupo" ou o estrato),
    o lado ("chuva" ou "controle") e as posicoes sorteadas (em `ids[lado]`), e
    devolve o que for medir. Devolve (boot, por_estrato, por_celula), com
    boot[recorte, lado] = lista de uma estatistica por reamostra. A ordem dos
    sorteios e' a do comparar_destino.py: com a mesma semente, as mesmas imagens.
    """
    rng = np.random.default_rng(SEED)
    por_celula = {g: celulas(imagem, ids[g]) for g in GRUPOS}
    por_estrato = {e: np.array([n for n, i in enumerate(ids["chuva"]) if estrato[i] == e]) for e in ESTRATOS}
    celulas_estrato = {e: {c: pos[v] for c, v in celulas(imagem, [ids["chuva"][n] for n in pos]).items()}
                       for e, pos in por_estrato.items()}
    for e, cel in celulas_estrato.items():
        for c, v in cel.items():
            if len(por_celula["controle"].get(c, ())) < len(v):
                raise SystemExit(f"{run_id} {e}: o controle tem menos imagens que a chuva na celula {c}")

    boot = defaultdict(list)
    for _ in range(reamostras):
        for g in GRUPOS:
            boot["grupo", g].append(estatistica("grupo", g, np.concatenate(list(
                reamostrar(por_celula[g], rng).values()))))
    for _ in range(reamostras):
        for e, cel in celulas_estrato.items():
            pos = np.concatenate(list(reamostrar(cel, rng).values()))
            sorteio = np.concatenate([rng.choice(por_celula["controle"][c], size=len(v), replace=True)
                                      for c, v in cel.items()])
            boot[e, "chuva"].append(estatistica(e, "chuva", pos))
            boot[e, "controle"].append(estatistica(e, "controle", sorteio))
    return boot, por_estrato, por_celula


def comparar_run(run_id: str, cont: dict, ids: dict, estrato: dict, imagem: dict, reamostras: int,
                 com_p: bool = False) -> list[dict]:
    """Mesma reamostragem do comparar_destino.comparar_run, com as medidas de medir().

    Com `com_p`, cada linha traz tambem o p bicaudal do bootstrap da diferenca. O resto nao muda.
    """
    boot, por_estrato, _ = bootstrap(run_id, ids, estrato, imagem, reamostras,
                                     lambda recorte, lado, pos: medir(somas(cont[lado], pos)))

    linhas = []
    controle_inteiro = somas(cont["controle"], np.arange(len(ids["controle"])))
    for recorte in ("grupo", *ESTRATOS):
        pos = np.arange(len(ids["chuva"])) if recorte == "grupo" else por_estrato[recorte]
        original = somas(cont["chuva"], pos)
        m_chuva = medir(original)
        m_controle = medir(controle_inteiro)
        for f in FAIXAS:
            for medida in MEDIDAS:
                c = np.array([b[medida, f] for b in boot[recorte, "chuva"]])
                k = np.array([b[medida, f] for b in boot[recorte, "controle"]])
                chuva = m_chuva[medida, f]
                controle = m_controle[medida, f] if recorte == "grupo" else float(np.nanmean(k))
                linhas.append({
                    "run_id": run_id, "recorte": recorte, "n_imagens_chuva": len(pos), "faixa": f,
                    "medida": medida,
                    **{f"{x}_chuva": original[x, f] for x in CHAVES},
                    **{f"{x}_controle": controle_inteiro[x, f] if recorte == "grupo" else "" for x in CHAVES},
                    "chuva": chuva, "chuva_ic95": ic95(c), "controle": controle, "controle_ic95": ic95(k),
                    "diferenca": chuva - controle, "diferenca_ic95": ic95(c - k),
                    **({"p_bootstrap": p_bootstrap(c - k)} if com_p else {}),
                })
    return linhas


def conferir(linhas: list[dict], destino_objetos: list[dict], com_empate: set[str]) -> None:
    """A cobertura original tem de bater com a fracao de achados do destino_objetos.csv (TIDE, score >= 0,3).

    Run com todas as caixas empatadas no score (LocateAnything, score 1) tem
    tolerancia maior: no empate, o casamento guloso do TIDE e o do COCOeval
    podem escolher caixas diferentes.
    """
    esperado = {(l["run_id"], l["recorte"], l["faixa"]): l for l in destino_objetos
                if l["limiar_score"] == str(LIMIAR_DESCARTE)}
    for l in linhas:
        if l["medida"] != "cobertura" or l["faixa"] == "medio_grande":  # o destino_objetos separa medio e grande
            continue
        for g in (GRUPOS if l["recorte"] == "grupo" else ("chuva",)):
            recorte = f"grupo={g}" if l["recorte"] == "grupo" else l["recorte"]
            e = esperado[l["run_id"], recorte, l["faixa"]]
            tolerancia = TOLERANCIA_EMPATE if l["run_id"] in com_empate else TOLERANCIA
            if int(e["n_objetos"]) != l[f"objetos_{g}"] or abs(float(e["achado"]) - l[g]) > tolerancia:
                raise SystemExit(f"{l['run_id']} {recorte} {l['faixa']}: cobertura {l[g]:.4f} de "
                                 f"{l[f'objetos_{g}']} objetos aqui, achado {e['achado']} de "
                                 f"{e['n_objetos']} no destino_objetos.csv")


def gravar(linhas: list[dict], saida: Path) -> None:
    with open(saida, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS)
        w.writeheader()
        for l in linhas:
            linha = {k: v for k, v in l.items() if not k.endswith("_ic95")}
            for k in ("chuva", "controle", "diferenca"):
                linha[f"{k}_ic95_inf"], linha[f"{k}_ic95_sup"] = l[f"{k}_ic95"]
            w.writerow({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                        for k, v in linha.items()})


def imprimir(linhas: list[dict]) -> None:
    """Grupo inteiro; * marca diferenca com intervalo fora do zero."""
    for l in linhas:
        if l["recorte"] != "grupo":
            continue
        inf, sup = (100 * x for x in l["diferenca_ic95"])
        marca = "*" if inf > 0 or sup < 0 else " "
        print(f"{l['detector']:14} {l['preprocessamento']:7} {l['faixa']:12} {l['medida']:9} "
              f"chuva {100 * l['chuva']:5.1f}  controle {100 * l['controle']:5.1f}  "
              f"dif {100 * l['diferenca']:+5.1f} [{inf:+5.1f}; {sup:+5.1f}] {marca}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("erros_por_imagem", type=Path, help="tabela do decompor_erros.py, que lista as runs e os estratos")
    p.add_argument("--reamostras", type=int, default=1000)
    args = p.parse_args()

    origem_erros = json.loads(args.erros_por_imagem.with_name("erros_tide.json").read_text(encoding="utf-8"))
    manifests = [json.loads((run(r) / "manifest.json").read_text(encoding="utf-8")) for r in origem_erros["runs"]]
    conferir_familia(manifests)
    subconjunto = origem_erros.get("conjunto", manifests[0]["subconjunto"])
    recorte_do_conjunto = subconjunto if subconjunto != manifests[0]["subconjunto"] else None
    estrato = {int(l["image_id"]): l["estrato"] for l in ler(args.erros_por_imagem)}

    linhas, com_empate = [], set()
    for m in manifests:
        imagem, gt, dt, _ = carregar(run(m["run_id"]), m, recorte_do_conjunto)
        if set(imagem) != set(estrato):
            raise SystemExit(f"{m['run_id']}: as imagens nao batem com as do erros_por_imagem.csv")
        no_corte = [dict(d) for d in dt.dataset["annotations"] if d["score"] >= LIMIAR_DESCARTE]
        if len({d["score"] for d in no_corte}) == 1:
            com_empate.add(m["run_id"])
        with redirect_stdout(io.StringIO()):
            dt = gt.loadRes(no_corte)
        ids = {g: sorted(i for i, l in imagem.items() if l["grupo"] == g) for g in GRUPOS}
        todos = ids["chuva"] + ids["controle"]
        c = contar(gt, dt, todos)
        cont = {"chuva": {k: v[: len(ids["chuva"])] for k, v in c.items()},
                "controle": {k: v[len(ids["chuva"]):] for k, v in c.items()}}
        for l in comparar_run(m["run_id"], cont, ids, estrato, imagem, args.reamostras):
            linhas.append({"detector": m["detector"], "preprocessamento": m["preprocessamento"], **l})
        print(f"{m['run_id']}: {len(no_corte)} caixas no corte, contadas", flush=True)
    conferir(linhas, ler(args.erros_por_imagem.with_name("destino_objetos.csv")), com_empate)

    saida = tabela("precisao_chuva_controle.csv", subconjunto, familia(manifests[0]))
    gravar(linhas, saida)
    origem = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve().relative_to(REPO)).replace("\\", "/"),
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": bool(git("status", "--porcelain", *map(str, CODIGO_RUN))),
        "entrada": str(args.erros_por_imagem.resolve().relative_to(REPO)).replace("\\", "/"),
        "runs": [m["run_id"] for m in manifests],
        "subconjunto": subconjunto,
        "limiar_score": LIMIAR_DESCARTE,
        "iou": IOU,
        "faixas": "pequeno: area < 32x32 px; a caixa que acerta herda a faixa do objeto, a que erra fica com a propria area",
        "tolerancia_conferencia": {"padrao": TOLERANCIA, "runs_com_score_empatado": TOLERANCIA_EMPATE,
                                   "runs_com_score_empatado_lista": sorted(com_empate)},
        "reamostras": args.reamostras,
        "semente": SEED,
        "reamostragem": REAMOSTRAGEM,
        "unidades": UNIDADES,
    }
    saida.with_suffix(".json").write_text(json.dumps(origem, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    imprimir(linhas)
    print(saida.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
