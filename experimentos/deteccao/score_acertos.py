"""A3b: o score das caixas que acertam, chuva contra controle.

Se a chuva baixa o score de caixas que continuam certas, a explicacao "a forma
da medida" para o mAP nulo ganha apoio direto. Caixa que acerta: IoU >= 0,5
com um objeto da mesma classe, no casamento do COCO (um casamento so, todas as
caixas gravadas, sem corte de score; 100 por imagem e classe, como o
pycocotools; caixa sobre a regiao ignorada, o rider, nao conta). A faixa e' a do
objeto que a caixa acerta (pequeno: area < 32x32 px).

Medidas: media e mediana do score, na chuva e no controle, e a diferenca, com
o bootstrap do comparar_precisao.py (grupo: imagens reamostradas nas celulas
scene x timeofday; estrato: o controle sorteado com a mesma composicao, valor =
media dos sorteios), e p bicaudal. Faixas: todos e medio_grande. Grupo e
quatro estratos. O LocateAnything nao tem score e fica de fora.

Conferencia: o numero de caixas certas com score >= 0,3 bate com os acertos do
precisao_chuva_controle.csv, nos dois grupos.

    python experimentos/deteccao/score_acertos.py <run_id> [<run_id> ...]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import tabela  # noqa: E402
from deteccao.bootstrap import ic95, p_bootstrap  # noqa: E402
from deteccao.comparar_destino import ESTRATOS, ler  # noqa: E402
from deteccao.comparar_precisao import bootstrap, casar, faixa  # noqa: E402
from deteccao.analises_comum import CONJUNTO, LIMIAR, REAMOSTRAS, cabecalho, gravar, preparar  # noqa: E402

FAIXAS = ("todos", "medio_grande")
MEDIDAS = ("media", "mediana")
COLUNAS = ["run_id", "detector", "preprocessamento", "recorte", "n_imagens_chuva", "faixa", "medida",
           "n_acertos_chuva", "n_acertos_controle", "chuva", "chuva_ic95_inf", "chuva_ic95_sup", "controle",
           "controle_ic95_inf", "controle_ic95_sup", "diferenca", "diferenca_ic95_inf", "diferenca_ic95_sup",
           "p_bootstrap"]


def scores_dos_acertos(r: dict) -> dict:
    """lado -> faixa -> lista, uma entrada por imagem (na ordem de ids[lado]), com os scores das caixas certas."""
    gt, ids = r["gt"], r["ids"]
    area_gt = {a["id"]: a["bbox"][2] * a["bbox"][3] for a in gt.dataset["annotations"]}
    todos = ids["chuva"] + ids["controle"]
    e = casar(gt, r["dt"], todos)
    n_chuva = len(ids["chuva"])
    saida = {g: {f: [[] for _ in ids[g]] for f in FAIXAS} for g in ("chuva", "controle")}
    posicao = {i: n for n, i in enumerate(todos)}
    for x in e.evalImgs:
        if x is None:
            continue
        n = posicao[x["image_id"]]
        g, n = ("chuva", n) if n < n_chuva else ("controle", n - n_chuva)
        for s, gid, ign in zip(x["dtScores"], x["dtMatches"][0], x["dtIgnore"][0]):
            if ign or not gid:
                continue
            saida[g]["todos"][n].append(s)
            if faixa(area_gt[int(gid)]) == "medio_grande":
                saida[g]["medio_grande"][n].append(s)
    return {g: {f: [np.array(a, dtype=float) for a in por_imagem] for f, por_imagem in por_faixa.items()}
            for g, por_faixa in saida.items()}


def resumo(por_imagem: list, pos: np.ndarray) -> dict:
    x = np.concatenate([por_imagem[i] for i in pos]) if len(pos) else np.array([])
    return {"media": float(x.mean()) if len(x) else np.nan, "mediana": float(np.median(x)) if len(x) else np.nan,
            "n": len(x)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run_id de resultados/runs/")
    p.add_argument("--conjunto", default=CONJUNTO)
    p.add_argument("--reamostras", type=int, default=REAMOSTRAS)
    args = p.parse_args()

    for run_id in args.runs:
        r = preparar(run_id, args.conjunto)
        if not r["com_score"]:
            print(f"{run_id}: sem score, nao se aplica (LocateAnything)")
            continue
        ids = r["ids"]
        sc = scores_dos_acertos(r)

        # conferencia: caixas certas com score >= 0,3 = acertos do precisao_chuva_controle.csv
        antigo = tabela("precisao_chuva_controle.csv", r["conjunto"], r["familia"])
        for a in ler(antigo):
            if a["run_id"] == run_id and a["recorte"] == "grupo" and a["faixa"] == "todos" and a["medida"] == "precisao":
                for g in ("chuva", "controle"):
                    aqui = sum(int((x >= LIMIAR).sum()) for x in sc[g]["todos"])
                    if aqui != int(a[f"acertos_{g}"]):
                        raise SystemExit(f"{run_id} {g}: {aqui} caixas certas com score >= {LIMIAR}, "
                                         f"{a[f'acertos_{g}']} no {antigo.name}")
        print(f"{run_id}: caixas certas com score >= {LIMIAR} batem com os acertos do {antigo.name}", flush=True)

        def estatistica(recorte, lado, pos, sc=sc):
            return {f: resumo(sc[lado][f], pos) for f in FAIXAS}

        boot, por_estrato, _ = bootstrap(run_id, ids, r["estrato"], r["imagem"], args.reamostras, estatistica)
        linhas = []
        todas = {g: np.arange(len(ids[g])) for g in ("chuva", "controle")}
        for recorte in ("grupo", *ESTRATOS):
            pos = todas["chuva"] if recorte == "grupo" else por_estrato[recorte]
            for f in FAIXAS:
                orig = resumo(sc["chuva"][f], pos)
                orig_k = resumo(sc["controle"][f], todas["controle"])
                for medida in MEDIDAS:
                    c = np.array([b[f][medida] for b in boot[recorte, "chuva"]])
                    k = np.array([b[f][medida] for b in boot[recorte, "controle"]])
                    controle = orig_k[medida] if recorte == "grupo" else float(np.nanmean(k))
                    linhas.append({**cabecalho(r), "recorte": recorte, "n_imagens_chuva": len(pos), "faixa": f,
                                   "medida": medida, "n_acertos_chuva": orig["n"],
                                   "n_acertos_controle": orig_k["n"] if recorte == "grupo" else "",
                                   "chuva": orig[medida], "chuva_ic95": ic95(c), "controle": controle,
                                   "controle_ic95": ic95(k), "diferenca": orig[medida] - controle,
                                   "diferenca_ic95": ic95(c - k), "p_bootstrap": p_bootstrap(c - k)})
        saida = gravar("score_acertos.csv", r, linhas, COLUNAS, {
            "script": "experimentos/deteccao/score_acertos.py", "reamostras": args.reamostras,
            "caixa_certa": "IoU >= 0,5 e classe certa, casamento do COCO, todas as caixas gravadas (sem corte), "
                           "rider como regiao ignorada; faixa pelo objeto acertado",
            "reamostragem": "a do comparar_precisao.py",
            "p_bootstrap": "2 x min(fracao das reamostras <= 0, fracao >= 0)",
            "unidades": "score de 0 a 1; n_acertos em caixas",
        }, {run_id: {"conferencia": f"caixas certas com score >= {LIMIAR} batem com {antigo.name}"}})
        print(saida)
        for l in linhas:
            if l["recorte"] == "grupo" and l["faixa"] == "todos":
                print(f"  grupo {l['medida']:7} chuva {l['chuva']:.4f} controle {l['controle']:.4f} "
                      f"dif {l['diferenca']:+.4f} [{l['diferenca_ic95'][0]:+.4f}; {l['diferenca_ic95'][1]:+.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
