"""A3c: cobertura, chuva menos controle, em funcao do corte de score.

Cobertura = objetos achados / objetos, com IoU 0,5 e classe certa.
Cortes de 0,05 a 0,90, de 0,05 em 0,05, no grupo inteiro, faixas todos e
medio_grande, com o bootstrap do comparar_precisao.py (mesmos sorteios de
imagens do grupo) e p bicaudal.

O casamento guloso por score nao muda com o corte: as caixas acima dele casam
do mesmo jeito com ou sem as de baixo. Entao o casamento e' feito uma vez, com
todas as caixas gravadas, e o objeto conta como achado no corte c se a caixa
que o acha tem score >= c. A conferencia mostra que isso da' o mesmo que casar
de novo: em c = 0,3 os achados batem com o precisao_chuva_controle.csv, e o
intervalo tambem. O LocateAnything nao tem score e fica de fora.

    python experimentos/deteccao/cobertura_por_corte.py <run_id> [<run_id> ...]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import tabela  # noqa: E402
from deteccao.bootstrap import ic95, p_bootstrap  # noqa: E402
from deteccao.comparar_precisao import bootstrap, casar, faixa  # noqa: E402
from deteccao.analises_comum import CONJUNTO, LIMIAR, REAMOSTRAS, cabecalho, conferir_contra, gravar, preparar  # noqa: E402

CORTES = np.array([round(0.05 * k, 2) for k in range(1, 19)])  # 0,05 a 0,90
FAIXAS = ("todos", "medio_grande")
COLUNAS = ["run_id", "detector", "preprocessamento", "corte", "recorte", "n_imagens_chuva", "faixa", "medida",
           "acertos_chuva", "objetos_chuva", "acertos_controle", "objetos_controle", "chuva", "chuva_ic95_inf",
           "chuva_ic95_sup", "controle", "controle_ic95_inf", "controle_ic95_sup", "diferenca",
           "diferenca_ic95_inf", "diferenca_ic95_sup", "p_bootstrap"]


def achados_por_corte(r: dict) -> tuple[dict, dict]:
    """(achados, objetos): achados[lado][faixa] = [corte, imagem]; objetos[lado][faixa] = [imagem]."""
    gt, ids = r["gt"], r["ids"]
    area_gt = {a["id"]: a["bbox"][2] * a["bbox"][3] for a in gt.dataset["annotations"]}
    todos = ids["chuva"] + ids["controle"]
    e = casar(gt, r["dt"], todos)
    n_chuva = len(ids["chuva"])
    achados = {g: {f: np.zeros((len(CORTES), len(ids[g])), dtype=np.int64) for f in FAIXAS} for g in ids}
    objetos = {g: {f: np.zeros(len(ids[g]), dtype=np.int64) for f in FAIXAS} for g in ids}
    posicao = {i: n for n, i in enumerate(todos)}
    for x in e.evalImgs:
        if x is None:
            continue
        n = posicao[x["image_id"]]
        g, n = ("chuva", n) if n < n_chuva else ("controle", n - n_chuva)
        for s, gid, ign in zip(x["dtScores"], x["dtMatches"][0], x["dtIgnore"][0]):
            if ign or not gid:
                continue
            k = int(np.searchsorted(CORTES, s, side="right"))  # cortes <= score
            for f in ("todos", faixa(area_gt[int(gid)])):
                if f in FAIXAS:
                    achados[g][f][:k, n] += 1
        for gid, ign in zip(x["gtIds"], x["gtIgnore"]):
            if not ign:
                for f in ("todos", faixa(area_gt[gid])):
                    if f in FAIXAS:
                        objetos[g][f][n] += 1
    return achados, objetos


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
        achados, objetos = achados_por_corte(r)

        def estatistica(recorte, lado, pos, achados=achados, objetos=objetos):
            if recorte != "grupo":  # so o grupo inteiro (a reamostragem dos estratos nao e' usada aqui)
                return None
            return {f: achados[lado][f][:, pos].sum(axis=1) / objetos[lado][f][pos].sum() for f in FAIXAS}

        boot, _, _ = bootstrap(run_id, ids, r["estrato"], r["imagem"], args.reamostras, estatistica)
        linhas = []
        for k, corte in enumerate(CORTES):
            for f in FAIXAS:
                a_c, o_c = int(achados["chuva"][f][k].sum()), int(objetos["chuva"][f].sum())
                a_k, o_k = int(achados["controle"][f][k].sum()), int(objetos["controle"][f].sum())
                c = np.array([b[f][k] for b in boot["grupo", "chuva"]])
                kk = np.array([b[f][k] for b in boot["grupo", "controle"]])
                linhas.append({**cabecalho(r), "corte": float(corte), "recorte": "grupo", "n_imagens_chuva": len(ids["chuva"]),
                               "faixa": f, "medida": "cobertura", "acertos_chuva": a_c, "objetos_chuva": o_c,
                               "acertos_controle": a_k, "objetos_controle": o_k, "chuva": a_c / o_c,
                               "chuva_ic95": ic95(c), "controle": a_k / o_k, "controle_ic95": ic95(kk),
                               "diferenca": a_c / o_c - a_k / o_k, "diferenca_ic95": ic95(c - kk),
                               "p_bootstrap": p_bootstrap(c - kk)})

        antigo = tabela("precisao_chuva_controle.csv", r["conjunto"], r["familia"])
        prova = [l for l in linhas if l["corte"] == LIMIAR]
        res = conferir_contra(prova, antigo, ("recorte", "faixa", "medida"),
                              ("acertos_chuva", "objetos_chuva", "acertos_controle", "objetos_controle", "chuva",
                               "chuva_ic95_inf", "chuva_ic95_sup", "controle", "controle_ic95_inf", "controle_ic95_sup",
                               "diferenca", "diferenca_ic95_inf", "diferenca_ic95_sup"))
        print(f"{run_id}: corte {LIMIAR} reproduz o {antigo.name} ({res['valores_comparados']} valores, "
              f"maior diferenca {res['maior_diferenca_abs']:.2e})", flush=True)

        saida = gravar("cobertura_por_corte.csv", r, linhas, COLUNAS, {
            "script": "experimentos/deteccao/cobertura_por_corte.py", "reamostras": args.reamostras,
            "cortes": [float(c) for c in CORTES],
            "casamento": "um so, com todas as caixas; achado no corte c = a caixa que acha o objeto tem score >= c",
            "reamostragem": "grupo, a do comparar_precisao.py",
            "p_bootstrap": "2 x min(fracao das reamostras <= 0, fracao >= 0)",
            "unidades": "cobertura em fracao de 0 a 1; acertos e objetos em contagem",
        }, {run_id: {"prova_de_reproducao": res}})
        print(saida)
        for l in linhas:
            if l["faixa"] == "todos" and round(l["corte"] * 20) % 4 == 1:
                print(f"  corte {l['corte']:.2f} chuva {l['chuva']:.4f} controle {l['controle']:.4f} "
                      f"dif {l['diferenca']:+.4f} [{l['diferenca_ic95'][0]:+.4f}; {l['diferenca_ic95'][1]:+.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
