"""A2: precisao, cobertura e F1 com outros cortes de score.

O 0,3 e' o corte principal. Aqui, para cada detector, repete as
medidas do comparar_precisao.py com os cortes 0,2, 0,3, 0,4 e 0,5 e com o corte
que maximiza o F1 do detector no controle inteiro, todos os tamanhos, numa
grade de 0,05 a 0,95 de 0,05 em 0,05. O corte otimo so olha o controle, nunca a
chuva. Empate no F1: fica o menor corte. As linhas do 0,3 aqui tem de
reproduzir o precisao_chuva_controle.csv (a prova roda a cada execucao).

O LocateAnything nao tem score (toda caixa vale 1): uma linha de corte
`sem_score`, igual a do precisao_chuva_controle.csv, para o A4 ter os sete modelos.

Mesmas medidas e recortes do precisao_chuva_controle.csv, mais `p_bootstrap`
(2 x min(fracao das reamostras <= 0, fracao >= 0)) da diferenca chuva menos
controle.

Com `--iou` diferente de 0,5 (como 0,7), as mesmas medidas vao para
`precisao_cortes_iou<100 x iou>.csv`, e o corte otimo e' escolhido com esse
IoU. A prova muda: os objetos de cada corte fixo tem de bater com os do
precisao_cortes.csv, e os acertos do corte 0,3 no grupo tem de cair. As caixas
mudam um pouco (a caixa sobre regiao ignorada so sai acima do limiar de IoU), e
a maior diferenca no total fica no JSON.

Cada execucao troca so as linhas dos run_ids dados. Nao roda detector.

    python experimentos/deteccao/precisao_cortes.py <run_id> [<run_id> ...] [--iou 0.7]
"""

import argparse
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import tabela  # noqa: E402
from deteccao.comparar_precisao import (CHAVES, COLUNAS as COLUNAS_PRECISAO, IOU, casar, comparar_run,  # noqa: E402
                                        contar, faixa)
from deteccao.comparar_destino import ler  # noqa: E402
from deteccao.analises_comum import (CONJUNTO, LIMIAR, REAMOSTRAS, cabecalho, conferir_contra, gravar,  # noqa: E402
                                 preparar)

CORTES = (0.2, 0.3, 0.4, 0.5)
GRADE = [round(0.05 * k, 2) for k in range(1, 20)]  # 0,05 a 0,95
COLUNAS = ["run_id", "detector", "preprocessamento", "corte", "tipo_corte",
           *[c for c in COLUNAS_PRECISAO if c not in ("run_id", "detector", "preprocessamento")], "p_bootstrap"]
VALORES = ("chuva", "chuva_ic95_inf", "chuva_ic95_sup", "controle", "controle_ic95_inf", "controle_ic95_sup",
           "diferenca", "diferenca_ic95_inf", "diferenca_ic95_sup", "acertos_chuva", "caixas_chuva", "objetos_chuva")


def f1_do_controle(r: dict, iou: float = IOU) -> dict:
    """F1 de cada corte da grade no controle inteiro, todos os tamanhos, de um casamento so.

    O casamento guloso por score nao muda com o corte: as caixas acima dele
    casam do mesmo jeito com ou sem as de baixo. Entao filtrar depois do
    casamento da' o mesmo que casar de novo a cada corte (conferido abaixo,
    no corte escolhido, contra o contar()).
    """
    e = casar(r["gt"], r["dt"], r["ids"]["controle"], iou)
    scores, acerto, objetos = [], [], 0
    for x in e.evalImgs:
        if x is None:
            continue
        for s, gid, ign in zip(x["dtScores"], x["dtMatches"][0], x["dtIgnore"][0]):
            if not ign:
                scores.append(s)
                acerto.append(gid > 0)
        objetos += int(sum(1 for ign in x["gtIgnore"] if not ign))
    scores, acerto = np.array(scores), np.array(acerto)
    return {c: 2 * acerto[scores >= c].sum() / ((scores >= c).sum() + objetos) for c in GRADE}


def contar_no_corte(r: dict, corte: float | None, iou: float = IOU) -> dict:
    """contar() de chuva e controle com as caixas de score >= corte (todas, se corte for None), no IoU dado."""
    if corte is None:
        dt = r["dt"]
    else:
        no_corte = [dict(d) for d in r["dt"].dataset["annotations"] if d["score"] >= corte]
        with redirect_stdout(io.StringIO()):
            dt = r["gt"].loadRes(no_corte)
    todos = r["ids"]["chuva"] + r["ids"]["controle"]
    c = contar(r["gt"], dt, todos, iou)
    n = len(r["ids"]["chuva"])
    return {"chuva": {k: v[:n] for k, v in c.items()}, "controle": {k: v[n:] for k, v in c.items()}}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run_id de resultados/runs/")
    p.add_argument("--conjunto", default=CONJUNTO)
    p.add_argument("--reamostras", type=int, default=REAMOSTRAS)
    p.add_argument("--iou", type=float, default=IOU, help="limiar de IoU do acerto (ex.: 0,7)")
    args = p.parse_args()
    principal = args.iou == IOU
    nome = "precisao_cortes.csv" if principal else f"precisao_cortes_iou{round(100 * args.iou)}.csv"

    for run_id in args.runs:
        r = preparar(run_id, args.conjunto)
        if r["com_score"]:
            f1 = f1_do_controle(r, args.iou)
            otimo = max(GRADE, key=lambda c: (f1[c], -c))
            print(f"{run_id}: F1 no controle por corte " + " ".join(f"{c:.2f}:{f1[c]:.4f}" for c in GRADE))
            print(f"{run_id}: corte otimo {otimo:.2f}", flush=True)
            plano = [(c, "fixo") for c in CORTES] + [(otimo, "otimo_f1_controle")]
        else:
            f1, otimo = {}, None
            print(f"{run_id}: sem score (todas as caixas valem 1), so o corte sem_score", flush=True)
            plano = [(None, "sem_score")]

        linhas = []
        for corte, tipo in plano:
            cont = contar_no_corte(r, corte, args.iou)
            if tipo == "otimo_f1_controle":
                a = int(cont["controle"]["acertos", "todos"].sum())
                b = int(cont["controle"]["caixas", "todos"].sum()) + int(cont["controle"]["objetos", "todos"].sum())
                if abs(2 * a / b - f1[corte]) > 1e-12:
                    raise SystemExit(f"{run_id}: F1 do corte {corte} difere entre o casamento unico e o contar()")
            for l in comparar_run(run_id, cont, r["ids"], r["estrato"], r["imagem"], args.reamostras, com_p=True):
                linhas.append({**cabecalho(r), "corte": "sem_score" if corte is None else corte, "tipo_corte": tipo,
                               **{k: v for k, v in l.items() if k not in ("run_id",)}})
            print(f"{run_id}: corte {corte} {tipo} medido", flush=True)

        if principal:
            # prova: o corte 0,3 (ou o sem_score) reproduz o precisao_chuva_controle.csv
            antiga = tabela("precisao_chuva_controle.csv", r["conjunto"], r["familia"])
            prova = [l for l in linhas if l["corte"] in (LIMIAR, "sem_score") and l["tipo_corte"] in ("fixo", "sem_score")]
            res = conferir_contra(prova, antiga, ("recorte", "faixa", "medida"), VALORES)
        else:
            # prova: os objetos de cada corte fixo batem com os de 0,5 em toda faixa. As caixas nao: a que
            # deixa de acertar passa a ter a faixa da propria area, e a caixa sobre regiao ignorada (rider) so e'
            # descartada quando a sobreposicao passa do limiar. A diferenca no total fica registrada
            antiga = tabela("precisao_cortes.csv", r["conjunto"], r["familia"])
            prova = [l for l in linhas if l["tipo_corte"] in ("fixo", "sem_score")]
            chaves = ("corte", "tipo_corte", "recorte", "faixa", "medida")
            res = conferir_contra(prova, antiga, chaves, ("objetos_chuva", "objetos_controle"), 0)
            res_caixas = conferir_contra([l for l in prova if l["faixa"] == "todos"], antiga, chaves,
                                         ("caixas_chuva", "caixas_controle"), float("inf"))
            res["caixas_todos_os_tamanhos_maior_diferenca_abs"] = res_caixas["maior_diferenca_abs"]
            if res["valores_comparados"] == 0:
                raise SystemExit(f"{run_id}: nenhuma linha de {antiga.name} para conferir")
            velho = next(l for l in ler(antiga) if l["run_id"] == run_id and l["recorte"] == "grupo"
                         and l["faixa"] == "todos" and l["medida"] == "cobertura" and l["tipo_corte"] in ("fixo", "sem_score")
                         and l["corte"] in (str(LIMIAR), "sem_score"))
            novo = next(l for l in prova if l["recorte"] == "grupo" and l["faixa"] == "todos"
                        and l["medida"] == "cobertura" and l["corte"] in (LIMIAR, "sem_score"))
            if not int(novo["acertos_chuva"]) < int(velho["acertos_chuva"]):
                raise SystemExit(f"{run_id}: os acertos com IoU {args.iou} nao caem em relacao aos de 0,5")
            res["acertos_chuva_grupo_corte_principal"] = {"iou_0.5": int(velho["acertos_chuva"]),
                                                          f"iou_{args.iou}": int(novo["acertos_chuva"])}
        print(f"{run_id}: prova de reproducao ok, {res['valores_comparados']} valores, maior diferenca "
              f"{res['maior_diferenca_abs']:.2e} contra {res['arquivo']}", flush=True)

        saida = gravar(nome, r, linhas, COLUNAS, {
            "script": "experimentos/deteccao/precisao_cortes.py", "reamostras": args.reamostras, "iou": args.iou,
            "cortes_fixos": list(CORTES), "grade_do_corte_otimo": GRADE,
            "corte_otimo": "maximiza o F1 no controle inteiro, todos os tamanhos, no mesmo IoU; empate fica o menor corte",
            "p_bootstrap": "2 x min(fracao das reamostras <= 0, fracao >= 0), da diferenca chuva menos controle",
            "unidades": "precisao, cobertura e F1 em fracao de 0 a 1; acertos, caixas e objetos em contagem",
        }, {run_id: {"corte_otimo": otimo, "f1_do_controle_por_corte": {str(c): round(float(v), 6) for c, v in f1.items()},
                     "prova_de_reproducao": res}})
        print(saida)
    return 0


if __name__ == "__main__":
    sys.exit(main())
