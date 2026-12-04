"""Encaixe das caixas, chuva contra controle, com bootstrap.

encaixe = acertos com IoU 0,7 / acertos com IoU 0,5, no corte principal (score
>= 0,3; LocateAnything, sem score, com todas as caixas). Os objetos nao mudam
com o IoU, entao o encaixe e' a razao das coberturas: de cada 100 objetos
achados com 0,5, quantos sao achados com a exigencia de caixa mais justa.
Encaixe menor na chuva quer dizer caixa pior posicionada na chuva; encaixe
igual quer dizer que a perda esta em achar o objeto, e nao no desenho da caixa.

Mesmos recortes, faixas e reamostragem do comparar_precisao.py (grupo
reamostrado nas celulas scene x timeofday; estrato com o controle sorteado na
mesma composicao, valor do controle = media dos sorteios), mais o p do
bootstrap. O acerto herda a faixa do objeto, nos dois IoU.

Provas a cada execucao: os objetos sao os mesmos nos dois IoU, e os acertos
com 0,5 reproduzem os do precisao_chuva_controle.csv, recorte por recorte.

Cada execucao troca so as linhas dos run_ids dados. Nao roda detector.

    python experimentos/deteccao/encaixe_iou.py <run_id> [<run_id> ...]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import tabela  # noqa: E402
from deteccao.bootstrap import p_bootstrap  # noqa: E402
from deteccao.comparar_destino import ESTRATOS, GRUPOS, ler  # noqa: E402
from deteccao.comparar_precisao import FAIXAS, IOU, bootstrap, ic95  # noqa: E402
from deteccao.analises_comum import CONJUNTO, LIMIAR, REAMOSTRAS, cabecalho, gravar, preparar  # noqa: E402
from deteccao.precisao_cortes import contar_no_corte  # noqa: E402

IOU_ESTRITO = 0.7
COLUNAS = ["run_id", "detector", "preprocessamento", "corte", "recorte", "n_imagens_chuva", "faixa", "medida",
           "acertos_iou50_chuva", "acertos_iou70_chuva", "acertos_iou50_controle", "acertos_iou70_controle",
           "chuva", "chuva_ic95_inf", "chuva_ic95_sup", "controle", "controle_ic95_inf", "controle_ic95_sup",
           "diferenca", "diferenca_ic95_inf", "diferenca_ic95_sup", "p_bootstrap"]


def soma(c: dict, f: str, pos: np.ndarray) -> int:
    return int(c["acertos", f][pos].sum())


def encaixe(c50: dict, c70: dict, pos: np.ndarray) -> dict:
    """Faixa -> acertos com 0,7 / acertos com 0,5 nas posicoes dadas; nan sem acerto com 0,5."""
    return {f: soma(c70, f, pos) / d if (d := soma(c50, f, pos)) else np.nan for f in FAIXAS}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run_id de resultados/runs/")
    p.add_argument("--conjunto", default=CONJUNTO)
    p.add_argument("--reamostras", type=int, default=REAMOSTRAS)
    args = p.parse_args()

    for run_id in args.runs:
        r = preparar(run_id, args.conjunto)
        corte = LIMIAR if r["com_score"] else None
        c50 = contar_no_corte(r, corte, IOU)
        c70 = contar_no_corte(r, corte, IOU_ESTRITO)
        for g in GRUPOS:
            for f in FAIXAS:
                if not np.array_equal(c50[g]["objetos", f], c70[g]["objetos", f]):
                    raise SystemExit(f"{run_id}: os objetos de {g} {f} mudam com o IoU")

        boot, por_estrato, _ = bootstrap(run_id, r["ids"], r["estrato"], r["imagem"], args.reamostras,
                                         lambda recorte, lado, pos: encaixe(c50[lado], c70[lado], pos))

        n = {g: np.arange(len(r["ids"][g])) for g in GRUPOS}
        controle_inteiro = encaixe(c50["controle"], c70["controle"], n["controle"])
        linhas = []
        for recorte in ("grupo", *ESTRATOS):
            pos = n["chuva"] if recorte == "grupo" else por_estrato[recorte]
            m_chuva = encaixe(c50["chuva"], c70["chuva"], pos)
            for f in FAIXAS:
                c = np.array([b[f] for b in boot[recorte, "chuva"]])
                k = np.array([b[f] for b in boot[recorte, "controle"]])
                controle = controle_inteiro[f] if recorte == "grupo" else float(np.nanmean(k))
                no_grupo = recorte == "grupo"
                linhas.append({
                    **cabecalho(r), "corte": "sem_score" if corte is None else corte, "recorte": recorte,
                    "n_imagens_chuva": len(pos), "faixa": f, "medida": "encaixe",
                    "acertos_iou50_chuva": soma(c50["chuva"], f, pos), "acertos_iou70_chuva": soma(c70["chuva"], f, pos),
                    "acertos_iou50_controle": soma(c50["controle"], f, n["controle"]) if no_grupo else "",
                    "acertos_iou70_controle": soma(c70["controle"], f, n["controle"]) if no_grupo else "",
                    "chuva": m_chuva[f], "chuva_ic95": ic95(c), "controle": controle, "controle_ic95": ic95(k),
                    "diferenca": m_chuva[f] - controle, "diferenca_ic95": ic95(c - k), "p_bootstrap": p_bootstrap(c - k),
                })

        # prova: os acertos com 0,5 reproduzem o precisao_chuva_controle.csv (mesmo corte, mesmo casamento)
        antiga = tabela("precisao_chuva_controle.csv", r["conjunto"], r["familia"])
        esperado = {(l["recorte"], l["faixa"]): l for l in ler(antiga) if l["run_id"] == run_id and l["medida"] == "cobertura"}
        conferidos = 0
        for l in linhas:
            e = esperado[l["recorte"], l["faixa"]]
            pares = [("acertos_iou50_chuva", "acertos_chuva")]
            if l["recorte"] == "grupo":
                pares.append(("acertos_iou50_controle", "acertos_controle"))
            for aqui, la in pares:
                if int(l[aqui]) != int(e[la]):
                    raise SystemExit(f"NAO REPRODUZ {antiga.name}: {run_id} {l['recorte']} {l['faixa']} {la}: "
                                     f"{l[aqui]} aqui, {e[la]} na tabela")
                conferidos += 1
        print(f"{run_id}: acertos com IoU 0,5 reproduzem {antiga.name} ({conferidos} contagens)", flush=True)

        saida = gravar("encaixe_iou.csv", r, linhas, COLUNAS, {
            "script": "experimentos/deteccao/encaixe_iou.py", "reamostras": args.reamostras,
            "medida": "encaixe = acertos com IoU 0,7 / acertos com IoU 0,5, no mesmo corte; razao das coberturas",
            "iou": [IOU, IOU_ESTRITO], "corte": f"score >= {LIMIAR}; sem_score (LocateAnything): todas as caixas",
            "reamostragem": "a do comparar_precisao.py (grupo nas celulas scene x timeofday; estrato com controle sorteado)",
            "p_bootstrap": "2 x min(fracao das reamostras <= 0, fracao >= 0), da diferenca chuva menos controle",
            "unidades": "encaixe em fracao de 0 a 1; acertos em contagem",
        }, {run_id: {"prova": {"arquivo": antiga.name, "contagens_conferidas": conferidos}}})
        print(saida)
        for l in linhas:
            if l["recorte"] == "grupo":
                inf, sup = l["diferenca_ic95"]
                print(f"  grupo {l['faixa']:12} chuva {l['chuva']:.4f} controle {l['controle']:.4f} "
                      f"dif {l['diferenca']:+.4f} [{inf:+.4f}; {sup:+.4f}]", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
