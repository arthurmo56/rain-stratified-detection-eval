"""A1: os estratos diferem entre si? Diferenca das diferencas, com bootstrap.

Cada estrato do artigo e' comparado so com o seu controle. Aqui, para cada
estrato com tipo (so gota, so nevoa, combinacao), o contraste contra o sem tipo:

    (estrato menos o controle dele) menos (sem tipo menos o controle dele)

para cobertura, precisao e F1, nas faixas todos, pequeno e medio mais grande,
no corte de score 0,3 (o LocateAnything, com toda caixa). A
reamostragem e' a do comparar_destino.py, a mesma do comparar_precisao.py: o
estrato reamostrado nas suas celulas de scene e timeofday e o controle dele
sorteado com a mesma composicao. O contraste sai dentro de cada reamostra; o
intervalo e' o percentil 2,5 e 97,5, e o p e' 2 x min(fracao <= 0, fracao >= 0).
A estimativa e' a das outras tabelas: diferenca na amostra original, com o
controle do estrato igual a media dos sorteios.

Nao roda detector. Cada execucao troca so as linhas dos run_ids dados.

    python experimentos/deteccao/interacao_estratos.py <run_id> [<run_id> ...]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deteccao.bootstrap import ic95, p_bootstrap  # noqa: E402
from deteccao.comparar_precisao import FAIXAS, MEDIDAS, bootstrap, medir, somas  # noqa: E402
from deteccao.analises_comum import CONJUNTO, LIMIAR, REAMOSTRAS, cabecalho, gravar, preparar  # noqa: E402
from deteccao.precisao_cortes import contar_no_corte  # noqa: E402

REFERENCIA = "sem_tipo"
CONTRASTADOS = ("so_gota", "so_nevoa", "combinacao")
COLUNAS = ["run_id", "detector", "preprocessamento", "estrato", "referencia", "faixa", "medida",
           "n_imagens_estrato", "n_imagens_referencia", "dif_estrato", "dif_referencia", "estimativa",
           "estimativa_ic95_inf", "estimativa_ic95_sup", "p_bootstrap"]


def diferenca(boot: dict, cont: dict, ids: dict, por_estrato: dict, e: str, medida: str, f: str):
    """Diferenca chuva menos controle do estrato `e`: estimativa pontual e uma por reamostra."""
    c = np.array([b[medida, f] for b in boot[e, "chuva"]])
    k = np.array([b[medida, f] for b in boot[e, "controle"]])
    original = medir(somas(cont["chuva"], por_estrato[e]))[medida, f]
    return original - float(np.nanmean(k)), c - k


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run_id de resultados/runs/")
    p.add_argument("--conjunto", default=CONJUNTO)
    p.add_argument("--reamostras", type=int, default=REAMOSTRAS)
    args = p.parse_args()

    for run_id in args.runs:
        r = preparar(run_id, args.conjunto)
        corte = LIMIAR if r["com_score"] else None
        cont = contar_no_corte(r, corte)
        boot, por_estrato, _ = bootstrap(run_id, r["ids"], r["estrato"], r["imagem"], args.reamostras,
                                         lambda recorte, lado, pos: medir(somas(cont[lado], pos)))
        linhas = []
        for e in CONTRASTADOS:
            for f in FAIXAS:
                for medida in MEDIDAS:
                    d_e, x_e = diferenca(boot, cont, r["ids"], por_estrato, e, medida, f)
                    d_r, x_r = diferenca(boot, cont, r["ids"], por_estrato, REFERENCIA, medida, f)
                    x = x_e - x_r
                    linhas.append({**cabecalho(r), "estrato": e, "referencia": REFERENCIA, "faixa": f,
                                   "medida": medida, "n_imagens_estrato": len(por_estrato[e]),
                                   "n_imagens_referencia": len(por_estrato[REFERENCIA]),
                                   "dif_estrato": d_e, "dif_referencia": d_r, "estimativa": d_e - d_r,
                                   "estimativa_ic95": ic95(x), "p_bootstrap": p_bootstrap(x)})
        saida = gravar("interacao_estratos.csv", r, linhas, COLUNAS, {
            "script": "experimentos/deteccao/interacao_estratos.py", "reamostras": args.reamostras,
            "corte_score": LIMIAR, "contraste": "(estrato menos o controle dele) menos (sem_tipo menos o controle dele)",
            "reamostragem": "a do comparar_precisao.py: estrato reamostrado nas celulas scene x timeofday, controle "
                            "sorteado com a mesma composicao; contraste dentro de cada reamostra",
            "p_bootstrap": "2 x min(fracao das reamostras <= 0, fracao >= 0)",
            "unidades": "fracao de 0 a 1; estimativa em pontos de fracao (x100 para pontos percentuais)",
        })
        print(f"{run_id}: {len(linhas)} contrastes, {saida}", flush=True)
        for l in linhas:
            if l["faixa"] == "medio_grande" and l["estrato"] == "so_gota" and l["medida"] != "f1":
                print(f"  {l['estrato']} contra sem_tipo, {l['faixa']}, {l['medida']}: {100 * l['estimativa']:+.1f} "
                      f"[{100 * l['estimativa_ic95'][0]:+.1f}; {100 * l['estimativa_ic95'][1]:+.1f}] p={l['p_bootstrap']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
