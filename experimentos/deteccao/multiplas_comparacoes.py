"""A4: quantas comparacoes sobrevivem a correcao para multiplas comparacoes.

Agregador: nao mede nada, le o `precisao_cortes.csv` de cada modelo (A2) e junta
as comparacoes chuva menos controle no corte 0,3 (no LocateAnything, todas as
caixas, corte `sem_score`). A familia e':

    {cobertura, precisao, F1} x {todos, pequeno, medio_grande}
      x {grupo, so_gota, so_nevoa, sem_tipo, combinacao} x {os modelos}

(3 x 3 x 5 x 7 = 315 com os sete modelos). Comparacao sem p (faixa sem caixa ou
sem objeto na reamostra) sai da familia e e' contada a parte.

O p e' o do bootstrap: 2 x min(fracao das reamostras <= 0, fracao >= 0). Com B
reamostras o menor p que nao e' zero e' 2/B, e zero quer dizer que todas ficaram
do mesmo lado: com 315 comparacoes, o limiar de Bonferroni (0,05/315) fica
abaixo de 2/B para B = 1.000, e so o p igual a zero passa. Por isso a tabela traz
tambem `p_conservador` = 2 x (k + 1) / (B + 1), com k o menor dos dois lados, que
nunca da zero, e o resumo conta os dois. Correcoes: Holm (controla a taxa de
erro da familia) e Benjamini-Hochberg (taxa de falsas descobertas), alfa 0,05.

    python experimentos/deteccao/multiplas_comparacoes.py [<run_id> ...]

Sem argumento, usa os sete modelos de MODELOS. O EfficientDet-D0 com ajuste fino
e' o da run de 25/11 (20261125-1350).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import REPO, run, tabela  # noqa: E402
from deteccao.avaliar import familia  # noqa: E402
from deteccao.comparar_destino import ler  # noqa: E402
from deteccao.analises_comum import CONJUNTO, LIMIAR  # noqa: E402

ALFA = 0.05
MODELOS = [
    "20261028-0937-yolo11n-pareado_completo_3para1-baseline",
    "20261028-0944-efficientdet-pareado_completo_3para1-baseline",
    "20261028-0956-fasterrcnn-pareado_completo_3para1-baseline",
    "20261108-0949-yolo11n-finetune-pareado_completo_3para1-baseline",
    "20261125-1350-efficientdet-finetune-pareado_completo_3para1-baseline",
    "20261115-1824-fasterrcnn-finetune-pareado_completo_3para1-baseline",
    "20261119-1655-locateanything-pareado_completo_3para1-baseline",
]
COLUNAS = ["modelo", "run_id", "recorte", "faixa", "medida", "diferenca", "ic95_inf", "ic95_sup", "p_bootstrap",
           "p_holm", "p_bh", "p_conservador", "p_conservador_holm", "p_conservador_bh", "sig_nominal", "sig_holm",
           "sig_bh", "sig_holm_conservador", "sig_bh_conservador"]


def holm(p: np.ndarray) -> np.ndarray:
    """p ajustado de Holm: (m - i) x p na ordem crescente (i de 0), com maximo acumulado, no maximo 1."""
    m = len(p)
    ordem = np.argsort(p, kind="stable")
    ajustado = np.minimum(1.0, (m - np.arange(m)) * p[ordem])
    ajustado = np.maximum.accumulate(ajustado)
    saida = np.empty(m)
    saida[ordem] = ajustado
    return saida


def bh(p: np.ndarray) -> np.ndarray:
    """p ajustado de Benjamini-Hochberg: m / posicao x p na ordem crescente, com minimo acumulado de tras para frente."""
    m = len(p)
    ordem = np.argsort(p, kind="stable")
    ajustado = np.minimum(1.0, m / (np.arange(m) + 1) * p[ordem])
    ajustado = np.minimum.accumulate(ajustado[::-1])[::-1]
    saida = np.empty(m)
    saida[ordem] = ajustado
    return saida


def nome_do_modelo(m: dict) -> str:
    if m["detector"] == "locateanything":
        return "locateanything"
    return f"{m['detector']} {'ajuste fino' if m.get('treino') else 'COCO'}"


def ler_comparacoes(run_id: str, conjunto: str) -> tuple[list[dict], int]:
    manifest = json.loads((run(run_id) / "manifest.json").read_text(encoding="utf-8"))
    tab = tabela("precisao_cortes.csv", conjunto, familia(manifest))
    reamostras = json.loads(tab.with_suffix(".json").read_text(encoding="utf-8"))["reamostras"]
    saida = []
    for l in ler(tab):
        if l["run_id"] != run_id:
            continue
        if l["tipo_corte"] == "sem_score" or (l["tipo_corte"] == "fixo" and float(l["corte"]) == LIMIAR):
            saida.append({"modelo": nome_do_modelo(manifest), **l})
    if not saida:
        raise SystemExit(f"{run_id}: sem linhas do corte {LIMIAR} em {tab}; rode precisao_cortes.py nela")
    return saida, int(reamostras)


def sobrevive(p: np.ndarray, limiar: float = ALFA) -> np.ndarray:
    return p <= limiar


def resumir(linhas: list[dict], por: tuple[str, ...]) -> list[dict]:
    chaves = sorted({tuple(l[k] for k in por) for l in linhas})
    saida = []
    for c in chaves:
        g = [l for l in linhas if tuple(l[k] for k in por) == c]
        saida.append({"agrupamento": "+".join(por) if por else "total",
                      "valor": " ".join(c) if por else "toda a familia", "n_comparacoes": len(g),
                      "n_nominal": sum(l["sig_nominal"] for l in g),
                      "n_holm": sum(l["sig_holm"] for l in g), "n_bh": sum(l["sig_bh"] for l in g),
                      "n_holm_conservador": sum(l["sig_holm_conservador"] for l in g),
                      "n_bh_conservador": sum(l["sig_bh_conservador"] for l in g)})
    return saida


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", default=MODELOS, help="run_id dos modelos (padrao: os sete de MODELOS)")
    p.add_argument("--conjunto", default=CONJUNTO)
    args = p.parse_args()

    bruto, reamostras = [], set()
    for run_id in args.runs:
        l, b = ler_comparacoes(run_id, args.conjunto)
        bruto += l
        reamostras.add(b)
    if len(reamostras) != 1:
        raise SystemExit(f"modelos com numero de reamostras diferente: {reamostras}")
    B = reamostras.pop()

    com_p = [l for l in bruto if l["p_bootstrap"] not in ("", "nan")]
    sem_p = [l for l in bruto if l not in com_p]
    pv = np.array([float(l["p_bootstrap"]) for l in com_p])
    k = np.rint(pv * B / 2)  # reamostras do lado menos povoado
    pc = np.minimum(1.0, 2 * (k + 1) / (B + 1))
    ajustes = {"p_holm": holm(pv), "p_bh": bh(pv), "p_conservador": pc, "p_conservador_holm": holm(pc),
               "p_conservador_bh": bh(pc)}
    linhas = []
    for i, l in enumerate(com_p):
        linha = {"modelo": l["modelo"], "run_id": l["run_id"], "recorte": l["recorte"], "faixa": l["faixa"],
                 "medida": l["medida"], "diferenca": float(l["diferenca"]), "ic95_inf": float(l["diferenca_ic95_inf"]),
                 "ic95_sup": float(l["diferenca_ic95_sup"]), "p_bootstrap": pv[i],
                 **{n: float(v[i]) for n, v in ajustes.items()},
                 "sig_nominal": bool(pv[i] <= ALFA), "sig_holm": bool(ajustes["p_holm"][i] <= ALFA),
                 "sig_bh": bool(ajustes["p_bh"][i] <= ALFA),
                 "sig_holm_conservador": bool(ajustes["p_conservador_holm"][i] <= ALFA),
                 "sig_bh_conservador": bool(ajustes["p_conservador_bh"][i] <= ALFA)}
        linhas.append(linha)

    pasta = tabela("multiplas_comparacoes.csv", args.conjunto)
    with open(pasta, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS)
        w.writeheader()
        for l in linhas:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in l.items()})

    colunas_resumo = ["agrupamento", "valor", "n_comparacoes", "n_nominal", "n_holm", "n_bh", "n_holm_conservador",
                      "n_bh_conservador"]
    resumo = []
    for por in ((), ("medida",), ("faixa",), ("recorte",), ("medida", "faixa", "recorte")):
        resumo += resumir(linhas, por)
    arquivo_resumo = tabela("multiplas_comparacoes_resumo.csv", args.conjunto)
    with open(arquivo_resumo, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas_resumo)
        w.writeheader()
        w.writerows(resumo)
    pasta.with_suffix(".json").write_text(json.dumps({
        "script": "experimentos/deteccao/multiplas_comparacoes.py", "subconjunto": args.conjunto,
        "entradas": [str(tabela("precisao_cortes.csv", args.conjunto, familia(json.loads(
            (run(r) / "manifest.json").read_text(encoding="utf-8")))).relative_to(REPO)).replace("\\", "/")
            for r in args.runs],
        "runs": args.runs, "corte": LIMIAR, "alfa": ALFA, "reamostras_do_bootstrap": B,
        "familia": f"{len(linhas)} comparacoes com p; {len(sem_p)} sem p (fora da familia)",
        "correcoes": "Holm e Benjamini-Hochberg; p_conservador = 2 x (k + 1) / (B + 1) com k o lado menos povoado",
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"familia: {len(linhas)} comparacoes com p, {len(sem_p)} sem p; B = {B}")
    for r in resumo:
        if r["agrupamento"] in ("total", "medida", "faixa", "recorte"):
            print(f"  {r['agrupamento']:8} {r['valor']:16} n={r['n_comparacoes']:3} nominal {r['n_nominal']:3} "
                  f"Holm {r['n_holm']:3} BH {r['n_bh']:3} | conservador: Holm {r['n_holm_conservador']:3} "
                  f"BH {r['n_bh_conservador']:3}")
    print(pasta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
