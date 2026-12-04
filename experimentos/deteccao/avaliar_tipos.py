"""Avalia as runs por tipo de degradacao, com os rotulos de um anotador.

Le resultados/anotacao/<anotador>.csv e monta os estratos com as imagens de
chuva de cada run que ja foram anotadas e nao foram descartadas:

- sem_tipo: nenhum dos tres tipos (sinal de chuva sem degradacao marcada);
- so_nevoa, so_rastro, so_gota: um tipo so, que isola o efeito dele;
- combinacao: dois ou mais tipos;
- com_nevoa, com_rastro, com_gota: o tipo presente, sozinho ou combinado.

Cada estrato e' comparado com sorteios do grupo de controle do mesmo tamanho
e com a mesma contagem de imagens em cada celula de scene e timeofday, que e'
o pareamento entre chuva e controle aplicado ao estrato. Comparar com o
controle inteiro seria injusto: o AP medido em poucas imagens tem vies para
cima (no YOLO11n, subconjuntos aleatorios de 50 imagens da chuva dao mAP medio
de 0,185, contra 0,142 nas 732), em parte porque classes raras somem da
amostra. O sorteio do controle sofre o mesmo vies, e a noite, que pesa mais
que a chuva, fica na mesma proporcao. A cada reamostra o estrato e'
reamostrado com reposicao e o controle e' sorteado com reposicao dentro de
cada celula; o valor do controle na tabela e' a media desses sorteios, e o
intervalo de 95% da diferenca sai dos percentis 2,5 e 97,5
(deteccao/bootstrap.py).

Estrato pequeno tem intervalo largo; a tabela traz o numero de imagens de
cada um.

    python experimentos/deteccao/avaliar_tipos.py resultados/runs/<run_id> [...] --anotador arthur
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import ANOTACAO, CODIGO_RUN, REPO, SEED, tabela  # noqa: E402
from deteccao.avaliar import carregar, conferir_familia, familia, git  # noqa: E402
from deteccao.bootstrap import (MEDIDAS, ap_por_classe, avaliar_imagens, celulas, classes_comuns,  # noqa: E402
                                classes_fora, classes_frequentes, ic95, medidas, reamostrar)

TIPOS = ("nevoa", "rastro", "gota")


def estrato_exclusivo(r: dict) -> str:
    """Estrato de uma imagem anotada e nao descartada: sem_tipo, so_<tipo> ou combinacao."""
    presentes = [t for t in TIPOS if r[t]]
    return "sem_tipo" if not presentes else f"so_{presentes[0]}" if len(presentes) == 1 else "combinacao"


def estratos(rotulos: dict, ids: list[int]) -> dict:
    """Posicoes de `ids` em cada estrato. So entram imagens anotadas e nao descartadas."""
    saida = defaultdict(list)
    for n, i in enumerate(ids):
        r = rotulos.get(i)
        if r is None or r["descartar"]:
            continue
        saida[estrato_exclusivo(r)].append(n)
        for t in TIPOS:
            if r[t]:
                saida[f"com_{t}"].append(n)
    ordem = ["sem_tipo", *(f"so_{t}" for t in TIPOS), "combinacao", *(f"com_{t}" for t in TIPOS)]
    return {e: np.array(saida[e], dtype=int) for e in ordem}


def avaliar_run(pasta: Path, rotulos: dict, reamostras: int, semente: int, conjunto: str | None = None) -> dict:
    manifest = json.loads((pasta / "manifest.json").read_text(encoding="utf-8"))
    imagem, gt, dt, _ = carregar(pasta, manifest, conjunto)
    rng = np.random.default_rng(semente)

    ids = {g: sorted(i for i, l in imagem.items() if l["grupo"] == g) for g in ("chuva", "controle")}
    chuva, controle = (avaliar_imagens(gt, dt, ids[g]) for g in ("chuva", "controle"))
    k5 = classes_frequentes(chuva)
    noturna = lambda pos, g: float(np.mean([imagem[ids[g][n]]["timeofday"] == "night" for n in pos]))  # noqa: E731

    por_estrato = estratos(rotulos, ids["chuva"])
    # celula de scene e timeofday dentro de cada estrato, como no comparar_grupos.py
    celulas_estrato = {e: {c: pos[v] for c, v in celulas(imagem, [ids["chuva"][n] for n in pos]).items()}
                       for e, pos in por_estrato.items() if len(pos)}
    celulas_controle = celulas(imagem, ids["controle"])
    for e, cel in celulas_estrato.items():
        for c, v in cel.items():
            if len(celulas_controle.get(c, ())) < len(v):
                raise SystemExit(f"{manifest['run_id']} {e}: o controle tem menos imagens que a chuva na celula {c}")

    # a comparacao usa as classes que o estrato e o controle tem, na estimativa e nas reamostras;
    # o controle do estrato sai de sorteios, entao a referencia dele e' o controle inteiro
    controle_inteiro = ap_por_classe(controle, np.arange(len(ids["controle"])))
    referencia, fora = {}, {}
    for e, pos in por_estrato.items():
        if len(pos):
            do_estrato = ap_por_classe(chuva, pos)
            ref_estrato, ref_controle = classes_comuns(do_estrato, controle_inteiro)
            referencia[e] = {"estrato": ref_estrato, "controle": ref_controle}
            fora[e] = classes_fora(chuva, do_estrato, controle_inteiro)
    pontual = {e: medidas(chuva, pos, k5, referencia[e]["estrato"]) for e, pos in por_estrato.items() if len(pos)}
    boot = {lado: defaultdict(lambda: defaultdict(list)) for lado in ("estrato", "controle")}
    for _ in range(reamostras):
        for e, cel in celulas_estrato.items():
            pos = np.concatenate(list(reamostrar(cel, rng).values()))
            sorteio = np.concatenate([rng.choice(celulas_controle[c], size=len(v), replace=True)
                                      for c, v in cel.items()])
            for lado, ev, p in (("estrato", chuva, pos), ("controle", controle, sorteio)):
                for medida, v in medidas(ev, p, k5, referencia[e][lado]).items():
                    boot[lado][e][medida].append(v)

    linhas = []
    for e, pos in por_estrato.items():
        for medida in MEDIDAS:
            base = {"run_id": manifest["run_id"], "detector": manifest["detector"], "estrato": e,
                    "n_imagens": len(pos), "fracao_noturna": noturna(pos, "chuva") if len(pos) else None,
                    "medida": medida}
            if len(pos):
                c, k = np.array(boot["estrato"][e][medida]), np.array(boot["controle"][e][medida])
                base.update({"classes_fora": fora[e], "estrato_valor": pontual[e][medida], "estrato_ic95": ic95(c),
                             "controle": float(np.nanmean(k)), "controle_ic95": ic95(k),
                             "diferenca": pontual[e][medida] - float(np.nanmean(k)),
                             "diferenca_ic95": ic95(c - k)})
            linhas.append(base)
    n_anotadas = sum(1 for i in ids["chuva"] if i in rotulos)
    return {"manifest": manifest, "linhas": linhas, "n_anotadas_no_conjunto": n_anotadas,
            "n_descartadas_no_conjunto": sum(1 for i in ids["chuva"] if i in rotulos and rotulos[i]["descartar"])}


def ler_rotulos(arquivo: Path) -> dict:
    with open(arquivo, encoding="utf-8") as f:
        return {int(l["image_id"]): {k: l[k] == "1" for k in (*TIPOS, "descartar")} for l in csv.DictReader(f)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path, help="pastas resultados/runs/<run_id>")
    p.add_argument("--anotador", default="arthur")
    p.add_argument("--reamostras", type=int, default=1000)
    p.add_argument("--conjunto", default=None,
                   help="recorte congelado do conjunto das runs, em resultados/conjuntos/")
    p.add_argument("--processos", type=int, default=None, help="runs em paralelo; menos usa menos memoria")
    args = p.parse_args()

    manifests = [json.loads((r / "manifest.json").read_text(encoding="utf-8")) for r in args.runs]
    conferir_familia(manifests)
    arquivo = ANOTACAO / f"{args.anotador}.csv"
    rotulos = ler_rotulos(arquivo)
    alterado = bool(git("status", "--porcelain", *map(str, CODIGO_RUN)))

    n = len(args.runs)
    with ProcessPoolExecutor(max_workers=args.processos or n) as ex:
        resultados = list(ex.map(avaliar_run, args.runs, [rotulos] * n, [args.reamostras] * n, [SEED] * n,
                                 [args.conjunto] * n))

    subconjunto = args.conjunto or manifests[0]["subconjunto"]
    saida = tabela(f"tipos_{args.anotador}.csv", subconjunto, familia(manifests[0]))
    colunas = ["run_id", "detector", "estrato", "n_imagens", "fracao_noturna", "medida", "classes_fora",
               "estrato_valor", "estrato_ic95_inf", "estrato_ic95_sup", "controle",
               "controle_ic95_inf", "controle_ic95_sup", "diferenca", "diferenca_ic95_inf", "diferenca_ic95_sup"]
    with open(saida, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        for res in resultados:
            for l in res["linhas"]:
                linha = {k: v for k, v in l.items() if not k.endswith("_ic95")}
                for k in ("estrato", "controle", "diferenca"):
                    if f"{k}_ic95" in l:
                        linha[f"{k}_ic95_inf"], linha[f"{k}_ic95_sup"] = l[f"{k}_ic95"]
                w.writerow({k: round(float(v), 4) if isinstance(v, float) else v for k, v in linha.items()})

    origem = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve().relative_to(REPO)).replace("\\", "/"),
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": alterado,
        "runs": [m["run_id"] for m in manifests],
        "conjunto": subconjunto,
        "classes": "as que o estrato e o controle inteiro tem (classes_fora lista as demais), na estimativa e "
                   "nas reamostras; a que some do sorteio entra com o AP do estrato original ou do controle "
                   "inteiro",
        "anotacao": arquivo.name,
        "anotacao_sha256": hashlib.sha256(arquivo.read_bytes()).hexdigest(),
        "n_anotadas": len(rotulos),
        "n_anotadas_no_conjunto": resultados[0]["n_anotadas_no_conjunto"],
        "n_descartadas_no_conjunto": resultados[0]["n_descartadas_no_conjunto"],
        "reamostras": args.reamostras,
        "semente": SEED,
        "controle": "sorteio do controle com a mesma contagem por celula scene x timeofday de cada estrato",
    }
    saida.with_suffix(".json").write_text(json.dumps(origem, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")

    print(f"{arquivo.name}: {len(rotulos)} anotadas, {origem['n_anotadas_no_conjunto']} no conjunto, "
          f"{origem['n_descartadas_no_conjunto']} descartadas")
    for res in resultados:
        print(res["manifest"]["run_id"])
        for l in res["linhas"]:
            if l["medida"] != "mAP":
                continue
            if not l["n_imagens"]:
                print(f"  {l['estrato']:12} n=   0")
                continue
            inf, sup = l["diferenca_ic95"]
            print(f"  {l['estrato']:12} n={l['n_imagens']:4} noturna {l['fracao_noturna']:.2f}  "
                  f"mAP {l['estrato_valor']:.4f}  controle {l['controle']:.4f}  "
                  f"dif {l['diferenca']:+.4f} [{inf:+.4f}, {sup:+.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
