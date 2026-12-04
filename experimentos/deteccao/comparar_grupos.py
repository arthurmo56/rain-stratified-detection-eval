"""Compara chuva e controle nas runs dadas, com intervalo de confianca por bootstrap.

Em cada run, o COCOeval avalia cada grupo uma vez, imagem por imagem. O
bootstrap reamostra as imagens com reposicao dentro de cada celula de scene e
timeofday, as variaveis do pareamento entre chuva e controle, e refaz so o
accumulate do pycocotools sobre as avaliacoes por imagem ja calculadas. Os
dois grupos sao reamostrados de forma independente, porque sao amostras
independentes (o pareamento e' por grupo, nao por imagem). O intervalo de 95%
e' o percentil 2,5 e 97,5 das reamostras.

Medidas, no grupo inteiro e em cada timeofday: mAP, AP por tamanho de objeto
e o mAP so das cinco classes com mais caixas, sem train, motor e bike, que tem
de 1 a 57 caixas por grupo no pareado_completo.

Nao e' run nova: le o predictions.json de cada run com o mapeamento do
avaliar.py e confere que a amostra original bate com o metrics.json dela.
Grava tambem a composicao da verdade por tamanho de objeto em cada grupo.

    python experimentos/deteccao/comparar_grupos.py resultados/runs/<run_id> [...]
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CODIGO_RUN, REPO, SEED, tabela  # noqa: E402
from deteccao.avaliar import carregar, conferir_familia, familia, git  # noqa: E402
from deteccao.bootstrap import (AREAS, FREQUENTES, MEDIDAS, ap_por_classe, avaliar_imagens,  # noqa: E402
                                celulas, classes_comuns, classes_fora, classes_frequentes, ic95, medidas,
                                reamostrar)

GRUPOS = ("chuva", "controle")


def comparar_run(pasta: Path, reamostras: int, semente: int, conjunto: str | None) -> dict:
    manifest = json.loads((pasta / "manifest.json").read_text(encoding="utf-8"))
    metricas = json.loads((pasta / "metrics.json").read_text(encoding="utf-8"))
    imagem, gt, dt, _ = carregar(pasta, manifest, conjunto)
    rng = np.random.default_rng(semente)

    avaliacoes, por_celula, periodos = {}, {}, {}
    for g in GRUPOS:
        ids = sorted(i for i, l in imagem.items() if l["grupo"] == g)
        avaliacoes[g] = avaliar_imagens(gt, dt, ids)
        por_celula[g] = celulas(imagem, ids)
        periodos[g] = sorted({t for _, t in por_celula[g]})
    if periodos["chuva"] != periodos["controle"]:
        raise SystemExit(f"{manifest['run_id']}: os grupos tem periodos diferentes, o pareamento quebrou")
    k5 = classes_frequentes(avaliacoes["chuva"])

    def recortes(g: str, sorteio: dict) -> dict:
        saida = {"grupo": np.concatenate(list(sorteio.values()))}
        for t in periodos[g]:
            saida[f"timeofday={t}"] = np.concatenate([v for (_, tt), v in sorteio.items() if tt == t])
        return saida

    # amostra original: no conjunto da run, cada grupo com as suas classes bate com o metrics.json
    originais = {g: recortes(g, por_celula[g]) for g in GRUPOS}
    for g in GRUPOS if not conjunto else ():
        for r, pos in originais[g].items():
            m = medidas(avaliacoes[g], pos, k5)
            nome = f"grupo={g}" if r == "grupo" else f"grupo={g}|{r}"
            for medida in ("mAP", *AREAS):
                esperado = metricas["recortes"][nome][medida]
                if esperado is not None and abs(m[medida] - esperado) > 5e-5:
                    raise SystemExit(f"{manifest['run_id']} {nome} {medida}: {m[medida]:.4f} aqui, "
                                     f"{esperado} no metrics.json")
    # a comparacao usa as classes que os dois grupos tem, na estimativa e nas reamostras
    ap = {g: {r: ap_por_classe(avaliacoes[g], pos) for r, pos in originais[g].items()} for g in GRUPOS}
    referencia, fora = {g: {} for g in GRUPOS}, {}
    for r in originais["chuva"]:
        referencia["chuva"][r], referencia["controle"][r] = classes_comuns(ap["chuva"][r], ap["controle"][r])
        fora[r] = classes_fora(avaliacoes["chuva"], ap["chuva"][r], ap["controle"][r])
    pontual = {g: {r: medidas(avaliacoes[g], pos, k5, referencia[g][r]) for r, pos in originais[g].items()}
               for g in GRUPOS}

    boot = {g: defaultdict(lambda: defaultdict(list)) for g in GRUPOS}
    for _ in range(reamostras):
        for g in GRUPOS:
            for r, pos in recortes(g, reamostrar(por_celula[g], rng)).items():
                for medida, valor in medidas(avaliacoes[g], pos, k5, referencia[g][r]).items():
                    boot[g][r][medida].append(valor)

    linhas = []
    for r in pontual["chuva"]:
        for medida in MEDIDAS:
            c, k = np.array(boot["chuva"][r][medida]), np.array(boot["controle"][r][medida])
            linhas.append({
                "run_id": manifest["run_id"], "detector": manifest["detector"], "recorte": r,
                "n_imagens_por_grupo": len(recortes("chuva", por_celula["chuva"])[r]), "medida": medida,
                "classes_fora": fora[r],
                "chuva": pontual["chuva"][r][medida], "chuva_ic95": ic95(c),
                "controle": pontual["controle"][r][medida], "controle_ic95": ic95(k),
                "diferenca": pontual["chuva"][r][medida] - pontual["controle"][r][medida],
                "diferenca_ic95": ic95(c - k),
            })
    return {"manifest": manifest, "linhas": linhas,
            "composicao": composicao(gt, imagem)}


def composicao(gt, imagem: dict) -> dict:
    """Caixas avaliadas de cada grupo e periodo por faixa de area, com os limites do pycocotools."""
    conta = defaultdict(Counter)
    for a in gt.dataset["annotations"]:
        if a["iscrowd"]:
            continue
        l = imagem[a["image_id"]]
        faixa = "pequeno" if a["area"] < 32 ** 2 else "medio" if a["area"] < 96 ** 2 else "grande"
        for chave in ((l["grupo"], "grupo"), (l["grupo"], f"timeofday={l['timeofday']}")):
            conta[chave][faixa] += 1
    return conta


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path, help="pastas resultados/runs/<run_id>")
    p.add_argument("--reamostras", type=int, default=1000)
    p.add_argument("--conjunto", default=None,
                   help="recorte congelado do conjunto das runs, em resultados/conjuntos/")
    p.add_argument("--processos", type=int, default=None, help="runs em paralelo; menos usa menos memoria")
    args = p.parse_args()

    manifests = [json.loads((r / "manifest.json").read_text(encoding="utf-8")) for r in args.runs]
    conferir_familia(manifests)
    alterado = bool(git("status", "--porcelain", *map(str, CODIGO_RUN)))
    subconjunto = args.conjunto or manifests[0]["subconjunto"]
    saida = tabela("chuva_controle.csv", subconjunto, familia(manifests[0]))
    arquivo_composicao = tabela("composicao_tamanho_pareado.csv", subconjunto, familia(manifests[0]))

    n = len(args.runs)
    with ProcessPoolExecutor(max_workers=args.processos or n) as ex:
        resultados = list(ex.map(comparar_run, args.runs, [args.reamostras] * n, [SEED] * n, [args.conjunto] * n))

    colunas = ["run_id", "detector", "recorte", "n_imagens_por_grupo", "medida", "classes_fora", "chuva",
               "chuva_ic95_inf",
               "chuva_ic95_sup", "controle", "controle_ic95_inf", "controle_ic95_sup", "diferenca",
               "diferenca_ic95_inf", "diferenca_ic95_sup"]
    with open(saida, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        for res in resultados:
            for l in res["linhas"]:
                linha = {k: v for k, v in l.items() if not k.endswith("_ic95")}
                for k in ("chuva", "controle", "diferenca"):
                    linha[f"{k}_ic95_inf"], linha[f"{k}_ic95_sup"] = l[f"{k}_ic95"]
                w.writerow({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                            for k, v in linha.items()})

    with open(arquivo_composicao, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["grupo", "recorte", "caixas", "pequeno", "medio", "grande", "fracao_pequeno",
                    "fracao_medio", "fracao_grande"])
        for (g, r), c in sorted(resultados[0]["composicao"].items()):
            t = sum(c.values())
            w.writerow([g, r, t, c["pequeno"], c["medio"], c["grande"],
                        *(round(c[k] / t, 4) for k in ("pequeno", "medio", "grande"))])

    origem = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve().relative_to(REPO)).replace("\\", "/"),
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": alterado,
        "runs": [m["run_id"] for m in manifests],
        "subconjunto": manifests[0]["subconjunto"],
        "conjunto": subconjunto,
        "reamostras": args.reamostras,
        "semente": SEED,
        "reamostragem": "imagens com reposicao dentro de cada celula scene x timeofday, grupos independentes",
        "classes": "as que os dois grupos tem na amostra original (classes_fora lista as demais), na estimativa "
                   "e nas reamostras; a que some do sorteio entra com o AP original",
        "classes_frequentes": sorted(FREQUENTES),
        "saidas": [p.name for p in (saida, arquivo_composicao)],
    }
    saida.with_suffix(".json").write_text(json.dumps(origem, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")

    for res in resultados:
        print(res["manifest"]["run_id"])
        for l in res["linhas"]:
            if l["recorte"] == "grupo" or l["medida"] == "mAP":
                inf, sup = l["diferenca_ic95"]
                print(f"  {l['recorte']:20} {l['medida']:13} chuva {l['chuva']:.4f}  controle {l['controle']:.4f}"
                      f"  dif {l['diferenca']:+.4f} [{inf:+.4f}, {sup:+.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
