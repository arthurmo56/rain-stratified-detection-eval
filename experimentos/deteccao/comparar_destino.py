"""Compara chuva e controle no destino dos objetos, com intervalo de confianca por bootstrap.

O destino_objetos.csv (decompor_erros.py) da' a fracao dos objetos da verdade
achados em cada grupo e estrato, mas sem intervalo. Este script le a contagem
de cada imagem no erros_por_imagem.csv, que so conta caixas com score >= 0,3, e
reamostra as imagens. Em cada reamostra, a fracao e' a soma dos objetos de um
destino dividida pela soma dos objetos, nas imagens sorteadas.

- Grupo inteiro, como o comparar_grupos.py: chuva e controle reamostrados com
  reposicao dentro de cada celula de scene e timeofday, de forma
  independente.
- Cada estrato de degradacao, como o avaliar_tipos.py: o estrato e' reamostrado
  dentro das suas celulas, e o controle e' sorteado com a mesma contagem de
  imagens em cada celula. O valor do controle e' a media dos sorteios.

O intervalo de 95% e' o percentil 2,5 e 97,5 das reamostras. Nao roda detector
nem refaz o TIDE. Confere que a amostra original bate com o
destino_objetos.csv. Grava a contagem ao lado da fracao, para a porcentagem
sair da contagem e nao de uma fracao ja arredondada.

    python experimentos/deteccao/comparar_destino.py resultados/tabelas/pareado_completo_3para1/erros_por_imagem.csv
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CODIGO_RUN, CONJUNTOS, REPO, SEED, run, tabela  # noqa: E402
from deteccao.avaliar import LIMIAR_DESCARTE, conferir_familia, familia, git, recortar  # noqa: E402
from deteccao.bootstrap import celulas, ic95, reamostrar  # noqa: E402

GRUPOS = ("chuva", "controle")
ESTRATOS = ("sem_tipo", "so_nevoa", "so_gota", "combinacao")  # rotulos de arthur.csv, como no erros_por_imagem.csv
FAIXAS = ("pequeno", "medio_grande", "todos")
DESTINOS = ("achado", "sem_caixa")
COLUNAS = ["run_id", "detector", "preprocessamento", "recorte", "n_imagens_chuva", "faixa", "destino",
           "objetos_chuva", "no_destino_chuva", "objetos_controle", "no_destino_controle", "chuva",
           "chuva_ic95_inf", "chuva_ic95_sup", "controle", "controle_ic95_inf", "controle_ic95_sup",
           "diferenca", "diferenca_ic95_inf", "diferenca_ic95_sup"]
REAMOSTRAGEM = ("grupo: imagens com reposicao dentro de cada celula scene x timeofday, grupos "
                "independentes; estrato: o estrato reamostrado nas suas celulas e o controle sorteado "
                "com a mesma contagem por celula, valor do controle = media dos sorteios")
UNIDADES = "chuva, controle e diferenca em fracao de 0 a 1 dos objetos da verdade; contagens em objetos"


def ler(arquivo: Path) -> list[dict]:
    with open(arquivo, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def contagens(por_id: dict, ids: list[int]) -> dict:
    """Objetos de cada imagem, na ordem de `ids`, por (destino ou "n", faixa)."""
    c = {}
    for faixa in ("pequeno", "medio_grande"):
        for chave in ("n", *DESTINOS):
            coluna = f"n_{faixa}" if chave == "n" else f"{chave}_{faixa}"
            c[chave, faixa] = np.array([int(por_id[i][coluna]) for i in ids])
    for chave in ("n", *DESTINOS):
        c[chave, "todos"] = c[chave, "pequeno"] + c[chave, "medio_grande"]
    return c


def somas(c: dict, pos: np.ndarray) -> dict:
    return {k: int(v[pos].sum()) for k, v in c.items()}


def fracoes(s: dict) -> dict:
    return {(d, f): s[d, f] / s["n", f] for f in FAIXAS for d in DESTINOS}


def comparar_run(run_id: str, por_id: dict, imagem: dict, reamostras: int) -> list[dict]:
    rng = np.random.default_rng(SEED)
    ids = {g: sorted(i for i, l in imagem.items() if l["grupo"] == g) for g in GRUPOS}
    cont = {g: contagens(por_id, ids[g]) for g in GRUPOS}
    por_celula = {g: celulas(imagem, ids[g]) for g in GRUPOS}

    # posicoes de cada estrato no grupo chuva, separadas por celula
    por_estrato = {e: np.array([n for n, i in enumerate(ids["chuva"]) if por_id[i]["estrato"] == e])
                   for e in ESTRATOS}
    celulas_estrato = {e: {c: pos[v] for c, v in celulas(imagem, [ids["chuva"][n] for n in pos]).items()}
                       for e, pos in por_estrato.items()}
    for e, cel in celulas_estrato.items():
        for c, v in cel.items():
            if len(por_celula["controle"].get(c, ())) < len(v):
                raise SystemExit(f"{run_id} {e}: o controle tem menos imagens que a chuva na celula {c}")

    boot = defaultdict(list)  # (recorte, lado) -> lista de fracoes
    for _ in range(reamostras):
        for g in GRUPOS:
            boot["grupo", g].append(fracoes(somas(cont[g], np.concatenate(list(
                reamostrar(por_celula[g], rng).values())))))
    for _ in range(reamostras):
        for e, cel in celulas_estrato.items():
            pos = np.concatenate(list(reamostrar(cel, rng).values()))
            sorteio = np.concatenate([rng.choice(por_celula["controle"][c], size=len(v), replace=True)
                                      for c, v in cel.items()])
            boot[e, "chuva"].append(fracoes(somas(cont["chuva"], pos)))
            boot[e, "controle"].append(fracoes(somas(cont["controle"], sorteio)))

    linhas = []
    for recorte in ("grupo", *ESTRATOS):
        pos = np.arange(len(ids["chuva"])) if recorte == "grupo" else por_estrato[recorte]
        original = somas(cont["chuva"], pos)
        original_controle = somas(cont["controle"], np.arange(len(ids["controle"])))
        for f in FAIXAS:
            for d in DESTINOS:
                c = np.array([b[d, f] for b in boot[recorte, "chuva"]])
                k = np.array([b[d, f] for b in boot[recorte, "controle"]])
                chuva = original[d, f] / original["n", f]
                # no estrato o controle e' a media dos sorteios, como no avaliar_tipos.py
                controle = (original_controle[d, f] / original_controle["n", f] if recorte == "grupo"
                            else float(k.mean()))
                linhas.append({
                    "run_id": run_id, "recorte": recorte, "n_imagens_chuva": len(pos),
                    "faixa": f, "destino": d,
                    "objetos_chuva": original["n", f], "no_destino_chuva": original[d, f],
                    "objetos_controle": original_controle["n", f] if recorte == "grupo" else "",
                    "no_destino_controle": original_controle[d, f] if recorte == "grupo" else "",
                    "chuva": chuva, "chuva_ic95": ic95(c), "controle": controle, "controle_ic95": ic95(k),
                    "diferenca": chuva - controle, "diferenca_ic95": ic95(c - k),
                })
    return linhas


def conferir(linhas: list[dict], destino_objetos: list[dict]) -> None:
    """A amostra original da chuva (e do controle, no grupo) tem que bater com o destino_objetos.csv."""
    esperado = {(l["run_id"], l["recorte"], l["faixa"]): l for l in destino_objetos
                if l["limiar_score"] == str(LIMIAR_DESCARTE)}
    for l in linhas:
        if l["faixa"] == "medio_grande":  # o destino_objetos separa medio e grande
            continue
        lados = GRUPOS if l["recorte"] == "grupo" else ("chuva",)
        for g in lados:
            recorte = f"grupo={g}" if l["recorte"] == "grupo" else l["recorte"]
            e = esperado[l["run_id"], recorte, l["faixa"]]
            if int(e["n_objetos"]) != l[f"objetos_{g}"] or abs(float(e[l["destino"]]) - l[g]) > 5e-5:
                raise SystemExit(f"{l['run_id']} {recorte} {l['faixa']} {l['destino']}: {l[g]:.4f} aqui, "
                                 f"{e[l['destino']]} no destino_objetos.csv")


def gravar(linhas: list[dict], saida: Path) -> None:
    """destino_chuva_controle.csv: os intervalos viram duas colunas, inf e sup."""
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
    """Resumo dos objetos achados; * marca diferenca com intervalo fora do zero."""
    for l in linhas:
        if l["destino"] != "achado":
            continue
        inf, sup = (100 * x for x in l["diferenca_ic95"])
        marca = "*" if inf > 0 or sup < 0 else " "
        print(f"{l['detector']:14} {l['preprocessamento']:7} {l['recorte']:10} {l['n_imagens_chuva']:4} "
              f"{l['faixa']:12} chuva {100 * l['chuva']:5.1f}%  controle {100 * l['controle']:5.1f}%  "
              f"dif {100 * l['diferenca']:+5.1f} [{inf:+5.1f}; {sup:+5.1f}] {marca}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("erros_por_imagem", type=Path, help="tabela do decompor_erros.py")
    p.add_argument("--reamostras", type=int, default=1000)
    args = p.parse_args()

    origem_erros = json.loads(args.erros_por_imagem.with_name("erros_tide.json").read_text(encoding="utf-8"))
    manifests = [json.loads((run(r) / "manifest.json").read_text(encoding="utf-8")) for r in origem_erros["runs"]]
    conferir_familia(manifests)
    arquivo_da_run = CONJUNTOS / manifests[0]["subconjunto"]
    if hashlib.sha256(arquivo_da_run.read_bytes()).hexdigest() != manifests[0]["subconjunto_sha256"]:
        raise SystemExit(f"{arquivo_da_run.name} mudou depois das runs")
    # o conjunto do decompor_erros.py: o das runs, ou um recorte dele
    subconjunto = origem_erros.get("conjunto", manifests[0]["subconjunto"])
    imagem = {int(l["image_id"]): l for l in ler(arquivo_da_run)}
    if subconjunto != manifests[0]["subconjunto"]:
        imagem = recortar(imagem, subconjunto)

    por_run = defaultdict(dict)
    for l in ler(args.erros_por_imagem):
        por_run[l["run_id"]][int(l["image_id"])] = l
    if set(por_run) != {m["run_id"] for m in manifests}:
        raise SystemExit("as runs do erros_por_imagem.csv nao batem com as do erros_tide.json")
    for r, por_id in por_run.items():
        if set(por_id) != set(imagem):
            raise SystemExit(f"{r}: as imagens do erros_por_imagem.csv nao batem com as de {subconjunto}")

    linhas = []
    for m in manifests:
        for l in comparar_run(m["run_id"], por_run[m["run_id"]], imagem, args.reamostras):
            linhas.append({"detector": m["detector"], "preprocessamento": m["preprocessamento"], **l})
    conferir(linhas, ler(args.erros_por_imagem.with_name("destino_objetos.csv")))

    saida = tabela("destino_chuva_controle.csv", subconjunto, familia(manifests[0]))
    gravar(linhas, saida)

    origem = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve().relative_to(REPO)).replace("\\", "/"),
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": bool(git("status", "--porcelain", *map(str, CODIGO_RUN))),
        "entrada": str(args.erros_por_imagem.resolve().relative_to(REPO)).replace("\\", "/"),
        "entrada_gerada_em": origem_erros["gerado_em"],
        "entrada_commit": origem_erros["commit_codigo"],
        "anotacao": origem_erros["anotacao"],
        "runs": [m["run_id"] for m in manifests],
        "subconjunto": subconjunto,
        "limiar_score": LIMIAR_DESCARTE,
        "reamostras": args.reamostras,
        "semente": SEED,
        "reamostragem": REAMOSTRAGEM,
        "unidades": UNIDADES,
    }
    saida.with_suffix(".json").write_text(json.dumps(origem, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    imprimir(linhas)
    print(saida.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
