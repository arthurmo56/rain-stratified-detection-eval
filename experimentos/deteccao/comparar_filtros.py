"""Efeito de um filtro: run com filtro contra a run sem filtro, nas mesmas imagens.

Recebe runs de uma familia e junta em pares as do mesmo detector, uma
sem pre-processamento e uma com --filtro (deteccao/filtros.py). Todas as runs
com filtro tem de ser do mesmo filtro, com o mesmo valor; a tabela leva o nome
dele (nitidez_arthur.csv, gaussiano_arthur.csv). Em cada par, o efeito do filtro num
recorte e' a medida da run com filtro menos a da run sem filtro, nas mesmas
imagens. O bootstrap usa o mesmo sorteio de imagens nas duas runs, entao o
efeito e' pareado por imagem.

A pergunta da lente e' se o filtro ajuda mais onde ha chuva: a diferenca entre
o efeito na chuva e o efeito no controle. Os recortes sao o grupo inteiro e os
estratos exclusivos da anotacao (sem tipo, so nevoa, so gota, combinacao; o so
rastro tem uma imagem e fica de fora). Como no avaliar_tipos.py, o controle de
cada estrato e' sorteado com a mesma contagem por celula de scene e timeofday;
no grupo inteiro, o controle inteiro e' reamostrado dentro das celulas, como no
comparar_grupos.py. O valor do controle de um estrato e' a media dos sorteios.

Nao e' run nova: le o predictions.json das runs com o mapeamento do avaliar.py
e confere que o grupo inteiro bate com o metrics.json de cada run.

    python experimentos/deteccao/comparar_filtros.py resultados/runs/<base> resultados/runs/<filtro> [...]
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
from deteccao.avaliar_tipos import estratos, ler_rotulos  # noqa: E402
from deteccao.bootstrap import (MEDIDAS, ap_por_classe, avaliar_imagens, celulas, classes_comuns,  # noqa: E402
                                classes_fora, classes_frequentes, ic95, medidas, reamostrar)
from deteccao.filtros import FILTROS  # noqa: E402

# o PReNet e o DeRaindrop (deraining) entram pela mesma comparacao: as runs com eles sao do mesmo detector, com
# os mesmos pesos, nas mesmas imagens, e so a entrada muda
PRE_PROCESSAMENTOS = (*FILTROS, "prenet", "deraindrop")

ESTRATOS = ("sem_tipo", "so_nevoa", "so_gota", "combinacao")
VERSOES = ("base", "filtro")


def descricao_filtro(m: dict) -> dict | None:
    """Configuracao do filtro no manifest; as runs da nitidez de 11/11 a gravaram no campo "nitidez".

    No PReNet e' o campo "deraining". Ele foi aplicado so ao grupo de chuva: o controle das runs com
    PReNet e' o das runs sem, e o efeito no controle sai zero.
    """
    return m.get("filtro") or m.get("nitidez") or m.get("deraining")


def parear(manifests: list[dict], pastas: list[Path]) -> tuple[str, dict, list[tuple[Path, Path]]]:
    """Nome e configuracao do filtro e um par (sem filtro, com filtro) por detector, com o mesmo checkpoint."""
    com_filtro = [m for m in manifests if m["preprocessamento"] != "nenhum"]
    configuracoes = {json.dumps(descricao_filtro(m), sort_keys=True) for m in com_filtro}
    if len({m["preprocessamento"] for m in com_filtro}) != 1 or len(configuracoes) != 1:
        raise SystemExit("as runs com filtro tem de ser todas do mesmo filtro, com o mesmo valor")
    nome = com_filtro[0]["preprocessamento"]
    if nome not in PRE_PROCESSAMENTOS:
        raise SystemExit(f"pre-processamento {nome}: aqui so entram os filtros de deteccao/filtros.py e o PReNet")
    por_detector = defaultdict(dict)
    for m, p in zip(manifests, pastas):
        if m["preprocessamento"] in por_detector[m["detector"]]:
            raise SystemExit(f"{m['detector']}: duas runs com pre-processamento {m['preprocessamento']}")
        por_detector[m["detector"]][m["preprocessamento"]] = (m, p)
    pares = []
    for detector, v in por_detector.items():
        if set(v) != {"nenhum", nome}:
            raise SystemExit(f"{detector}: falta a run {'com' if 'nenhum' in v else 'sem'} filtro")
        (mb, pb), (mf, pf) = v["nenhum"], v[nome]
        if mb["checkpoint_sha256"] != mf["checkpoint_sha256"]:
            raise SystemExit(f"{detector}: as duas runs tem pesos diferentes")
        if mb["n_imagens"] != mf["n_imagens"]:
            raise SystemExit(f"{detector}: as duas runs tem numero de imagens diferente")
        pares.append((pb, pf))
    return nome, descricao_filtro(com_filtro[0]), pares


def comparar_par(pastas: tuple[Path, Path], rotulos: dict, reamostras: int, semente: int,
                 conjunto: str | None = None) -> dict:
    manifests, ev = {}, {}
    for versao, pasta in zip(VERSOES, pastas):
        m = json.loads((pasta / "manifest.json").read_text(encoding="utf-8"))
        metricas = json.loads((pasta / "metrics.json").read_text(encoding="utf-8"))
        imagem, gt, dt, _ = carregar(pasta, m, conjunto)
        ids = {g: sorted(i for i, l in imagem.items() if l["grupo"] == g) for g in ("chuva", "controle")}
        ev[versao] = {g: avaliar_imagens(gt, dt, ids[g]) for g in ids}
        manifests[versao] = m
        for g in ids if not conjunto else ():  # no conjunto da run, o grupo tem que bater com a avaliacao dela
            valor = medidas(ev[versao][g], np.arange(len(ids[g])), classes_frequentes(ev[versao][g]))["mAP"]
            esperado = metricas["recortes"][f"grupo={g}"]["mAP"]
            if abs(valor - esperado) > 5e-5:
                raise SystemExit(f"{m['run_id']} grupo={g}: mAP {valor:.4f} aqui, {esperado} no metrics.json")
    k5 = classes_frequentes(ev["base"]["chuva"])
    rng = np.random.default_rng(semente)

    celulas_controle = celulas(imagem, ids["controle"])
    por_estrato = estratos(rotulos, ids["chuva"])
    recortes = {"grupo": {c: v for c, v in celulas(imagem, ids["chuva"]).items()}}
    for e in ESTRATOS:
        pos = por_estrato[e]
        if len(pos):
            recortes[e] = {c: pos[v] for c, v in celulas(imagem, [ids["chuva"][n] for n in pos]).items()}
    for e, cel in recortes.items():
        for c, v in cel.items():
            if len(celulas_controle.get(c, ())) < len(v):
                raise SystemExit(f"{e}: o controle tem menos imagens que a chuva na celula {c}")

    def controle(r: str, cel: dict) -> np.ndarray:
        if r == "grupo":
            return np.concatenate(list(reamostrar(celulas_controle, rng).values()))
        return np.concatenate([rng.choice(celulas_controle[c], size=len(v), replace=True) for c, v in cel.items()])

    def medir(pos_chuva: np.ndarray, pos_controle: np.ndarray, ref: dict | None = None) -> dict:
        return {(v, g): medidas(ev[v][g], p, k5, ref[(v, g)] if ref else None) for v in VERSOES
                for g, p in (("chuva", pos_chuva), ("controle", pos_controle))}

    todas_controle = np.arange(len(ids["controle"]))
    # a comparacao usa as classes que o recorte da chuva e o controle inteiro tem, na estimativa e nas
    # reamostras, como no comparar_grupos.py e no avaliar_tipos.py; a verdade e' a mesma nas duas
    # versoes, entao as classes tambem
    referencia, fora = {}, {}
    for r, cel in recortes.items():
        referencia[r] = {}
        for v in VERSOES:
            do_recorte = ap_por_classe(ev[v]["chuva"], np.concatenate(list(cel.values())))
            controle_inteiro = ap_por_classe(ev[v]["controle"], todas_controle)
            referencia[r][(v, "chuva")], referencia[r][(v, "controle")] = classes_comuns(do_recorte, controle_inteiro)
            if v == "base":
                fora[r] = classes_fora(ev[v]["chuva"], do_recorte, controle_inteiro)
    pontual_chuva = {r: medir(np.concatenate(list(cel.values())), todas_controle, referencia[r])
                     for r, cel in recortes.items()}
    boot = defaultdict(lambda: defaultdict(list))  # (recorte, versao, grupo) -> medida -> valores
    for _ in range(reamostras):
        for r, cel in recortes.items():
            for (v, g), valores in medir(np.concatenate(list(reamostrar(cel, rng).values())),
                                         controle(r, cel), referencia[r]).items():
                for medida, x in valores.items():
                    boot[(r, v, g)][medida].append(x)

    linhas = []
    for r, cel in recortes.items():
        for medida in MEDIDAS:
            b = {(v, g): np.array(boot[(r, v, g)][medida]) for v in VERSOES for g in ("chuva", "controle")}
            efeito_chuva = b[("filtro", "chuva")] - b[("base", "chuva")]
            efeito_controle = b[("filtro", "controle")] - b[("base", "controle")]
            p = pontual_chuva[r]
            # chuva: amostra original; controle: o inteiro no grupo, a media dos sorteios no estrato
            ctrl = {v: (p[(v, "controle")][medida] if r == "grupo" else float(np.nanmean(b[(v, "controle")])))
                    for v in VERSOES}
            ec = p[("filtro", "chuva")][medida] - p[("base", "chuva")][medida]
            ek = ctrl["filtro"] - ctrl["base"]
            linhas.append({
                "detector": manifests["base"]["detector"], "run_base": manifests["base"]["run_id"],
                "run_filtro": manifests["filtro"]["run_id"], "recorte": r,
                "n_imagens_chuva": sum(len(v) for v in cel.values()), "medida": medida, "classes_fora": fora[r],
                "chuva_base": p[("base", "chuva")][medida], "chuva_filtro": p[("filtro", "chuva")][medida],
                "efeito_chuva": ec, "efeito_chuva_ic95": ic95(efeito_chuva),
                "controle_base": ctrl["base"], "controle_filtro": ctrl["filtro"],
                "efeito_controle": ek, "efeito_controle_ic95": ic95(efeito_controle),
                "diferenca_efeitos": ec - ek, "diferenca_efeitos_ic95": ic95(efeito_chuva - efeito_controle),
            })
    return {"linhas": linhas}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path, help="pastas resultados/runs/<run_id>, com e sem filtro")
    p.add_argument("--anotador", default="arthur")
    p.add_argument("--reamostras", type=int, default=1000)
    p.add_argument("--processos", type=int, default=None, help="pares em paralelo; menos usa menos memoria")
    p.add_argument("--conjunto", default=None,
                   help="recorte congelado do conjunto das runs, em resultados/conjuntos/")
    args = p.parse_args()

    manifests = [json.loads((r / "manifest.json").read_text(encoding="utf-8")) for r in args.runs]
    conferir_familia(manifests)
    nome_filtro, config_filtro, pares = parear(manifests, args.runs)
    arquivo = ANOTACAO / f"{args.anotador}.csv"
    rotulos = ler_rotulos(arquivo)
    alterado = bool(git("status", "--porcelain", *map(str, CODIGO_RUN)))

    n = len(pares)
    with ProcessPoolExecutor(max_workers=args.processos or n) as ex:
        resultados = list(ex.map(comparar_par, pares, [rotulos] * n, [args.reamostras] * n, [SEED] * n,
                                 [args.conjunto] * n))

    subconjunto = args.conjunto or manifests[0]["subconjunto"]
    saida = tabela(f"{nome_filtro}_{args.anotador}.csv", subconjunto, familia(manifests[0]))
    colunas = ["detector", "run_base", "run_filtro", "recorte", "n_imagens_chuva", "medida", "classes_fora",
               "chuva_base",
               "chuva_filtro", "efeito_chuva", "efeito_chuva_ic95_inf", "efeito_chuva_ic95_sup", "controle_base",
               "controle_filtro", "efeito_controle", "efeito_controle_ic95_inf", "efeito_controle_ic95_sup",
               "diferenca_efeitos", "diferenca_efeitos_ic95_inf", "diferenca_efeitos_ic95_sup"]
    with open(saida, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        for res in resultados:
            for l in res["linhas"]:
                linha = {k: v for k, v in l.items() if not k.endswith("_ic95")}
                for k in ("efeito_chuva", "efeito_controle", "diferenca_efeitos"):
                    linha[f"{k}_ic95_inf"], linha[f"{k}_ic95_sup"] = l[f"{k}_ic95"]
                w.writerow({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                            for k, v in linha.items()})

    origem = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve().relative_to(REPO)).replace("\\", "/"),
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": alterado,
        "filtro": config_filtro,
        "pares": [[a.name, b.name] for a, b in pares],
        "conjunto": subconjunto,
        "classes": "as que o recorte da chuva e o controle inteiro tem (classes_fora lista as demais), na "
                   "estimativa e nas reamostras; a que some do sorteio entra com o AP original",
        "anotacao": arquivo.name,
        "anotacao_sha256": hashlib.sha256(arquivo.read_bytes()).hexdigest(),
        "reamostras": args.reamostras,
        "semente": SEED,
        "reamostragem": "mesmo sorteio de imagens nas runs com e sem filtro; chuva e controle independentes",
        "controle": "grupo: controle inteiro reamostrado por celula; estrato: sorteio com a contagem por celula "
                    "scene x timeofday do estrato",
    }
    saida.with_suffix(".json").write_text(json.dumps(origem, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for res in resultados:
        for l in res["linhas"]:
            if l["medida"] != "mAP":
                continue
            a, b = l["efeito_chuva_ic95"]
            c, d = l["diferenca_efeitos_ic95"]
            print(f"{l['detector']:12} {l['recorte']:10} n={l['n_imagens_chuva']:4}  efeito chuva "
                  f"{l['efeito_chuva']:+.4f} [{a:+.4f}, {b:+.4f}]  controle {l['efeito_controle']:+.4f}  "
                  f"chuva menos controle {l['diferenca_efeitos']:+.4f} [{c:+.4f}, {d:+.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
