"""A3a: AP50 (IoU 0,5), chuva menos controle, com o bootstrap do mAP.

O casamento das caixas e' feito uma vez por grupo (avaliar_imagens) e, em cada
reamostra, so a curva de precisao e revocacao e' remontada, como no
comparar_grupos.py e no avaliar_tipos.py. Do mesmo accumulate saem o mAP (media
dos limiares de IoU 0,5 a 0,95) e o AP50 (so o limiar 0,5), com as mesmas
imagens sorteadas. As classes da media sao as que os dois lados tem na amostra
original, como no mAP das outras tabelas.

Recortes: o grupo inteiro (com a reamostragem do comparar_grupos.py, igual
sorteio por sorteio) e os quatro estratos exclusivos (com a do comparar_precisao.py:
estrato reamostrado nas celulas, controle sorteado com a mesma composicao).

Medidas: AP50, todos os tamanhos, e, ao lado, o mAP, para ver as duas medidas
nas mesmas reamostras, e o AP70 (so o limiar 0,7), do mesmo accumulate; as linhas
de AP50 e mAP ja gravadas tem de sair iguais (conferencia 3). So a faixa de area
"todos" e' remontada (quatro vezes mais rapido que as quatro faixas do pycocotools).
Todas as caixas gravadas entram (sem corte de score), como no mAP.

Conferencias, a cada execucao: o AP50 da amostra original de cada grupo, com
as classes de cada grupo, tem de ficar perto do AP50_tide do erros_tide.csv
(o metrics.json e' do conjunto inteiro da run, nao do recorte congelado); no
grupo, o mAP, o controle e o intervalo da diferenca tem de bater com o
chuva_controle.csv.

Nao roda detector. Cada execucao troca so as linhas dos run_ids dados.

    python experimentos/deteccao/ap50_chuva_controle.py <run_id> [<run_id> ...]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import tabela  # noqa: E402
from deteccao.bootstrap import (aplicar_referencia, avaliar_imagens, classes_comuns, classes_fora, ic95,  # noqa: E402
                                media, p_bootstrap, precisao_remontada)
from deteccao.comparar_destino import ESTRATOS, ler  # noqa: E402
from deteccao.comparar_precisao import bootstrap  # noqa: E402
from deteccao.analises_comum import CONJUNTO, REAMOSTRAS, cabecalho, conferir_contra, gravar, preparar  # noqa: E402

COLUNAS = ["run_id", "detector", "preprocessamento", "recorte", "n_imagens_chuva", "medida", "classes_fora",
           "chuva", "chuva_ic95_inf", "chuva_ic95_sup", "controle", "controle_ic95_inf", "controle_ic95_sup",
           "diferenca", "diferenca_ic95_inf", "diferenca_ic95_sup", "p_bootstrap"]
MEDIDAS = ["AP50", "AP70", "mAP"]
IOU_AP70 = 0.7


def aps(e, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mAP, AP50, AP70) por classe [K,1] (todos os tamanhos) do recorte, de um accumulate so."""
    p = precisao_remontada(e, pos, so_area_todos=True)
    com_verdade = (p > -1).all(axis=(0, 1))
    t70 = int(np.flatnonzero(np.isclose(e.params.iouThrs, IOU_AP70))[0])
    return (np.where(com_verdade, p.mean(axis=(0, 1)), np.nan),
            np.where(com_verdade, p[0].mean(axis=0), np.nan),
            np.where(com_verdade, p[t70].mean(axis=0), np.nan))


def valores(ap: np.ndarray, ap50: np.ndarray, ap70: np.ndarray) -> dict:
    """Medida -> media sobre as classes."""
    return {"AP50": media(ap50[:, 0]), "AP70": media(ap70[:, 0]), "mAP": media(ap[:, 0])}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run_id de resultados/runs/")
    p.add_argument("--conjunto", default=CONJUNTO)
    p.add_argument("--reamostras", type=int, default=REAMOSTRAS)
    args = p.parse_args()

    for run_id in args.runs:
        r = preparar(run_id, args.conjunto)
        if not r["com_score"]:
            print(f"{run_id}: sem score, AP50 nao se aplica (LocateAnything)")
            continue
        ids, gt, dt = r["ids"], r["gt"], r["dt"]
        av = {g: avaliar_imagens(gt, dt, ids[g]) for g in ("chuva", "controle")}
        todas = {g: np.arange(len(ids[g])) for g in av}
        original = {g: aps(av[g], todas[g]) for g in av}

        # conferencia 1: o AP50 da amostra original de cada grupo, com as classes do grupo, contra o AP50_tide
        # do erros_tide.csv (o metrics.json e' do conjunto inteiro da run, nao do recorte congelado); o TIDE divide
        # a soma dos AP pelas classes da verdade da run quando a classe sem objeto tem caixa prevista, e so pelas
        # que tem objeto quando nao tem; o pycocotools divide so pelas que tem objeto no grupo
        erros = tabela("erros_tide.csv", r["conjunto"], r["familia"])
        conferencia = {}
        for l in ler(erros):
            if l["run_id"] == run_id and l["recorte"] in ("grupo=chuva", "grupo=controle"):
                g = l["recorte"].split("=")[1]
                col = original[g][1][:, 0]
                aqui = media(col)
                # o TIDE divide pelas classes da verdade da run, tenham ou nao objeto no grupo (AP 0 nas sem objeto)
                no_tide = float(np.nansum(col)) / len(col)
                conferencia[g] = {"AP50_aqui": round(float(aqui), 6), "classes_com_objeto": int((~np.isnan(col)).sum()),
                                  "classes_da_verdade": len(col), "AP50_aqui_dividido_como_o_tide": round(no_tide, 6),
                                  "AP50_tide": float(l["AP50_tide"])}
                # o TIDE conta a classe sem objeto no grupo (AP 0) se ela tem caixa prevista, e a deixa de fora se nao tem
                d = {"so_classes_com_objeto": abs(float(aqui) - float(l["AP50_tide"])),
                     "todas_as_classes_da_verdade": abs(no_tide - float(l["AP50_tide"]))}
                conferencia[g]["convencao_do_tide"] = min(d, key=d.get)
                conferencia[g]["diferenca_abs"] = round(min(d.values()), 6)
        print(f"{run_id}: AP50 do grupo contra o AP50_tide do {erros.name}: {conferencia}", flush=True)
        if not conferencia or any(c["diferenca_abs"] > 5e-4 for c in conferencia.values()):
            raise SystemExit(f"{run_id}: AP50 do grupo longe do AP50_tide")

        # referencia de classes: grupo contra grupo; estrato contra o controle inteiro
        ref, fora = {}, {}
        ref["grupo"] = {k: classes_comuns(original["chuva"][k], original["controle"][k]) for k in (0, 1, 2)}
        fora["grupo"] = classes_fora(av["chuva"], original["chuva"][0], original["controle"][0])
        pos_estrato = {e: np.array([n for n, i in enumerate(ids["chuva"]) if r["estrato"][i] == e]) for e in ESTRATOS}
        for e, pos in pos_estrato.items():
            do_estrato = aps(av["chuva"], pos)
            ref[e] = {k: classes_comuns(do_estrato[k], original["controle"][k]) for k in (0, 1, 2)}
            fora[e] = classes_fora(av["chuva"], do_estrato[0], original["controle"][0])

        def estatistica(recorte, lado, pos, ref=ref, av=av):
            medidas_lado = aps(av[lado], pos)
            i = 0 if lado == "chuva" else 1
            return valores(*(aplicar_referencia(m, ref[recorte][k][i]) for k, m in enumerate(medidas_lado)))

        boot, _, _ = bootstrap(run_id, ids, r["estrato"], r["imagem"], args.reamostras, estatistica)

        linhas = []
        for recorte in ("grupo", *ESTRATOS):
            pos = todas["chuva"] if recorte == "grupo" else pos_estrato[recorte]
            orig_c = valores(*(aplicar_referencia(m, ref[recorte][k][0]) for k, m in enumerate(aps(av["chuva"], pos))))
            orig_k = valores(*(ref[recorte][k][1] for k in (0, 1, 2))) if recorte == "grupo" else None
            for medida in MEDIDAS:
                c = np.array([b[medida] for b in boot[recorte, "chuva"]])
                k = np.array([b[medida] for b in boot[recorte, "controle"]])
                controle = orig_k[medida] if recorte == "grupo" else float(np.nanmean(k))
                linhas.append({**cabecalho(r), "recorte": recorte, "n_imagens_chuva": len(pos), "medida": medida,
                               "classes_fora": fora[recorte], "chuva": orig_c[medida], "chuva_ic95": ic95(c),
                               "controle": controle, "controle_ic95": ic95(k), "diferenca": orig_c[medida] - controle,
                               "diferenca_ic95": ic95(c - k), "p_bootstrap": p_bootstrap(c - k)})

        # conferencia 2: o mAP do grupo reproduz o chuva_controle.csv, intervalo inclusive (mesmos sorteios)
        antigo = tabela("chuva_controle.csv", r["conjunto"], r["familia"])
        n, maior = 0, 0.0
        for a in ler(antigo):
            if a["run_id"] != run_id or a["recorte"] != "grupo" or a["medida"] != "mAP":
                continue
            l = next(x for x in linhas if x["recorte"] == "grupo" and x["medida"] == "mAP")
            for mine, col in ((l["chuva"], "chuva"), (l["controle"], "controle"), (l["diferenca"], "diferenca"),
                              (l["diferenca_ic95"][0], "diferenca_ic95_inf"), (l["diferenca_ic95"][1], "diferenca_ic95_sup")):
                d = abs(mine - float(a[col]))
                maior = max(maior, d)
                n += 1
                if d > 5e-5:
                    raise SystemExit(f"NAO REPRODUZ o mAP do grupo, {antigo.name} {run_id} {col}: {mine:.6f} contra {a[col]}")
        print(f"{run_id}: mAP do grupo reproduz {antigo.name} ({n} valores, maior diferenca {maior:.2e})", flush=True)

        # conferencia 3: as linhas de AP50 e mAP ja gravadas saem iguais com o AP70 ao lado
        prova_antiga = {"valores_comparados": 0}
        arquivo = tabela("ap50_chuva_controle.csv", r["conjunto"], r["familia"])
        if arquivo.exists() and any(l["run_id"] == run_id for l in ler(arquivo)):
            prova_antiga = conferir_contra([l for l in linhas if l["medida"] in ("AP50", "mAP")], arquivo,
                                           ("recorte", "medida"),
                                           ("chuva", "chuva_ic95_inf", "chuva_ic95_sup", "controle", "controle_ic95_inf",
                                            "controle_ic95_sup", "diferenca", "diferenca_ic95_inf", "diferenca_ic95_sup",
                                            "p_bootstrap"))
            if prova_antiga["valores_comparados"] == 0:
                raise SystemExit(f"{run_id}: nenhuma linha de AP50 ou mAP para conferir em {arquivo.name}")
            print(f"{run_id}: AP50 e mAP reproduzem {arquivo.name} ({prova_antiga['valores_comparados']} valores, "
                  f"maior diferenca {prova_antiga['maior_diferenca_abs']:.2e})", flush=True)

        saida = gravar("ap50_chuva_controle.csv", r, linhas, COLUNAS, {
            "script": "experimentos/deteccao/ap50_chuva_controle.py", "reamostras": args.reamostras,
            "medidas": "AP50 = AP no IoU 0,5; AP70 = AP no IoU 0,7; mAP = media de IoU 0,5 a 0,95; todos os tamanhos, nas mesmas reamostras",
            "caixas": "todas as gravadas, sem corte de score (max 100 por imagem e classe, como o pycocotools)",
            "classes": "as que chuva e controle tem na amostra original (classes_fora lista as demais)",
            "reamostragem": "grupo: a do comparar_grupos.py (mesmos sorteios); estrato: a do comparar_precisao.py",
            "p_bootstrap": "2 x min(fracao das reamostras <= 0, fracao >= 0)",
            "unidades": "fracao de 0 a 1",
        }, {run_id: {"conferencia_ap50_tide": conferencia, "conferencia_linhas_ja_gravadas": prova_antiga,
                     "conferencia_chuva_controle_csv": {"valores": n, "maior_diferenca_abs": maior}}})
        print(saida)
        for l in linhas:
            if l["recorte"] == "grupo":
                print(f"  grupo {l['medida']:5} chuva {l['chuva']:.4f} controle {l['controle']:.4f} "
                      f"dif {l['diferenca']:+.4f} [{l['diferenca_ic95'][0]:+.4f}; {l['diferenca_ic95'][1]:+.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
