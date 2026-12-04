"""A6: decomposicao de erros do TIDE, chuva menos controle, com bootstrap.

O erros_tide.csv traz as contagens do TIDE por recorte, com todas as caixas da
run e sem intervalo. Aqui o TIDE roda de novo com as caixas de score >= 0,3
(LocateAnything: todas, score 1) em cada imagem, e a contagem de cada imagem
entra no bootstrap do comparar_destino.py (1.000 reamostras, semente 42).

Tipos, todos contados por imagem:
- Miss: objeto da verdade que nenhuma caixa achou nem explicou;
- Bkg: caixa de classe avaliada onde nao ha objeto (IoU < 0,1);
- Cls: caixa com a classe errada sobre um objeto (IoU >= 0,5);
- Loc: caixa de classe certa mal posicionada (0,1 <= IoU < 0,5);
- Dupe: segunda caixa num objeto ja achado;
- fora_da_avaliacao: caixa de classe sem equivalente nas oito avaliadas (bird,
  umbrella, ...), onde aparecem as gotas marcadas como bird;
  fora_no_fundo: as que caem no fundo (IoU < 0,1 com a verdade inteira, com
  traffic sign e rider); bird: so as de classe bird;
- objetos_verdade: objetos da verdade, para dar a escala do Miss.

Normalizacao unica: por imagem. A imagem e' a unidade que o bootstrap
reamostra, o denominador e' o mesmo em todos os tipos e nao depende do
detector. Objetos por imagem diferem entre chuva e controle (composicao_objetos.csv),
entao o Miss por imagem mistura o que o detector perde com quantos objetos
ha; a coluna objetos_verdade e a fracao em destino_chuva_controle.csv separam os dois.

Tambem grava erros_dap_descritivo.csv: dAP do TIDE na chuva e no controle
inteiros (do erros_tide.csv), sem intervalo, so descritivo.

Reproducao: o Miss por imagem soma o sem_caixa do erros_por_imagem.csv; o
fora_no_fundo soma o caixas_no_fundo_sem_equivalente dele; e, com todas as
caixas, a contagem do TIDE na chuva bate com as n_* do erros_tide.csv.

    python experimentos/analise/erros_chuva_controle.py <run_id> [<run_id> ...]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analise.pareado_boot import (CONJUNTO, bootstrap, conjunto_e_estratos, gravar_origem,  # noqa: E402
                                  gravar_por_run, ler_csv, marca)
from config.caminhos import REPO, run, tabela  # noqa: E402
from deteccao.avaliar import LIMIAR_DESCARTE, base_da_run, carregar, conferir_familia, familia  # noqa: E402
from deteccao.decompor_erros import onde_caem, rodar_tide  # noqa: E402
from tidecv.errors.main_errors import (BackgroundError, BoxError, ClassError, DuplicateError,  # noqa: E402
                                       MissedError)

TIPOS_TIDE = {"Miss": MissedError, "Bkg": BackgroundError, "Cls": ClassError, "Loc": BoxError,
              "Dupe": DuplicateError}
ORDEM = [*TIPOS_TIDE, "fora_da_avaliacao", "fora_no_fundo", "bird", "objetos_verdade"]
DAP = ["Cls", "Loc", "Both", "Dupe", "Bkg", "Miss", "FalsePos", "FalseNeg"]


def contar(run_tide, ids: list[int]) -> dict:
    """Contagem por imagem de cada tipo do TIDE, na ordem de `ids`."""
    pos = {i: n for n, i in enumerate(ids)}
    c = {k: np.zeros(len(ids), dtype=np.int64) for k in TIPOS_TIDE}
    for tipo, classe in TIPOS_TIDE.items():
        for e in run_tide.error_dict[classe]:
            c[tipo][pos[(e.gt if classe is MissedError else e.pred)["image"]]] += 1
    return c


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run_ids", nargs="+", help="run_id de resultados/runs/")
    p.add_argument("--reamostras", type=int, default=1000)
    args = p.parse_args()

    manifests = [json.loads((run(r) / "manifest.json").read_text(encoding="utf-8")) for r in args.run_ids]
    conferir_familia(manifests)
    saida = tabela("erros_chuva_controle.csv", CONJUNTO, familia(manifests[0]))
    por_imagem = ler_csv(saida.with_name("erros_por_imagem.csv"))
    tide_csv = saida.with_name("erros_tide.csv")
    tide_antigo = ler_csv(tide_csv) if tide_csv.exists() else []

    linhas_todas, dap_linhas, repro = [], [], {}
    for m in manifests:
        pasta = run(m["run_id"])
        imagem, gt, dt, _ = carregar(pasta, m, CONJUNTO)
        _, ids, por_estrato = conjunto_e_estratos(imagem)
        todos = ids["chuva"] + ids["controle"]
        pos = {i: n for n, i in enumerate(todos)}

        run_tide, _ = rodar_tide(gt, dt, todos, LIMIAR_DESCARTE)
        c = contar(run_tide, todos)
        c["objetos_verdade"] = np.array([sum(1 for a in gt.imgToAnns[i] if not a["iscrowd"]) for i in todos])
        _, regras = base_da_run(m)
        for k in ("fora_da_avaliacao", "fora_no_fundo", "bird"):
            c[k] = np.zeros(len(todos), dtype=np.int64)
        for i, classe, lugar in onde_caem(pasta, json.loads(base_da_run(m)[0]["verdade"].read_text(encoding="utf-8"))):
            if i in pos and classe not in regras["para"]:
                c["fora_da_avaliacao"][pos[i]] += 1
                c["fora_no_fundo"][pos[i]] += lugar == "fundo"
                c["bird"][pos[i]] += classe == "bird"
        c["imagens"] = np.ones(len(todos), dtype=np.int64)

        # reproducao
        mine = {l["image_id"]: l for l in por_imagem if l["run_id"] == m["run_id"]}
        if not mine:
            raise SystemExit(f"{m['run_id']} nao esta no erros_por_imagem.csv: rode o decompor_erros.py antes")
        ref_miss = sum(int(mine[str(i)]["sem_caixa_pequeno"]) + int(mine[str(i)]["sem_caixa_medio_grande"])
                       for i in todos)
        ref_fundo = sum(int(mine[str(i)]["caixas_no_fundo_sem_equivalente"]) for i in todos)
        if (int(c["Miss"].sum()), int(c["fora_no_fundo"].sum())) != (ref_miss, ref_fundo):
            raise SystemExit(f"{m['run_id']}: Miss {c['Miss'].sum()} e fora_no_fundo {c['fora_no_fundo'].sum()} aqui "
                             f"contra {ref_miss} e {ref_fundo} no erros_por_imagem.csv")
        repro[m["run_id"]] = {"Miss_total": ref_miss, "fora_no_fundo_total": ref_fundo,
                              "contra": "erros_por_imagem.csv"}
        antigo = {l["recorte"]: l for l in tide_antigo if l["run_id"] == m["run_id"]}
        if antigo:  # todas as caixas, so na chuva, para bater com as n_* do erros_tide.csv
            run_todas, _ = rodar_tide(gt, dt, ids["chuva"], 0.0)
            c_todas = {k: len(run_todas.error_dict[cl]) for k, cl in TIPOS_TIDE.items()}
            for k, v in c_todas.items():
                if v != int(antigo["grupo=chuva"][f"n_{k}"]):
                    raise SystemExit(f"{m['run_id']}: {k} {v} com todas as caixas contra "
                                     f"{antigo['grupo=chuva'][f'n_{k}']} no erros_tide.csv")
            repro[m["run_id"]]["todas_as_caixas_na_chuva"] = c_todas
            for tipo in DAP:
                a, b = antigo["grupo=chuva"], antigo["grupo=controle"]
                dap_linhas.append({"run_id": m["run_id"], "detector": m["detector"],
                                   "preprocessamento": m["preprocessamento"], "tipo": f"dAP_{tipo}",
                                   "chuva": float(a[f"dAP_{tipo}"]), "controle": float(b[f"dAP_{tipo}"]),
                                   "diferenca": float(a[f"dAP_{tipo}"]) - float(b[f"dAP_{tipo}"]),
                                   "descritivo": "sem intervalo; dAP com todas as caixas da run"})
            for nome in ("AP50_tide",):
                dap_linhas.append({"run_id": m["run_id"], "detector": m["detector"],
                                   "preprocessamento": m["preprocessamento"], "tipo": nome,
                                   "chuva": float(antigo["grupo=chuva"][nome]),
                                   "controle": float(antigo["grupo=controle"][nome]),
                                   "diferenca": float(antigo["grupo=chuva"][nome]) - float(antigo["grupo=controle"][nome]),
                                   "descritivo": "sem intervalo; dAP com todas as caixas da run"})

        nc = len(ids["chuva"])
        cont = {"chuva": {k: v[:nc] for k, v in c.items()}, "controle": {k: v[nc:] for k, v in c.items()}}
        medidas = {t: (t, "imagens") for t in ORDEM}
        for l in bootstrap(imagem, ids, por_estrato, cont, medidas, args.reamostras, m["run_id"]):
            tipo = l.pop("medida")
            l["num_chuva"], l["num_controle"] = l.pop("num_chuva"), l.pop("num_controle")
            l["imagens_chuva"], l["imagens_controle"] = l.pop("den_chuva"), l.pop("den_controle")
            linhas_todas.append({"run_id": m["run_id"], "detector": m["detector"],
                                 "preprocessamento": m["preprocessamento"], "tipo": tipo, **l})
        print(f"{m['run_id']}: reproducao ok", flush=True)

    ids_run = {m["run_id"] for m in manifests}
    gravar_por_run(saida, linhas_todas, ids_run)
    if dap_linhas:
        gravar_por_run(saida.with_name("erros_dap_descritivo.csv"), dap_linhas, ids_run)
    gravar_origem(saida, "experimentos/analise/erros_chuva_controle.py", [m["run_id"] for m in manifests],
                  limiar_score=LIMIAR_DESCARTE, iou_positivo=0.5, iou_fundo=0.1, reproducao=repro,
                  normalizacao="por imagem: num = contagem do tipo, imagens = imagens do grupo",
                  unidades="chuva, controle e diferenca em erros por imagem; num em contagem; imagens em imagens; "
                           "diferenca = chuva menos controle; erros_dap_descritivo.csv em AP50 de 0 a 1, sem intervalo")
    for l in linhas_todas:
        if l["recorte"] == "grupo":
            inf, sup = l["diferenca_ic95"]
            print(f"{l['detector']:14} {l['tipo']:18} chuva {l['chuva']:6.3f} controle {l['controle']:6.3f} "
                  f"dif {l['diferenca']:+6.3f} [{inf:+6.3f}; {sup:+6.3f}] {marca(l, 1)}")
    print(saida.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
