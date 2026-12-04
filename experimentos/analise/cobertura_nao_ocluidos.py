"""A5b: cobertura, chuva menos controle, so nos objetos nao ocluidos.

A queda de cobertura dos medios e grandes na chuva pode vir de a chuva ter mais
objetos ocluidos? Aqui a cobertura (objetos achados / objetos) e' recontada com a
verdade restrita:

- `inteira`: todos os objetos. Tem de reproduzir a cobertura do
  precisao_chuva_controle.csv; se nao bater, o script para;
- `nao_ocluidos`: so objetos com occluded = false;
- `nao_ocluidos_nao_truncados`: occluded = false e truncated = false.

O casamento caixa-objeto e' um so, com a verdade inteira e as regras de classe
do avaliar.py (COCO para as 8 classes do BDD100K), como no comparar_precisao.py.
Objeto ocluido ou truncado sai do denominador e dos achados; o casamento nao e'
refeito sem eles, para que uma caixa continue explicando o objeto que explicava.
Corte de score 0,3 nos detectores; no LocateAnything, todas as caixas (score 1).
So cobertura: precisao nao e' medida aqui, porque as caixas sobre objetos
excluidos contariam como erro.

Faixas pela area w x h da caixa da verdade (pequeno < 32^2), como o
comparar_precisao.py. Bootstrap igual ao do comparar_destino.py.

    python experimentos/analise/cobertura_nao_ocluidos.py <run_id> [<run_id> ...]

As runs de um comando tem de ser da mesma familia. A tabela fica na pasta
da familia; rodar uma run nova troca so as linhas dela.
"""

import argparse
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analise.pareado_boot import (CONJUNTO, PEQUENO, bootstrap, conjunto_e_estratos, gravar_origem,  # noqa: E402
                                  gravar_por_run, ler_csv, marca)
from config.caminhos import REPO, run, tabela  # noqa: E402
from deteccao.avaliar import LIMIAR_DESCARTE, carregar, conferir_familia, familia  # noqa: E402
import json  # noqa: E402

IOU = 0.5
FAIXAS = ("todos", "pequeno", "medio_grande")
VERSOES = {"inteira": lambda a: True,
           "nao_ocluidos": lambda a: not a["occluded"],
           "nao_ocluidos_nao_truncados": lambda a: not a["occluded"] and not a["truncated"]}
TOLERANCIA, TOLERANCIA_EMPATE = 6e-5, 5e-4


def faixa(area: float) -> str:
    return "pequeno" if area < PEQUENO else "medio_grande"


def contar(gt, dt, ids: list[int]) -> dict:
    """Objetos e achados de cada imagem, por versao da verdade e faixa. Mesmo casamento do comparar_precisao.contar."""
    e = COCOeval(gt, dt, "bbox")
    e.params.imgIds = ids
    e.params.iouThrs = np.array([IOU])
    e.params.areaRng = [[0, 1e10]]
    e.params.areaRngLbl = ["todos"]
    e.params.maxDets = [100]
    with redirect_stdout(io.StringIO()):
        e.evaluate()
    pos = {i: n for n, i in enumerate(ids)}
    c = {(k, v, f): np.zeros(len(ids), dtype=np.int64) for k in ("objetos", "achados") for v in VERSOES
         for f in FAIXAS}
    for r in e.evalImgs:
        if r is None:
            continue
        n = pos[r["image_id"]]
        for gid, ignorado, casado in zip(r["gtIds"], r["gtIgnore"], r["gtMatches"][0]):
            if ignorado:
                continue
            a = gt.anns[gid]
            for v, regra in VERSOES.items():
                if regra(a):
                    for f in ("todos", faixa(a["bbox"][2] * a["bbox"][3])):
                        c["objetos", v, f][n] += 1
                        c["achados", v, f][n] += casado > 0
    return {f"{k}|{v}|{f}": x for (k, v, f), x in c.items()}


def conferir(linhas: list[dict], run_id: str, antigas: list[dict], com_empate: bool) -> None:
    """A versao `inteira` tem de bater com a cobertura do precisao_chuva_controle.csv."""
    esperado = {(l["run_id"], l["recorte"], l["faixa"]): l for l in antigas if l["medida"] == "cobertura"}
    tol = TOLERANCIA_EMPATE if com_empate else TOLERANCIA
    for l in linhas:
        if l["versao"] != "inteira":
            continue
        e = esperado[run_id, l["recorte"], l["faixa"]]
        if (int(e["objetos_chuva"]) != l["den_chuva"] or int(e["acertos_chuva"]) != l["num_chuva"]
                or (l["recorte"] == "grupo" and (int(e["objetos_controle"]) != l["den_controle"]
                                                 or int(e["acertos_controle"]) != l["num_controle"]))):
            raise SystemExit(f"{run_id} {l['recorte']} {l['faixa']}: contagens {l['num_chuva']}/{l['den_chuva']} "
                             f"aqui contra {e['acertos_chuva']}/{e['objetos_chuva']} no precisao_chuva_controle.csv")
        for k in ("chuva", "controle", "diferenca"):
            for sufixo, valor in (("", l[k]), ("_ic95_inf", l[f"{k}_ic95"][0]), ("_ic95_sup", l[f"{k}_ic95"][1])):
                if abs(float(e[k + sufixo]) - valor) > tol:
                    raise SystemExit(f"{run_id} {l['recorte']} {l['faixa']} {k}{sufixo}: {valor:.5f} aqui contra "
                                     f"{e[k + sufixo]} no precisao_chuva_controle.csv")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run_ids", nargs="+", help="run_id de resultados/runs/")
    p.add_argument("--reamostras", type=int, default=1000)
    args = p.parse_args()

    manifests = [json.loads((run(r) / "manifest.json").read_text(encoding="utf-8")) for r in args.run_ids]
    conferir_familia(manifests)
    saida = tabela("cobertura_nao_ocluidos.csv", CONJUNTO, familia(manifests[0]))
    arquivo_precisao = saida.with_name("precisao_chuva_controle.csv")
    if not arquivo_precisao.exists():
        raise SystemExit(f"{arquivo_precisao.name} nao existe em {arquivo_precisao.parent}: sem ele nao ha "
                         "reproducao da cobertura")
    antigas = ler_csv(arquivo_precisao)

    linhas_todas, repro = [], {}
    for m in manifests:
        imagem, gt, dt, _ = carregar(run(m["run_id"]), m, CONJUNTO)
        _, ids, por_estrato = conjunto_e_estratos(imagem)
        no_corte = [dict(d) for d in dt.dataset["annotations"] if d["score"] >= LIMIAR_DESCARTE]
        com_empate = len({d["score"] for d in no_corte}) == 1
        with redirect_stdout(io.StringIO()):
            dt = gt.loadRes(no_corte)
        todos = ids["chuva"] + ids["controle"]
        c = contar(gt, dt, todos)
        nc = len(ids["chuva"])
        cont = {"chuva": {k: v[:nc] for k, v in c.items()}, "controle": {k: v[nc:] for k, v in c.items()}}
        medidas = {f"{v}|{f}": (f"achados|{v}|{f}", f"objetos|{v}|{f}") for v in VERSOES for f in FAIXAS}
        linhas = []
        for l in bootstrap(imagem, ids, por_estrato, cont, medidas, args.reamostras, m["run_id"]):
            v, f = l.pop("medida").split("|")
            linhas.append({"run_id": m["run_id"], "detector": m["detector"], "preprocessamento": m["preprocessamento"],
                           "versao": v, "faixa": f, "medida": "cobertura", **l})
        conferir(linhas, m["run_id"], antigas, com_empate)
        repro[m["run_id"]] = "cobertura da versao inteira igual a do precisao_chuva_controle.csv"
        linhas_todas += linhas
        print(f"{m['run_id']}: {len(no_corte)} caixas no corte, reproducao ok", flush=True)

    gravar_por_run(saida, linhas_todas, {m["run_id"] for m in manifests})
    gravar_origem(saida, "experimentos/analise/cobertura_nao_ocluidos.py", [m["run_id"] for m in manifests],
                  limiar_score=LIMIAR_DESCARTE, iou=IOU, reproducao=repro,
                  versoes="inteira; nao_ocluidos (occluded = false); nao_ocluidos_nao_truncados",
                  casamento="um so, com a verdade inteira; os objetos excluidos saem do denominador e dos achados",
                  unidades="cobertura em fracao de 0 a 1; num = objetos achados, den = objetos; diferenca = chuva "
                           "menos controle")
    for l in linhas_todas:
        if l["recorte"] == "grupo" and l["faixa"] != "pequeno":
            inf, sup = (100 * x for x in l["diferenca_ic95"])
            print(f"{l['detector']:14} {l['versao']:27} {l['faixa']:12} chuva {100 * l['chuva']:5.1f} controle "
                  f"{100 * l['controle']:5.1f} dif {100 * l['diferenca']:+5.1f} [{inf:+5.1f}; {sup:+5.1f}] "
                  f"{marca(l)}")
    print(saida.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
