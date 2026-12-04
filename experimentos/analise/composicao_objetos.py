"""A5a: o que o pareamento por cena e periodo nao cobre, so com rotulos.

Compara chuva e controle nos objetos das oito classes avaliadas, no
grupo e nos estratos de degradacao:

- fracao de objetos `occluded` e `truncated` (no total e por faixa de tamanho);
- objetos por imagem;
- faixa de tamanho (pequeno, medio, grande, pela area da caixa, como o COCO);
- mistura de classes (fracao de cada classe).

Os objetos sao os do avaliar.py: o arquivo COCO convertido do Scalabel
(`100k_labels_coco/bdd100k_val_coco.json`) passado por `montar_verdade`, com
rider fora da contagem (regiao ignorada) e traffic sign fora. Os atributos
vem desse mesmo arquivo; o script os confere contra os JSON do Scalabel e a
contagem de tamanho contra o composicao_tamanho_pareado.csv.

Bootstrap como o comparar_destino.py (1.000 reamostras, semente 42).
Nao depende de modelo: roda uma vez.

    python experimentos/analise/composicao_objetos.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analise.pareado_boot import (CONJUNTO, MEDIO, PEQUENO, bootstrap, conjunto_e_estratos,  # noqa: E402
                                  gravar_origem, gravar_por_run, ler_csv, marca)
from config.caminhos import REPO, TABELAS, labels, labels_coco  # noqa: E402
from deteccao.avaliar import REGRAS, montar_verdade  # noqa: E402

CLASSES = ("person", "car", "truck", "bus", "train", "motor", "bike", "traffic light")
FAIXAS = ("pequeno", "medio", "grande")
SAIDA = TABELAS / "pareado_3para1_sem_descarte" / "composicao_objetos.csv"


def faixa(area: float) -> str:
    """Pelo campo `area` do COCO, como o comparar_grupos.py (a area w*h da caixa difere em 1 objeto)."""
    return "pequeno" if area < PEQUENO else "medio" if area < MEDIO else "grande"


def contar(gt, ids: list[int]) -> dict:
    """Contagens por imagem, na ordem de `ids`."""
    nome = {c["id"]: c["name"] for c in gt.dataset["categories"]}
    pos = {i: n for n, i in enumerate(ids)}
    chaves = ["imagens", "objetos", *(f"{a}_{f}" for a in ("n", "ocl", "tr", "ocl_tr") for f in FAIXAS),
              *(f"classe_{c}" for c in CLASSES)]
    c = {k: np.zeros(len(ids), dtype=np.int64) for k in chaves}
    c["imagens"][:] = 1
    for a in gt.dataset["annotations"]:
        if a["iscrowd"] or a["image_id"] not in pos:
            continue
        n, f = pos[a["image_id"]], faixa(a["area"])
        c["objetos"][n] += 1
        c[f"n_{f}"][n] += 1
        c[f"ocl_{f}"][n] += bool(a["occluded"])
        c[f"tr_{f}"][n] += bool(a["truncated"])
        c[f"ocl_tr_{f}"][n] += bool(a["occluded"] or a["truncated"])
        c[f"classe_{nome[a['category_id']]}"][n] += 1
    return c


def somar_faixas(c: dict) -> dict:
    """Acrescenta os totais (`todos`) e `medio_grande` ao lado das tres faixas."""
    for a in ("n", "ocl", "tr", "ocl_tr"):
        c[f"{a}_medio_grande"] = c[f"{a}_medio"] + c[f"{a}_grande"]
        c[f"{a}_todos"] = c[f"{a}_pequeno"] + c[f"{a}_medio_grande"]
    return c


def medidas() -> dict:
    m = {}
    for f in ("todos", "pequeno", "medio_grande"):
        m["ocluidos", f] = (f"ocl_{f}", f"n_{f}")
        m["truncados", f] = (f"tr_{f}", f"n_{f}")
        m["ocluidos_ou_truncados", f] = (f"ocl_tr_{f}", f"n_{f}")
    m["objetos_por_imagem", "todos"] = ("objetos", "imagens")
    for f in FAIXAS:
        m["tamanho", f] = (f"n_{f}", "n_todos")
    for c in CLASSES:
        m["classe", c] = (f"classe_{c}", "n_todos")
    return m


def conferir_scalabel(gt, ids: list[int], imagem: dict) -> tuple[int, int, int]:
    """Recontagem independente nos JSON do Scalabel: objetos, ocluidos e truncados das 8 classes."""
    n = o = t = 0
    for i in ids:
        doc = json.loads((labels() / f"{Path(imagem[i]['file_name']).stem}.json").read_text(encoding="utf-8"))
        for fr in doc.get("frames") or []:
            for obj in fr.get("objects") or []:
                b = obj.get("box2d")
                if b is None or obj["category"] not in CLASSES or b["x2"] - b["x1"] <= 0 or b["y2"] - b["y1"] <= 0:
                    continue
                at = obj.get("attributes") or {}
                n += 1
                o += bool(at.get("occluded"))
                t += bool(at.get("truncated"))
    return n, o, t


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--reamostras", type=int, default=1000)
    args = p.parse_args()

    imagem, ids, por_estrato = conjunto_e_estratos()
    todos = ids["chuva"] + ids["controle"]
    doc = json.loads(labels_coco().read_text(encoding="utf-8"))
    gt = montar_verdade(doc, set(imagem), REGRAS["BDD100K"])
    c = somar_faixas(contar(gt, todos))
    nc = len(ids["chuva"])
    cont = {"chuva": {k: v[:nc] for k, v in c.items()}, "controle": {k: v[nc:] for k, v in c.items()}}

    # conferencias
    erros = []
    n_scalabel, o_scalabel, t_scalabel = conferir_scalabel(gt, todos, imagem)
    n_aqui, o_aqui, t_aqui = (int(c[k].sum()) for k in ("n_todos", "ocl_todos", "tr_todos"))
    if (n_scalabel, o_scalabel, t_scalabel) != (n_aqui, o_aqui, t_aqui):
        erros.append(f"Scalabel {n_scalabel}/{o_scalabel}/{t_scalabel} contra COCO {n_aqui}/{o_aqui}/{t_aqui} "
                     "(objetos, ocluidos, truncados)")
    antigo = {(l["grupo"], l["recorte"]): l for l in ler_csv(SAIDA.with_name("composicao_tamanho_pareado.csv"))}
    for g in ("chuva", "controle"):
        a = antigo[g, "grupo"]
        esperado = (int(a["caixas"]), int(a["pequeno"]), int(a["medio"]), int(a["grande"]))
        obtido = tuple(int(cont[g][k].sum()) for k in ("n_todos", "n_pequeno", "n_medio", "n_grande"))
        if esperado != obtido:
            erros.append(f"{g}: {obtido} aqui contra {esperado} no composicao_tamanho_pareado.csv")
    if erros:
        raise SystemExit("conferencia falhou: " + "; ".join(erros))

    linhas = []
    for l in bootstrap(imagem, ids, por_estrato, cont, {f"{a}|{b}": v for (a, b), v in medidas().items()},
                       args.reamostras, "composicao"):
        atributo, f = l.pop("medida").split("|")
        linhas.append({"atributo": atributo, "faixa_ou_classe": f, **l})
    # a coluna 'run_id' nao existe aqui: a tabela e' do conjunto, nao de uma run
    gravar_por_run(SAIDA, [{"run_id": "rotulos", **l} for l in linhas], {"rotulos"})
    gravar_origem(SAIDA, "experimentos/analise/composicao_objetos.py", ["rotulos"],
                  reamostras=args.reamostras, limiar_score=None, fonte_dos_rotulos=labels_coco().name,
                  conferencias={"scalabel_objetos_ocluidos_truncados": [n_scalabel, o_scalabel, t_scalabel],
                                "composicao_tamanho_pareado": "chuva e controle batem"},
                  unidades="fracoes de 0 a 1 dos objetos das oito classes avaliadas; objetos_por_imagem em objetos; "
                           "diferenca = chuva menos controle; num e den em contagem")
    for l in linhas:
        if l["recorte"] == "grupo" and l["atributo"] != "classe":
            inf, sup = l["diferenca_ic95"]
            print(f"{l['atributo']:22} {l['faixa_ou_classe']:13} chuva {l['chuva']:.4f} controle {l['controle']:.4f} "
                  f"dif {l['diferenca']:+.4f} [{inf:+.4f}; {sup:+.4f}] {marca(l, 1)}")
    print(SAIDA.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
