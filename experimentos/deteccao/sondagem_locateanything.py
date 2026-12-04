"""Le a sondagem do LocateAnything: caixas, contagem por folha e figuras.

O Colab (experimentos/notebooks/sondar_locateanything.py) grava so' o texto que
o modelo gerou. Este script le esse texto, conta os erros de cada folha do
mesmo jeito que as folhas dos casos extremos contam os dos tres detectores, e
desenha as caixas.

Formato do texto, conferido na saida da sondagem: cada classe vem como
<ref>classe</ref>, seguida das caixas dela, <box><x1><y1><x2><y2></box>, com
coordenadas de 0 a 1000 na largura e na altura da imagem (parse_boxes do model
card), ou de <box>None</box> quando nao ha instancia. O script recusa texto com
qualquer outra coisa.

A conta:
- o modelo nao da' score por caixa, entao toda caixa entra, como se tivesse
  score 1. Os detectores entram com score a partir de 0,3, como nas folhas;
- objetos medios e grandes sem caixa e caixas no fundo, pelo decompor_erros.py
  (TIDE, IoU de 0,5 para achar e menor que 0,1 com toda a verdade para o fundo),
  com as regras de classe do avaliar.py;
- antes de contar, a mesma conta e' refeita nas runs dos tres detectores
  usadas nas folhas e tem de bater com o casos_extremos.csv.

Sao 24 imagens escolhidas pelos erros dos tres detectores: a contagem e'
descritiva, fora da lente e das tabelas de mAP.

    python experimentos/deteccao/sondagem_locateanything.py <pasta baixada do Colab>

A pasta baixada vai para resultados/sondagens/<sondagem_id>/, com o
predictions.json (as caixas lidas) e o contagens.csv. As figuras ficam em
resultados/figuras/sondagem_locateanything/, fora do git (imagens do BDD100K).
"""

import argparse
import csv
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CONJUNTOS, FIGURAS, REPO, RUNS, SONDAGENS, base, tabela  # noqa: E402
from deteccao.avaliar import base_da_run, carregar, git, sha256  # noqa: E402
from deteccao.coco import NOMES_COCO  # noqa: E402
from deteccao.decompor_erros import decompor, onde_caem, por_imagem  # noqa: E402
from deteccao.folhas_casos import DETECTORES, predicoes_por_imagem  # noqa: E402
from deteccao.ver_imagem import caixas_da_verdade, desenhar  # noqa: E402

CONJUNTO = "pareado_completo_3para1.csv"
# as runs sem deraining de que sairam as folhas (resultados/tabelas/pareado_completo_3para1/erros_por_imagem.csv)
RUNS_FOLHAS = ["20261028-0937-yolo11n-pareado_completo_3para1-baseline",
               "20261028-0944-efficientdet-pareado_completo_3para1-baseline",
               "20261028-0956-fasterrcnn-pareado_completo_3para1-baseline"]
CAMPOS = ("n_medio_grande", "sem_caixa_medio_grande", "caixas_no_fundo")
SAIDA_FIGURAS = FIGURAS / "sondagem_locateanything"
PADRAO = re.compile(r"<ref>([^<]*)</ref>|<box>(?:<(\d+)><(\d+)><(\d+)><(\d+)>|None)</box>")
FIM = "<|im_end|>"
ID_COCO = {n: c for c, n in NOMES_COCO.items()}


def ler_caixas(texto: str, largura: int, altura: int, classes: list[str]) -> list[tuple[int, float, float, float, float]]:
    """(id COCO, x, y, w, h) de cada caixa do texto, em pixels."""
    if not texto.endswith(FIM) or PADRAO.sub("", texto[: -len(FIM)]):
        raise SystemExit(f"texto fora do formato esperado: {PADRAO.sub('', texto)[:200]!r}")
    classe, caixas = None, []
    for m in PADRAO.finditer(texto):
        if m.group(1) is not None:
            classe = m.group(1)
            if classe not in classes:
                raise SystemExit(f"classe fora do prompt: {classe!r}")
            continue
        if m.group(2) is None:
            continue  # <box>None</box>: nenhuma instancia da classe
        if classe is None:
            raise SystemExit("caixa antes de qualquer classe")
        x1, y1, x2, y2 = (int(g) for g in m.groups()[1:])
        x1, x2 = x1 / 1000 * largura, x2 / 1000 * largura
        y1, y2 = y1 / 1000 * altura, y2 / 1000 * altura
        caixas.append((ID_COCO[classe], x1, y1, x2 - x1, y2 - y1))
    return caixas


def contar(pasta: Path, ids: list[int]) -> dict[int, dict]:
    """Contagem de cada imagem, como no erros_por_imagem.csv, so' para as imagens pedidas."""
    conjunto = CONJUNTOS / CONJUNTO
    with open(conjunto, encoding="utf-8") as f:
        n = sum(1 for _ in csv.DictReader(f))
    manifest = {"subconjunto": CONJUNTO, "subconjunto_sha256": sha256(conjunto), "n_imagens": n}
    _, gt, dt, _ = carregar(pasta, manifest)
    b, regras = base_da_run(manifest)
    _, _, objetos_03 = decompor(gt, dt, ids)
    lugares = onde_caem(pasta, json.loads(b["verdade"].read_text(encoding="utf-8")))
    return {i: {k: c[k] for k in CAMPOS} for i, c in por_imagem(objetos_03, lugares, regras, ids).items()}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("baixada", type=Path, help="pasta da sondagem baixada do Drive")
    args = p.parse_args()

    manifest = json.loads((args.baixada / "manifest_sondagem.json").read_text(encoding="utf-8"))
    if manifest["status"] != "concluida" or manifest["limite_teste"]:
        raise SystemExit("a sondagem nao esta completa")
    pasta = SONDAGENS / manifest["sondagem_id"]
    pasta.mkdir(parents=True, exist_ok=False)
    for nome in ("manifest_sondagem.json", "respostas.json"):
        shutil.copy(args.baixada / nome, pasta / nome)
    respostas = json.loads((pasta / "respostas.json").read_text(encoding="utf-8"))

    with open(tabela("casos_extremos.csv", CONJUNTO), encoding="utf-8") as f:
        casos = {int(l["folha"]): l for l in csv.DictReader(f)}
    if [r["folha"] for r in respostas] != sorted(casos) or any(
            int(casos[r["folha"]]["image_id"]) != r["image_id"] for r in respostas):
        raise SystemExit("as imagens da sondagem nao sao as folhas do casos_extremos.csv")
    if not all(r["iguais"] for r in respostas):
        raise SystemExit("as duas execucoes deram textos diferentes em alguma imagem")
    ids = [r["image_id"] for r in respostas]

    # a conta, refeita nas runs das folhas, tem de bater com o casos_extremos.csv
    for run_id in RUNS_FOLHAS:
        detector = json.loads((RUNS / run_id / "manifest.json").read_text(encoding="utf-8"))["detector"]
        refeita = contar(RUNS / run_id, ids)
        for r in respostas:
            gravada = {k: int(casos[r["folha"]][f"{k}_{detector}"]) for k in CAMPOS}
            if refeita[r["image_id"]] != gravada:
                raise SystemExit(f"{detector}, folha {r['folha']}: conta refeita {refeita[r['image_id']]}, "
                                 f"casos_extremos.csv {gravada}")
        print(f"conta conferida contra o casos_extremos.csv: {detector}")

    predicoes, sem_area = [], 0
    for r in respostas:
        for c, x, y, w, h in ler_caixas(r["respostas"][0], r["largura"], r["altura"], manifest["classes"]):
            sem_area += not (w > 0 and h > 0)
            if w > 0 and h > 0:
                predicoes.append({"image_id": r["image_id"], "category_id": c,
                                  "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)], "score": 1.0})
    (pasta / "predictions.json").write_text(json.dumps(predicoes), encoding="utf-8")
    conta = contar(pasta, ids)

    linhas = []
    for r in respostas:
        c = casos[r["folha"]]
        linha = {"folha": r["folha"], "file_name": r["file_name"], "image_id": r["image_id"], "grupo": r["grupo"],
                 "estrato": r["estrato"], "caixas_locateanything": sum(d["image_id"] == r["image_id"] for d in predicoes),
                 **{f"{k}_locateanything": v for k, v in conta[r["image_id"]].items() if k != "n_medio_grande"},
                 "n_medio_grande": int(c["n_medio_grande_yolo11n"])}
        for det in DETECTORES:
            linha.update({f"{k}_{det}": int(c[f"{k}_{det}"]) for k in CAMPOS if k != "n_medio_grande"})
        assert conta[r["image_id"]]["n_medio_grande"] == linha["n_medio_grande"]
        linhas.append(linha)
    with open(pasta / "contagens.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    # figuras: o LocateAnything e os tres detectores, no estilo das folhas
    b = base(CONJUNTO)
    doc = json.loads(b["verdade"].read_text(encoding="utf-8"))
    runs = {run_id: (RUNS / run_id, json.loads((RUNS / run_id / "manifest.json").read_text(encoding="utf-8")))
            for run_id in RUNS_FOLHAS}
    dos_detectores = predicoes_por_imagem(runs, set(ids))
    SAIDA_FIGURAS.mkdir(parents=True, exist_ok=True)
    for r in respostas:
        i = r["image_id"]
        bgr = cv2.imread(str(b["imagens"] / r["file_name"]))
        verdade = caixas_da_verdade(doc, i)
        la = [(d["category_id"], *d["bbox"], None) for d in predicoes if d["image_id"] == i]
        painel = desenhar(bgr, verdade, la, "LocateAnything-3B, todas as caixas (sem score)")
        paineis = [painel] + [desenhar(bgr, verdade, dos_detectores[d][i], f"{nome} (pesos COCO), score >= 0.3")
                              for d, nome in DETECTORES.items()]
        cabecalho = f"{r['folha']:02d}  {r['file_name']}  {r['estrato']}"
        cv2.rectangle(paineis[0], (0, 0), (paineis[0].shape[1], 30), (0, 0, 0), -1)
        cv2.putText(paineis[0], cabecalho, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        stem = f"{r['folha']:02d}-{Path(r['file_name']).stem}"
        folha = cv2.vconcat([cv2.hconcat(paineis[:2]), cv2.hconcat(paineis[2:])])
        cv2.imwrite(str(SAIDA_FIGURAS / f"{stem}.jpg"), folha, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(SAIDA_FIGURAS / f"{stem}-locateanything.jpg"), painel, [cv2.IMWRITE_JPEG_QUALITY, 92])

    origem = {"gerado_em": datetime.now().isoformat(timespec="seconds"),
              "script": Path(__file__).resolve().relative_to(REPO).as_posix(),
              "commit_codigo": git("rev-parse", "HEAD"), "runs_das_folhas": RUNS_FOLHAS,
              "n_caixas_locateanything": len(predicoes), "caixas_sem_area_descartadas": sem_area}
    (pasta / "contagens.json").write_text(json.dumps(origem, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(predicoes)} caixas em {len(respostas)} imagens; tabela em {(pasta / 'contagens.csv').relative_to(REPO)}")
    print(f"figuras em {SAIDA_FIGURAS.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
