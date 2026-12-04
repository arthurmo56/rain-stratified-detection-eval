"""Desenha caixas de um arquivo COCO sobre as imagens, para conferir com o olho.

Existe porque erro de formato de caixa ou de mapeamento de classe nao aparece em
tabela de mAP: ele produz um numero plausivel e errado. A unica defesa barata e'
olhar. Serve tanto para a verdade convertida quanto, depois, para a predicao de
um detector.

    python experimentos/dados/desenhar_caixas.py <arquivo_coco> --n 3 --split val

Com --predicoes, desenha por cima da verdade (verde) as caixas de um detector
(magenta), com classe COCO e score, so as de score acima de --limiar:

    python experimentos/dados/desenhar_caixas.py <verdade_coco> --predicoes <run>/predictions.json

Imagens de outra base (o COCO val2017 da conferencia do pipeline) vem de --imagens:

    python experimentos/dados/desenhar_caixas.py ../coco/annotations/instances_val2017.json \\
        --imagens ../coco/val2017 --predicoes <run>/predictions.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import FIGURAS, SPLIT_AVALIACAO, imagens  # noqa: E402
from deteccao.coco import NOMES_COCO  # noqa: E402

COR = (60, 220, 60)
COR_PREDICAO = (255, 0, 255)


def caixa(quadro, bbox, rotulo, cor, espessura, embaixo=False):
    """Caixa COCO (x, y, w, h) com o rotulo em cima, ou embaixo para nao cobrir outro rotulo."""
    x, y, w, h = bbox
    cv2.rectangle(quadro, (int(x), int(y)), (int(x + w), int(y + h)), cor, espessura)
    posicao = (int(x), min(int(y + h) + 13, quadro.shape[0] - 3)) if embaixo else (int(x), max(int(y) - 5, 12))
    # contorno escuro para o texto ler sobre ceu claro e sobre asfalto
    cv2.putText(quadro, rotulo, posicao, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(quadro, rotulo, posicao, cv2.FONT_HERSHEY_SIMPLEX, 0.45, cor, 1, cv2.LINE_AA)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("coco")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--split", default=SPLIT_AVALIACAO)
    p.add_argument("--imagens", default=None, help="pasta das imagens, se nao forem do BDD100K")
    p.add_argument("--saida", default=None)
    p.add_argument("--predicoes", default=None, help="predictions.json de uma run, formato COCO")
    p.add_argument("--limiar", type=float, default=0.3, help="score minimo das predicoes desenhadas")
    args = p.parse_args()

    doc = json.loads(Path(args.coco).read_text(encoding="utf-8"))
    nome_cat = {c["id"]: c["name"] for c in doc["categories"]}

    por_imagem = defaultdict(list)
    for ann in doc["annotations"]:
        por_imagem[ann["image_id"]].append(ann)

    escolhidas = doc["images"]
    predito = defaultdict(list)
    if args.predicoes:
        for pred in json.loads(Path(args.predicoes).read_text(encoding="utf-8")):
            predito[pred["image_id"]].append(pred)
        por_id = {img["id"]: img for img in doc["images"]}
        escolhidas = [por_id[i] for i in predito]  # na ordem em que o detector rodou

    padrao = Path(args.predicoes).parent / "caixas" if args.predicoes else FIGURAS / "smoke_conversao"
    saida = Path(args.saida) if args.saida else padrao
    saida.mkdir(parents=True, exist_ok=True)

    for img in escolhidas[: args.n]:
        caminho = (Path(args.imagens) if args.imagens else imagens(args.split)) / img["file_name"]
        quadro = cv2.imread(str(caminho))
        if quadro is None:
            print(f"  nao consegui ler {caminho}")
            continue

        altura, largura = quadro.shape[:2]
        if (largura, altura) != (img["width"], img["height"]):
            print(f"  ATENCAO: {img['file_name']} e' {largura}x{altura}, "
                  f"o COCO diz {img['width']}x{img['height']}")

        for ann in por_imagem[img["id"]]:
            caixa(quadro, ann["bbox"], nome_cat[ann["category_id"]], COR, 2)
        acima = [q for q in predito[img["id"]] if q["score"] >= args.limiar]
        for q in acima:
            rotulo = f"{NOMES_COCO[q['category_id']]} {q['score']:.2f}"
            caixa(quadro, q["bbox"], rotulo, COR_PREDICAO, 1)

        destino = saida / img["file_name"]
        cv2.imwrite(str(destino), quadro)
        extra = f", {len(acima)} predicoes com score >= {args.limiar}" if args.predicoes else ""
        print(f"  {destino.name}: {len(por_imagem[img['id']])} caixas{extra}, "
              f"{largura}x{altura}" + (f", clima={img['weather']}, hora={img['timeofday']}" if "weather" in img else ""))

    print(f"\nabra: {saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
