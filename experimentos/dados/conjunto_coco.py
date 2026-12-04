"""Monta o conjunto coco_val2017: as 5.000 imagens do COCO val2017, em ordem de id.

Serve so para conferir o pipeline contra o mAP publicado dos tres detectores.
Nao e' base do estudo.

Antes de gravar, le cada imagem com o cv2.imread, como o inferir.py, e confere o
tamanho contra o do instances_val2017.json. Se o cv2 girar uma imagem pela
orientacao EXIF, as caixas previstas sairiam num referencial diferente do da
verdade, e o mAP cairia sem erro nenhum aparecer.

    python experimentos/dados/conjunto_coco.py
"""

import csv
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CONJUNTO_COCO, CONJUNTOS, base  # noqa: E402


def main() -> int:
    b = base(CONJUNTO_COCO)
    destino = CONJUNTOS / f"{CONJUNTO_COCO}.csv"
    if destino.exists():
        raise SystemExit(f"{destino.name} ja existe: o conjunto e' congelado, nao se regrava")

    doc = json.loads(b["verdade"].read_text(encoding="utf-8"))
    imagens = sorted(doc["images"], key=lambda i: i["id"])
    divergentes = []
    for k, img in enumerate(imagens, 1):
        quadro = cv2.imread(str(b["imagens"] / img["file_name"]))
        if quadro is None:
            raise SystemExit(f"nao consegui ler {img['file_name']}")
        if quadro.shape[:2] != (img["height"], img["width"]):
            divergentes.append(f"{img['file_name']}: cv2 {quadro.shape[1]}x{quadro.shape[0]}, "
                               f"verdade {img['width']}x{img['height']}")
        if k % 1000 == 0:
            print(f"  {k}/{len(imagens)} imagens conferidas")
    if divergentes:
        raise SystemExit("tamanho lido difere da verdade:\n  " + "\n  ".join(divergentes))

    with open(destino, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "file_name"], lineterminator="\n")
        w.writeheader()
        w.writerows({"image_id": i["id"], "file_name": i["file_name"]} for i in imagens)
    print(f"{len(imagens)} imagens -> {destino.relative_to(CONJUNTOS.parents[1])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
