"""Figura da Discussao: o que a gota na lente faz no detector e no filtro.

Tres recortes lado a lado, todos de imagens do so gota, sem texto na imagem (o
texto vai na legenda do .tex, em portugues e em ingles):

(a) gotas contra o ceu que o Faster R-CNN com pesos do COCO marcou como
    passaro, na imagem `b2156f8e-72e1547c.jpg` (image_id 147 da run). Caixas da
    classe `bird` com score a partir de 0,3, o corte das caixas finais,
    da run que alimenta as tabelas das 625. Sao 20 caixas, com score de 0,30 a
    0,63. `bird` nao e' classe do BDD100K, entao essas caixas nao
    entram em nenhuma medida: o painel so ilustra o mecanismo. As caixas sao
    desenhadas depois da ampliacao, com traco fino, para nao cobrir a gota.
(b) e (c) o mesmo recorte de `c11a0015-fc7c0b35.jpg` (folha 10 dos casos
    extremos) antes e depois da nitidez. O recorte e' o da
    figura_nitidez.py: a janela onde o filtro mais mexeu entre as que contem o
    centro de um objeto medio ou grande. Ampliado por vizinho mais proximo,
    para nao confundir o realce do filtro com o da ampliacao.

O uso de imagem do BDD100K no artigo depende da licenca.

    python experimentos/dados/figura_gota.py
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import ARTIGO, RESULTADOS, imagens, labels_coco  # noqa: E402
from dados.figura_nitidez import JANELA, escolher_recorte  # noqa: E402
from deteccao import filtros  # noqa: E402

RUN = "20261028-0956-fasterrcnn-pareado_completo_3para1-baseline"
PASSAROS_ID, PASSAROS = 147, "b2156f8e-72e1547c.jpg"
NITIDEZ = "c11a0015-fc7c0b35.jpg"
BIRD, CORTE = 16, 0.3  # id COCO de `bird`; corte das caixas finais
LARANJA = (52, 104, 235)  # BGR do laranja da Figura 3
MARGEM = 40  # pixels em volta das caixas no recorte dos passaros
ALTURA, VAO = 480, 12  # altura de cada painel na figura; pixels brancos entre eles


def ler(arquivo: str) -> np.ndarray:
    img = cv2.imread(str(imagens("val") / arquivo))
    if img is None:
        raise SystemExit(f"nao consegui ler {arquivo}")
    return img


def passaros() -> np.ndarray:
    predicoes = json.loads((RESULTADOS / "runs" / RUN / "predictions.json").read_text(encoding="utf-8"))
    caixas = [p for p in predicoes
              if p["image_id"] == PASSAROS_ID and p["category_id"] == BIRD and p["score"] >= CORTE]
    original = ler(PASSAROS)
    alt, larg = original.shape[:2]
    x0 = max(0, int(min(p["bbox"][0] for p in caixas)) - MARGEM)
    y0 = max(0, int(min(p["bbox"][1] for p in caixas)) - MARGEM)
    x1 = min(larg, int(max(p["bbox"][0] + p["bbox"][2] for p in caixas)) + MARGEM)
    y1 = min(alt, int(max(p["bbox"][1] + p["bbox"][3] for p in caixas)) + MARGEM)
    escala = ALTURA / (y1 - y0)
    painel = cv2.resize(original[y0:y1, x0:x1], (round((x1 - x0) * escala), ALTURA),
                        interpolation=cv2.INTER_CUBIC)
    for p in caixas:
        x, y, w, h = p["bbox"]
        a = (round((x - x0) * escala), round((y - y0) * escala))
        b = (round((x + w - x0) * escala), round((y + h - y0) * escala))
        cv2.rectangle(painel, a, b, LARANJA, 2, cv2.LINE_AA)
    scores = sorted(p["score"] for p in caixas)
    print(f"(a) {len(caixas)} caixas bird, score de {scores[0]:.2f} a {scores[-1]:.2f}; "
          f"recorte x {x0}-{x1}, y {y0}-{y1}")
    return painel


def nitidez() -> list[np.ndarray]:
    verdade = json.loads(labels_coco().read_text(encoding="utf-8"))
    image_id = next(i["id"] for i in verdade["images"] if i["file_name"] == NITIDEZ)
    caixas = [a["bbox"] for a in verdade["annotations"] if a["image_id"] == image_id]
    original = ler(NITIDEZ)
    filtrada = filtros.aplicar(original, "nitidez", None)
    y = lambda m: cv2.cvtColor(m, cv2.COLOR_BGR2YCrCb)[..., 0].astype(np.int16)  # noqa: E731
    x0, y0 = escolher_recorte(y(filtrada) - y(original), caixas)
    jw, jh = JANELA
    tamanho = (round(jw * ALTURA / jh), ALTURA)
    print(f"(b, c) recorte x {x0}-{x0 + jw}, y {y0}-{y0 + jh}")
    return [cv2.resize(m[y0:y0 + jh, x0:x0 + jw], tamanho, interpolation=cv2.INTER_NEAREST)
            for m in (original, filtrada)]


def main() -> int:
    paineis = [passaros(), *nitidez()]
    vao = np.full((ALTURA, VAO, 3), 255, np.uint8)
    linha = [paineis[0]]
    for p in paineis[1:]:
        linha += [vao, p]
    saida = ARTIGO / "figuras" / "gota_detector_filtro.jpg"
    saida.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(saida), np.hstack(linha), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(saida)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
