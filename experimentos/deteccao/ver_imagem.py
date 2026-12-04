"""Roda um detector numa imagem e desenha a verdade e as caixas preditas.

Ferramenta de demonstracao e de estudo de casos. Nao e' run: nao
gera manifest nem entra em tabela. Serve para olhar o que o detector marca e o
que ele toma por objeto.

    python experimentos/deteccao/ver_imagem.py c595de6c-1fe5d3df
    python experimentos/deteccao/ver_imagem.py c595de6c-1fe5d3df --detector fasterrcnn --limiar 0.5
    python experimentos/deteccao/ver_imagem.py C:/caminho/da/foto.jpg

Com o nome de uma imagem da val do BDD100K, desenha tambem a verdade. Com o
caminho de qualquer outra imagem, so as predicoes. As figuras ficam em
resultados/figuras/ver_imagem/, fora do git (a licenca do BDD100K nao deixa
redistribuir as imagens), e abrem sozinhas no visualizador do sistema.

Cores, com as regras de classe da avaliacao:
- verde: verdade que entra no mAP, rotulo embaixo da caixa;
- cinza: verdade fora do mAP (traffic sign) ou regiao ignorada (rider);
- magenta: predicao de classe com equivalente no BDD100K, rotulo em cima;
- laranja: predicao de classe sem equivalente, como as gotas marcadas como
  bird. O mAP nao a ve.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import FIGURAS, REPO, imagens, labels_coco  # noqa: E402
from dados.desenhar_caixas import caixa  # noqa: E402
from deteccao.avaliar import LIMIAR_DESCARTE, REGRAS  # noqa: E402
from deteccao.coco import NOMES_COCO  # noqa: E402
from deteccao.detectores import DETECTORES  # noqa: E402

REGRA = REGRAS["BDD100K"]
SAIDA = FIGURAS / "ver_imagem"
COR = {"verdade": (60, 220, 60), "fora": (170, 170, 170), "avaliada": (255, 0, 255), "sem_equivalente": (0, 150, 255)}
LEGENDA = [("verdade no mAP", "verdade"), ("verdade fora do mAP (traffic sign, rider)", "fora"),
           ("predicao avaliada", "avaliada"), ("predicao sem equivalente (fora do mAP)", "sem_equivalente")]


def localizar(alvo: str) -> Path:
    """Caminho de uma imagem qualquer, ou nome de uma imagem da val do BDD100K."""
    caminho = Path(alvo)
    if caminho.is_file():
        return caminho
    nome = alvo if alvo.endswith(".jpg") else f"{alvo}.jpg"
    caminho = imagens() / nome
    if not caminho.is_file():
        raise SystemExit(f"nao achei {alvo}: nem e' arquivo, nem imagem da val do BDD100K em {imagens()}")
    return caminho


def verdade(nome: str, largura: int, altura: int) -> list[tuple[str, list]] | None:
    """Caixas da verdade (classe BDD100K, bbox) se a imagem for da val e do mesmo tamanho."""
    arquivo = labels_coco()
    if not arquivo.is_file():
        print(f"verdade: {arquivo.name} nao existe nesta maquina, desenho so as predicoes")
        return None
    doc = json.loads(arquivo.read_text(encoding="utf-8"))
    img = next((i for i in doc["images"] if i["file_name"] == nome), None)
    if img is None:
        print("verdade: a imagem nao e' da val do BDD100K, desenho so as predicoes")
        return None
    if (img["width"], img["height"]) != (largura, altura):
        print(f"verdade: a imagem tem {largura}x{altura}, a original tem {img['width']}x{img['height']}; "
              f"as caixas nao casariam, desenho so as predicoes")
        return None
    print(f"verdade: {nome}, clima {img['weather']}, cena {img['scene']}, {img['timeofday']}")
    return caixas_da_verdade(doc, img["id"])


def caixas_da_verdade(doc: dict, image_id: int) -> list[tuple[str, list]]:
    """(classe BDD100K, bbox) de cada caixa da verdade de uma imagem."""
    classe = {c["id"]: c["name"] for c in doc["categories"]}
    return [(classe[a["category_id"]], a["bbox"]) for a in doc["annotations"] if a["image_id"] == image_id]


def desenhar(bgr, caixas_verdade, predicoes, titulo: str):
    quadro = bgr.copy()
    for nome, bbox in caixas_verdade or []:
        fora = nome in REGRA["fora"] or nome in REGRA["ignorada_como"]
        caixa(quadro, bbox, nome, COR["fora" if fora else "verdade"], 2, embaixo=True)
    for c, x, y, w, h, s in predicoes:  # s None: modelo sem score por caixa (LocateAnything)
        nome = NOMES_COCO[c]
        tipo = "avaliada" if nome in REGRA["para"] else "sem_equivalente"
        caixa(quadro, (x, y, w, h), nome if s is None else f"{nome} {s:.2f}", COR[tipo], 1)
    # legenda no canto de baixo, onde o BDD100K costuma mostrar o capo e o painel
    linhas = [(titulo, (255, 255, 255))] + [(t, COR[k]) for t, k in LEGENDA]
    topo = quadro.shape[0] - 18 * len(linhas) - 8
    cv2.rectangle(quadro, (0, topo), (430, quadro.shape[0]), (0, 0, 0), -1)
    for n, (texto, cor) in enumerate(linhas):
        cv2.putText(quadro, texto, (8, topo + 18 * n + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 1, cv2.LINE_AA)
    return quadro


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("imagem", help="nome de uma imagem da val do BDD100K (com ou sem .jpg) ou caminho de um arquivo")
    p.add_argument("--detector", choices=[*DETECTORES, "todos"], default="todos")
    p.add_argument("--limiar", type=float, default=LIMIAR_DESCARTE, help="score minimo das caixas desenhadas")
    p.add_argument("--sem-abrir", action="store_true", help="so salva as figuras, sem abrir")
    args = p.parse_args()

    caminho = localizar(args.imagem)
    bgr = cv2.imread(str(caminho))
    if bgr is None:
        raise SystemExit(f"o cv2 nao conseguiu ler {caminho}")
    altura, largura = bgr.shape[:2]
    caixas_verdade = verdade(caminho.name, largura, altura)
    if caixas_verdade is not None:
        conta = Counter("no mAP" if n in REGRA["para"].values() else n for n, _ in caixas_verdade)
        print("  " + ", ".join(f"{v} {k}" for k, v in conta.most_common()))

    SAIDA.mkdir(parents=True, exist_ok=True)
    for nome in DETECTORES if args.detector == "todos" else [args.detector]:
        inicio = time.perf_counter()
        detector = DETECTORES[nome]()
        carga = time.perf_counter() - inicio
        inicio = time.perf_counter()
        predicoes = [d for d in detector.detectar(bgr) if d[5] >= args.limiar]
        segundos = time.perf_counter() - inicio

        sem_equivalente = Counter(NOMES_COCO[d[0]] for d in predicoes if NOMES_COCO[d[0]] not in REGRA["para"])
        destino = SAIDA / f"{caminho.stem}-{nome}.jpg"
        cv2.imwrite(str(destino), desenhar(bgr, caixas_verdade, predicoes, f"{nome}, score >= {args.limiar}"))
        extra = f" ({', '.join(f'{k} {v}' for k, v in sem_equivalente.most_common())})" if sem_equivalente else ""
        print(f"{nome}: {len(predicoes)} caixas com score >= {args.limiar}, "
              f"{len(predicoes) - sum(sem_equivalente.values())} avaliadas, "
              f"{sum(sem_equivalente.values())} sem equivalente{extra}. "
              f"Carga {carga:.1f} s, deteccao {segundos:.1f} s")
        print(f"  {destino.relative_to(REPO)}")
        if not args.sem_abrir and hasattr(os, "startfile"):
            os.startfile(destino)
    return 0


if __name__ == "__main__":
    sys.exit(main())
