"""Converte a anotacao do BDD100K de Scalabel para COCO.

O BDD100K entrega um JSON por imagem, com a caixa em x1,y1,x2,y2 e os atributos
de cena no nivel da imagem. A avaliacao usa pycocotools, que fala COCO: um
arquivo unico, caixa em x,y,largura,altura.

A conversao nao altera nada. Le LABELS (Scalabel, intocado) e escreve em
LABELS_COCO, que fica fora do repositorio por ser dado derivado e grande.

Os atributos weather, scene e timeofday vao junto no registro de cada imagem,
porque sao eles que sustentam o pareamento do grupo de controle e a
estratificacao. Assim o arquivo COCO se basta.

    python experimentos/dados/scalabel_para_coco.py val
    python experimentos/dados/scalabel_para_coco.py val --limite 20
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import LABELS_COCO, SPLIT_AVALIACAO, imagens, labels, labels_coco  # noqa: E402

# As 10 classes de deteccao do BDD100K, em ordem fixa. A ordem define o
# category_id e nao pode mudar entre execucoes, senao runs antigas deixam de
# ser comparaveis.
CLASSES = [
    "person", "rider", "car", "truck", "bus", "train",
    "motor", "bike", "traffic light", "traffic sign",
]
CAT_ID = {nome: i + 1 for i, nome in enumerate(CLASSES)}

LARGURA, ALTURA = 1280, 720


def caixas(doc: dict) -> list[dict]:
    """Objetos com box2d. Ignora drivable area e lane, que sao poligonos."""
    saida = []
    for frame in doc.get("frames") or []:
        for obj in frame.get("objects") or []:
            if "box2d" in obj:
                saida.append(obj)
    return saida


def converter(split: str, limite: int | None = None, nomes: set[str] | None = None) -> dict:
    """Arquivo COCO do split, das N primeiras imagens ou so das imagens em `nomes`.

    O id de cada imagem e' a posicao dela na ordem alfabetica do split inteiro,
    tambem quando so parte dele e' convertida: o mesmo nome tem sempre o mesmo id.
    """
    pasta = labels(split)
    arquivos = sorted(f for f in pasta.iterdir() if f.suffix == ".json")
    if limite:
        arquivos = arquivos[:limite]
    if nomes is not None:
        faltando = nomes - {f.stem for f in arquivos}
        if faltando:
            raise SystemExit(f"{len(faltando)} nome(s) sem rotulo em {pasta}, por exemplo {sorted(faltando)[0]}")

    coco = {
        "info": {
            "description": f"BDD100K {split}, convertido de Scalabel",
            "origem": str(pasta),
        },
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": n} for n, i in CAT_ID.items()],
    }

    ann_id = 0
    avisos = Counter()
    fora_da_taxonomia = Counter()

    for indice, arquivo in enumerate(arquivos, start=1):
        if nomes is not None and arquivo.stem not in nomes:
            continue
        doc = json.loads(arquivo.read_text(encoding="utf-8"))
        nome = doc.get("name") or arquivo.stem
        att = doc.get("attributes") or {}

        coco["images"].append({
            "id": indice,                       # deterministico: ordem alfabetica
            "file_name": f"{nome}.jpg",
            "width": LARGURA,
            "height": ALTURA,
            "weather": att.get("weather"),
            "scene": att.get("scene"),
            "timeofday": att.get("timeofday"),
        })

        for obj in caixas(doc):
            categoria = obj["category"]
            if categoria not in CAT_ID:
                fora_da_taxonomia[categoria] += 1
                continue

            d = obj["box2d"]
            x, y = d["x1"], d["y1"]
            largura, altura = d["x2"] - d["x1"], d["y2"] - d["y1"]

            if largura <= 0 or altura <= 0:
                avisos["caixa_degenerada"] += 1
                continue
            if x < 0 or y < 0 or d["x2"] > LARGURA or d["y2"] > ALTURA:
                avisos["caixa_fora_do_quadro"] += 1  # registra, mas mantem

            atributos = obj.get("attributes") or {}
            ann_id += 1
            coco["annotations"].append({
                "id": ann_id,
                "image_id": indice,
                "category_id": CAT_ID[categoria],
                "bbox": [round(x, 2), round(y, 2), round(largura, 2), round(altura, 2)],
                "area": round(largura * altura, 2),
                "iscrowd": 0,
                "occluded": bool(atributos.get("occluded")),
                "truncated": bool(atributos.get("truncated")),
            })

    coco["_avisos"] = dict(avisos)
    coco["_fora_da_taxonomia"] = dict(fora_da_taxonomia)
    return coco


def conferir(coco: dict, split: str) -> int:
    """Recontagem independente, direto do Scalabel, para pegar perda silenciosa.

    Aplica a mesma regra de exclusao do conversor: caixa com largura ou altura
    zero nao e' objeto, e' artefato da anotacao original. Contar sem essa regra
    produziria uma divergencia falsa que esconderia uma divergencia real.
    Devolve a divergencia total, em caixas.
    """
    pasta = labels(split)
    ids = {img["file_name"][:-4] for img in coco["images"]}
    esperado = Counter()
    descartadas = 0
    for arquivo in sorted(f for f in pasta.iterdir() if f.suffix == ".json"):
        if arquivo.stem not in ids:  # o nome dentro do arquivo ainda e' conferido abaixo
            continue
        doc = json.loads(arquivo.read_text(encoding="utf-8"))
        nome = doc.get("name") or arquivo.stem
        if nome not in ids:
            continue
        for obj in caixas(doc):
            if obj["category"] not in CAT_ID:
                continue
            d = obj["box2d"]
            if d["x2"] - d["x1"] <= 0 or d["y2"] - d["y1"] <= 0:
                descartadas += 1
                continue
            esperado[obj["category"]] += 1

    obtido = Counter()
    nome_por_id = {i: n for n, i in CAT_ID.items()}
    for ann in coco["annotations"]:
        obtido[nome_por_id[ann["category_id"]]] += 1

    print("\n=== Conferencia: Scalabel contra COCO, por classe ===")
    divergencia = 0
    for nome in CLASSES:
        a, b = esperado[nome], obtido[nome]
        marca = "ok" if a == b else f"DIVERGE ({a - b})"
        divergencia += abs(a - b)
        print(f"  {nome:<16} scalabel={a:>7}  coco={b:>7}  {marca}")
    print(f"  {'TOTAL':<16} scalabel={sum(esperado.values()):>7}  coco={sum(obtido.values()):>7}")
    print()
    print(f"  caixas de area zero descartadas na origem: {descartadas}")

    if divergencia:
        print(f"\n  ATENCAO: divergencia total de {divergencia} caixas. Nao use este arquivo.")
    else:
        print("\n  Nenhuma caixa perdida ou inventada.")
    return divergencia


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("split", nargs="?", default=SPLIT_AVALIACAO)
    p.add_argument("--limite", type=int, default=None, help="converte so as N primeiras")
    args = p.parse_args()

    print(f"lendo  {labels(args.split)}")
    coco = converter(args.split, args.limite)

    LABELS_COCO.mkdir(parents=True, exist_ok=True)
    destino = labels_coco(args.split)
    if args.limite:
        destino = destino.with_name(destino.stem + f"_amostra{args.limite}.json")

    avisos = coco.pop("_avisos")
    fora = coco.pop("_fora_da_taxonomia")
    destino.write_text(json.dumps(coco), encoding="utf-8")

    print(f"escrito {destino}  ({destino.stat().st_size / 1e6:.1f} MB)")
    print(f"  imagens: {len(coco['images'])}   caixas: {len(coco['annotations'])}")
    if fora:
        print(f"  categorias fora das 10 de deteccao, ignoradas: {fora}")
    if avisos:
        print(f"  avisos: {avisos}")

    if not args.limite:
        conferir(coco, args.split)
    return 0


if __name__ == "__main__":
    sys.exit(main())
