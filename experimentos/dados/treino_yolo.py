"""Monta o pacote do fine-tune do YOLO11n no Colab.

O treino usa so as imagens de tempo claro do train, para a
pergunta continuar sendo quanto a chuva custa a um detector que conhece a base.
O val nao entra em nada do treino, nem como validacao, porque o controle da
avaliacao sai dele. A validacao do treino e' uma parte separada do
proprio train, sorteada com a semente fixa.

As classes sao as 10 do BDD100K, na ordem do scalabel_para_coco. A avaliacao
e' no mapeamento de 8 classes (traffic sign fora, rider como regiao ignorada de
person). Treinar com as 10 nao muda essa avaliacao e deixa possivel uma
avaliacao nas 10 classes.

As imagens vao como estao no disco, sem reduzir nem recomprimir: o treino ve os
mesmos pixels que a avaliacao. O zip e' sem compressao, porque JPEG nao comprime
mais e assim ele sai rapido.

Saidas:
  resultados/conjuntos/treino_claro.csv   cada imagem, a parte e o numero de caixas
  resultados/conjuntos/treino_claro.json  classes, contagens, semente e sha256
  FINETUNE/colab/                         a pasta que sobe inteira para o Drive
      bdd_claro_yolo.zip    imagens e rotulos no formato do YOLO
      bdd_claro_yolo.json   copia do json acima, com que o notebook confere o upload
      yolo11n.pt            os pesos COCO das runs, ponto de partida
      treino_yolo11n.ipynb  o notebook do treino

    python experimentos/dados/treino_yolo.py
"""

import csv
import json
import random
import shutil
import sys
import zipfile
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CONJUNTOS, EXPERIMENTOS, FINETUNE, PESOS, REPO, SEED, imagens, labels  # noqa: E402
from dados.scalabel_para_coco import ALTURA, CLASSES, LARGURA, caixas  # noqa: E402
from deteccao.avaliar import git, sha256  # noqa: E402

SPLIT = "train"
TEMPO = "clear"
N_VALIDACAO = 2000
PARTES = ("treino", "validacao")
NOME = "treino_claro"
RAIZ = "bdd_claro"                    # pasta dentro do zip
DESTINO_COLAB = f"/content/{RAIZ}"    # onde o notebook extrai
PACOTE = FINETUNE / "colab"
ZIP = PACOTE / "bdd_claro_yolo.zip"
NOTEBOOK = EXPERIMENTOS / "notebooks" / "treino_yolo11n.ipynb"
PESOS_INICIAIS = PESOS / "yolo11" / "yolo11n.pt"
ORIGEM_PESOS = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt"
CODIGO = ("experimentos/dados", "experimentos/config", "experimentos/notebooks")


def ler_claras() -> list[dict]:
    """Imagens de tempo claro do train, em ordem alfabetica, com as caixas das 10 classes."""
    claras = []
    for arquivo in sorted(f for f in labels(SPLIT).iterdir() if f.suffix == ".json"):
        doc = json.loads(arquivo.read_text(encoding="utf-8"))
        att = doc.get("attributes") or {}
        if att.get("weather") != TEMPO:
            continue
        claras.append({
            "nome": doc.get("name") or arquivo.stem,
            "scene": att.get("scene"),
            "timeofday": att.get("timeofday"),
            "objetos": [o for o in caixas(doc) if o["category"] in CLASSES],
        })
    return claras


def cortar(d: dict, largura: int, altura: int) -> tuple[float, float, float, float]:
    """Caixa x1, y1, x2, y2 cortada na borda da imagem."""
    return (max(0.0, d["x1"]), max(0.0, d["y1"]), min(float(largura), d["x2"]), min(float(altura), d["y2"]))


def rotulos(objetos: list[dict], largura: int, altura: int, avisos: Counter) -> list[str]:
    """Uma linha por caixa: classe, centro x, centro y, largura e altura, de 0 a 1.

    A caixa que passa da borda e' cortada nela, porque a ultralytics descarta a
    imagem inteira quando uma coordenada passa de 1. A que fica sem area sai,
    como no scalabel_para_coco.
    """
    linhas = []
    for o in objetos:
        d = o["box2d"]
        x1, y1, x2, y2 = cortar(d, largura, altura)
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            avisos["caixa_sem_area"] += 1
            continue
        if (x1, y1, x2, y2) != (d["x1"], d["y1"], d["x2"], d["y2"]):
            avisos["caixa_cortada_na_borda"] += 1
        linhas.append(f"{CLASSES.index(o['category'])} {(x1 + x2) / 2 / largura:.6f} {(y1 + y2) / 2 / altura:.6f} "
                      f"{(x2 - x1) / largura:.6f} {(y2 - y1) / altura:.6f}")
    return linhas


def data_yaml() -> str:
    nomes = "\n".join(f"  {i}: {nome}" for i, nome in enumerate(CLASSES))
    return (f"# Gerado por experimentos/dados/treino_yolo.py\npath: {DESTINO_COLAB}\n"
            f"train: images/treino\nval: images/validacao\nnames:\n{nomes}\n")


def montar(claras: list[dict], validacao: set[str]) -> tuple[list[dict], dict, Counter]:
    """Escreve o zip e devolve as linhas da lista, as caixas por classe e os avisos."""
    avisos = Counter()
    lista = []
    por_classe = {p: Counter() for p in PARTES}
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr(f"{RAIZ}/data.yaml", data_yaml())
        for i, c in enumerate(claras, start=1):
            parte = "validacao" if c["nome"] in validacao else "treino"
            imagem = imagens(SPLIT) / f"{c['nome']}.jpg"
            with Image.open(imagem) as im:
                largura, altura = im.size
            if (largura, altura) != (LARGURA, ALTURA):
                avisos["imagem_com_outro_tamanho"] += 1
            linhas = rotulos(c["objetos"], largura, altura, avisos)
            zf.write(imagem, f"{RAIZ}/images/{parte}/{c['nome']}.jpg")
            zf.writestr(f"{RAIZ}/labels/{parte}/{c['nome']}.txt", "".join(f"{l}\n" for l in linhas))
            por_classe[parte].update(CLASSES[int(l.split()[0])] for l in linhas)
            lista.append({"particao": parte, "file_name": f"{c['nome']}.jpg", "scene": c["scene"],
                          "timeofday": c["timeofday"], "n_caixas": len(linhas)})
            if i % 5000 == 0:
                print(f"  {i} de {len(claras)}")
    return lista, por_classe, avisos


def conferir(claras: list[dict], lista: list[dict], por_classe: dict, avisos: Counter) -> None:
    """Relê o zip escrito: contagens, coordenadas entre 0 e 1 e ida e volta em tres imagens."""
    n_imagens, contagem, lidas = Counter(), {p: Counter() for p in PARTES}, {}
    with zipfile.ZipFile(ZIP) as zf:
        for nome in zf.namelist():
            _, pasta, *resto = nome.split("/")
            if pasta == "images":
                n_imagens[resto[0]] += 1
            elif pasta == "labels":
                texto = zf.read(nome).decode("utf-8").splitlines()
                lidas[Path(resto[1]).stem] = texto
                for linha in texto:
                    cls, *xywh = linha.split()
                    assert all(0 <= float(v) <= 1 for v in xywh), (nome, linha)
                    contagem[resto[0]][CLASSES[int(cls)]] += 1

    assert dict(n_imagens) == {"treino": len(claras) - N_VALIDACAO, "validacao": N_VALIDACAO}, n_imagens
    assert contagem == por_classe, "contagem relida do zip difere da escrita"
    total = sum(len(c["objetos"]) for c in claras) - avisos["caixa_sem_area"]
    assert sum(sum(c.values()) for c in contagem.values()) == total, "caixa perdida entre o Scalabel e o zip"
    assert sum(l["n_caixas"] for l in lista) == total

    erro = 0.0
    com_caixa = [c for c in claras if c["objetos"]][:3]
    for c in com_caixa:
        cortadas = [(o["category"], cortar(o["box2d"], LARGURA, ALTURA)) for o in c["objetos"]]
        cortadas = [(cat, b) for cat, b in cortadas if b[2] > b[0] and b[3] > b[1]]
        for (cat, b), linha in zip(cortadas, lidas[c["nome"]], strict=True):
            cls, cx, cy, w, h = (float(v) for v in linha.split())
            assert CLASSES[int(cls)] == cat
            volta = ((cx - w / 2) * LARGURA, (cy - h / 2) * ALTURA, (cx + w / 2) * LARGURA, (cy + h / 2) * ALTURA)
            erro = max(erro, *(abs(a - v) for a, v in zip(volta, b)))
    assert erro < 0.01, f"ida e volta das coordenadas errou {erro:.4f} px"
    print(f"Conferido: {sum(n_imagens.values())} imagens, {total} caixas, ida e volta em "
          f"{', '.join(c['nome'] for c in com_caixa)} com erro máximo de {erro:.4f} px")


def main() -> int:
    lista_csv, manifest_json = CONJUNTOS / f"{NOME}.csv", CONJUNTOS / f"{NOME}.json"
    for existente in (lista_csv, manifest_json, ZIP):
        if existente.exists():
            print(f"Já existe e não se sobrescreve: {existente}")
            return 1
    PACOTE.mkdir(parents=True, exist_ok=True)

    print("Lendo os rótulos do train...")
    claras = ler_claras()
    validacao = set(random.Random(SEED).sample([c["nome"] for c in claras], N_VALIDACAO))
    print(f"{len(claras)} imagens de tempo claro, {N_VALIDACAO} para a validação. Escrevendo o zip...")
    lista, por_classe, avisos = montar(claras, validacao)
    conferir(claras, lista, por_classe, avisos)

    with open(lista_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lista[0]))
        w.writeheader()
        w.writerows(lista)

    manifest = {
        "conjunto": NOME,
        "data": datetime.now().isoformat(timespec="seconds"),
        "dataset": "BDD100K",
        "split": SPLIT,
        "filtro": {"weather": TEMPO},
        "classes": CLASSES,
        "seed": SEED,
        "n_imagens": {p: sum(l["particao"] == p for l in lista) for p in PARTES},
        "imagens_sem_caixa": {p: sum(l["particao"] == p and l["n_caixas"] == 0 for l in lista) for p in PARTES},
        "timeofday": {p: dict(Counter(l["timeofday"] for l in lista if l["particao"] == p)) for p in PARTES},
        "caixas_por_classe": {p: {c: por_classe[p][c] for c in CLASSES} for p in PARTES},
        "avisos": dict(avisos),
        "lista": lista_csv.relative_to(REPO).as_posix(),
        "lista_sha256": sha256(lista_csv),
        "pacote": {"arquivo": ZIP.name, "bytes": ZIP.stat().st_size, "sha256": sha256(ZIP),
                   "raiz": RAIZ, "destino_colab": DESTINO_COLAB},
        "pesos_iniciais": {"arquivo": PESOS_INICIAIS.name, "sha256": sha256(PESOS_INICIAIS), "origem": ORIGEM_PESOS},
        "ultralytics": version("ultralytics"),
        "commit_codigo": git("rev-parse", "--short", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": bool(git("status", "--porcelain", "--", *CODIGO)),
    }
    texto = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    manifest_json.write_text(texto, encoding="utf-8")
    (PACOTE / "bdd_claro_yolo.json").write_text(texto, encoding="utf-8")
    shutil.copy2(PESOS_INICIAIS, PACOTE / PESOS_INICIAIS.name)
    shutil.copy2(NOTEBOOK, PACOTE / NOTEBOOK.name)

    print(f"Pacote em {PACOTE}: {manifest['pacote']['bytes'] / 2**30:.2f} GiB")
    print(json.dumps({k: manifest[k] for k in ("n_imagens", "imagens_sem_caixa", "avisos")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
