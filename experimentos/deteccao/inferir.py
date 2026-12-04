"""Roda um detector sobre um conjunto congelado e grava as predicoes em COCO.

O mesmo script faz o smoke test e a execucao completa. A diferenca e' so o
--limite: com ele, a saida vai para resultados/smoke/ e nunca entra no
index.csv; sem ele, vai para resultados/runs/. Assim o smoke test valida
exatamente o codigo que roda depois, em qualquer maquina. Run de verdade
recusa codigo da deteccao com alteracao nao comitada.

    python experimentos/deteccao/inferir.py --detector yolo11n --conjunto chuva_val_completo --limite 20
    python experimentos/deteccao/inferir.py --detector fasterrcnn --conjunto pareado_completo

Com --deraining <run_id>, as imagens de chuva vem da saida do metodo
(experimentos/deraining/) e a run termina no nome do metodo, nao em baseline.

Para os tres detectores em sequencia, ja com a avaliacao, use rodar.py.

As predicoes ficam nos ids do COCO. O mapeamento para o BDD100K e' feito
na avaliacao, sobre as mesmas predicoes.

O conjunto coco_val2017 roda nas imagens do COCO val2017, para conferir o
pipeline contra o mAP publicado. A base vem do conjunto
(config.caminhos.base), entao o comando e' o mesmo.

Com --treino <treino_id>, o detector roda com os pesos de um fine-tune no
BDD100K, lidos de pesos/finetune/<treino_id>/best.pt, dentro do repositorio;
o treino tem de ser do mesmo detector. A run e' de outra familia: o run_id leva
"<detector>-finetune" e o manifest grava o treino.

    python experimentos/deteccao/inferir.py --detector yolo11n --treino <treino_id> --conjunto pareado_completo_3para1

Com --filtro, toda imagem do conjunto, chuva e controle, passa por um filtro
na luminancia antes do detector (deteccao/filtros.py): a mascara de nitidez,
o gaussiano ou a mediana, estes dois com --valor. A run termina no
nome do filtro com o valor (nitidez, gaussiano2, mediana5). Nao combina com
--deraining.

    python experimentos/deteccao/inferir.py --detector yolo11n --conjunto pareado_completo_3para1 --filtro mediana --valor 5
"""

import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import (CODIGO_RUN, CONJUNTOS, DERAINING, REPO,  # noqa: E402
                             RESULTADOS_DERAINING, RUNS, SEED, SMOKE, base, verificar)
from deteccao import filtros  # noqa: E402
from deteccao.detectores import DETECTORES, MAX_DET  # noqa: E402

BIBLIOTECAS = ["torch", "torchvision", "effdet", "timm", "ultralytics", "opencv-python", "numpy", "pillow"]


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def gravar_manifest(pasta: Path, manifest: dict) -> None:
    (pasta / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def carregar_deraining(run_id: str, arquivo_conjunto: Path, smoke: bool) -> dict:
    """Manifest de uma execucao de deraining (experimentos/deraining/), conferido contra o conjunto.

    Run de verdade so aceita deraining de verdade; o smoke aceita tambem o smoke do deraining.
    """
    pastas = [RESULTADOS_DERAINING / run_id] + ([SMOKE / run_id] if smoke else [])
    arquivo = next((p / "manifest.json" for p in pastas if (p / "manifest.json").exists()), None)
    if arquivo is None:
        raise SystemExit(f"deraining {run_id} nao encontrado em {', '.join(str(p.relative_to(REPO)) for p in pastas)}")
    manifest = json.loads(arquivo.read_text(encoding="utf-8"))
    if manifest["status"] != "concluida":
        raise SystemExit(f"deraining {run_id} nao terminou")
    if manifest["subconjunto_sha256"] != sha256(arquivo_conjunto):
        raise SystemExit(f"deraining {run_id} foi feito em outro conjunto ({manifest['subconjunto']})")
    return manifest


def inferir(nome_detector: str, conjunto: str, limite: int | None = None,
            deraining: str | None = None, treino: str | None = None, filtro: str | None = None,
            valor: float | None = None) -> Path:
    """Roda o detector no conjunto e devolve a pasta da run (ou do smoke).

    Com deraining, as imagens do grupo que passou pelo metodo sao lidas da
    saida dele; as demais (o controle) seguem com a imagem original. Com
    treino, o detector usa os pesos daquele fine-tune. Com filtro, toda imagem
    passa por ele (deteccao/filtros.py), com o valor dado.
    """
    if deraining and filtro:
        raise SystemExit("deraining e filtro sao condicoes separadas: rode uma de cada vez")
    if filtro:
        filtros.conferir(filtro, valor)
    elif valor is not None:
        raise SystemExit("--valor so vale com --filtro")
    ausentes = verificar()
    if ausentes:
        raise SystemExit("Caminhos externos faltando:\n  " + "\n  ".join(map(str, ausentes)))
    b = base(conjunto)
    if not b["imagens"].exists():
        raise SystemExit(f"imagens do {b['dataset']} nao encontradas em {b['imagens']}")

    smoke = limite is not None
    alterado = bool(git("status", "--porcelain", *map(str, CODIGO_RUN)))
    if alterado and not smoke:
        raise SystemExit("codigo da deteccao com alteracao nao comitada: comite antes da run de verdade")

    arquivo_conjunto = CONJUNTOS / f"{conjunto}.csv"
    with open(arquivo_conjunto, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    if limite:
        linhas = linhas[:limite]

    pre = carregar_deraining(deraining, arquivo_conjunto, smoke) if deraining else None

    def caminho_imagem(linha: dict) -> Path:
        if pre and linha["grupo"] == pre["aplicado_ao_grupo"]:
            return DERAINING / pre["run_id"] / f"{Path(linha['file_name']).stem}.png"
        return b["imagens"] / linha["file_name"]

    condicao = pre["metodo"] if pre else filtros.rotulo(filtro, valor) if filtro else "baseline"
    rotulo = f"{nome_detector}-finetune" if treino else nome_detector
    run_id = f"{datetime.now():%Y%m%d-%H%M}-{rotulo}-{conjunto}-{condicao}"
    pasta = (SMOKE if smoke else RUNS) / run_id
    pasta.mkdir(parents=True, exist_ok=False)  # run existente nunca e' sobrescrita

    t0 = time.perf_counter()
    detector = DETECTORES[nome_detector](treino)
    carga_s = time.perf_counter() - t0

    manifest = {
        "run_id": run_id,
        "data": datetime.now().isoformat(timespec="seconds"),
        "status": "em_execucao",
        "smoke_test": smoke,
        "detector": nome_detector,
        "checkpoint": detector.checkpoint.name,
        "checkpoint_sha256": sha256(detector.checkpoint),
        "checkpoint_treino": "BDD100K" if treino else "COCO",
        "treino": treino,
        "mapeamento_classes": (
            "fine-tune: as 10 classes do treino traduzidas pelo nome para os ids do COCO (1 a 90); rider e "
            "traffic sign, sem equivalente no COCO, saem depois do NMS; o mapeamento para a base e' aplicado "
            "na avaliacao" if treino else
            "nenhum: predicoes nos ids do COCO (1 a 90); o mapeamento para a base, se houver, e' aplicado "
            "na avaliacao"),
        "preprocessamento": pre["metodo"] if pre else filtro or "nenhum",
        "filtro": filtros.descrever(filtro, valor) if filtro else None,
        "deraining": {k: pre[k] for k in ("run_id", "metodo", "peso", "peso_sha256", "peso_treino",
                                          "aplicado_ao_grupo")} if pre else None,
        "dataset": b["dataset"],
        "split": b["split"],
        "subconjunto": arquivo_conjunto.name,
        "subconjunto_sha256": sha256(arquivo_conjunto),
        "n_imagens": len(linhas),
        "estrato": "nenhum: a inferencia cobre o conjunto inteiro, os estratos saem na avaliacao",
        "seed": SEED,
        "configuracao": {**detector.descricao, "max_det_por_imagem": MAX_DET},
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": alterado,
        "commit_vendor": pre["commit_vendor"] if pre else {},
        "bibliotecas": {"python": platform.python_version(), **{b: md.version(b) for b in BIBLIOTECAS}},
        "hardware": f"{platform.processor()}, {os.cpu_count()} threads, {torch.get_num_threads()} usadas "
                    f"pelo torch, dispositivo {detector.descricao['dispositivo']}",
        "carga_modelo_s": round(carga_s, 1),
        "duracao_s": None,
    }
    gravar_manifest(pasta, manifest)

    predicoes, tempos = [], []
    t_inicio = time.perf_counter()
    for k, linha in enumerate(linhas, 1):
        caminho = caminho_imagem(linha)
        bgr = cv2.imread(str(caminho))
        if bgr is None:
            raise FileNotFoundError(f"nao consegui ler {caminho}")
        if filtro:
            bgr = filtros.aplicar(bgr, filtro, valor)
        t = time.perf_counter()
        deteccoes = detector.detectar(bgr)
        tempos.append(time.perf_counter() - t)
        for cat, x, y, w, h, s in deteccoes:
            predicoes.append({"image_id": int(linha["image_id"]), "category_id": int(cat),
                              "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                              "score": round(s, 5)})
        if k % 50 == 0 or k == len(linhas):
            print(f"  {k}/{len(linhas)} imagens, {statistics.median(tempos):.2f} s por imagem (mediana)")

    (pasta / "predictions.json").write_text(json.dumps(predicoes), encoding="utf-8")
    manifest.update({
        "status": "concluida",
        "duracao_s": round(time.perf_counter() - t_inicio, 1),
        "tempo_por_imagem_s": {"mediana": round(statistics.median(tempos), 3),
                               "media": round(statistics.mean(tempos), 3),
                               "primeira": round(tempos[0], 3)},
        "n_predicoes": len(predicoes),
    })
    gravar_manifest(pasta, manifest)

    print(f"\n{run_id}: {len(predicoes)} predicoes em {len(linhas)} imagens")
    print(f"saida: {pasta.relative_to(REPO)}")
    return pasta


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--detector", required=True, choices=sorted(DETECTORES))
    p.add_argument("--conjunto", required=True, help="nome do CSV em resultados/conjuntos, sem extensao")
    p.add_argument("--limite", type=int, default=None, help="so as N primeiras imagens: smoke test")
    p.add_argument("--deraining", default=None, help="run_id de experimentos/deraining/ cuja saida substitui "
                                                     "as imagens de chuva")
    p.add_argument("--treino", default=None, help="treino_id de resultados/treinos/: pesos do fine-tune do detector")
    p.add_argument("--filtro", default=None, choices=sorted(filtros.FILTROS),
                   help="filtro na luminancia de todas as imagens")
    p.add_argument("--valor", type=float, default=None, help="valor do filtro: desvio do gaussiano, janela da mediana")
    args = p.parse_args()
    inferir(args.detector, args.conjunto, args.limite, args.deraining, args.treino, args.filtro, args.valor)
    return 0


if __name__ == "__main__":
    sys.exit(main())
