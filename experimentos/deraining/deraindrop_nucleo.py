"""Nucleo do DeRaindrop (Qian et al., CVPR 2018) em PyTorch moderno, sem depender do repositorio.

Serve a duas pontas, para que o numero venha do mesmo codigo:

- local, em CPU, por experimentos/deraining/deraindrop.py (smoke, conferencia do porte e importacao);
- no Colab, com CUDA, pelo notebook deraindrop_colab.ipynb, que chama `python deraindrop_nucleo.py`.

O codigo dos autores (vendor/deraindrop, commit fixado) nao e' copiado para ca. O gerador e' lido
do arquivo deles e recebe quatro remendos de texto, conferidos um por um (se o arquivo mudar, o remendo
falha em vez de rodar um modelo diferente):

1. `Variable(torch.ones(...)).cuda() / 2.` -> tensor no dispositivo da entrada
2. `Variable(torch.zeros(...)).cuda()` para h e c, idem
3. `F.tanh(c)` -> `torch.tanh(c)` (F.tanh saiu das versoes novas do torch)

A matematica da rede nao muda. O resto do predict.py dos autores e' reproduzido assim:

- a imagem entra como o cv2.imread devolve, em BGR, sem converter para RGB, e sai em BGR. O predict.py
  dos autores faz o mesmo; e' a ordem com que o modelo foi treinado, ate onde o codigo publicado mostra;
- valores de 0 a 1 na entrada, saida multiplicada por 255 e levada a uint8 como o cv2.imwrite faz com
  um float (arredonda e satura em 0 e 255);
- a rede exige altura e largura multiplos de 4 (dois passos de stride 2 com soma de atalho). O original
  CORTA a imagem ate o multiplo de 4, o que muda o tamanho. Aqui a imagem e' preenchida por reflexao
  ate o multiplo de 4 e a saida e' recortada de volta: a saida tem sempre o tamanho da entrada, sem
  redimensionar. As imagens do BDD100K (1280x720) ja sao multiplos de 4 e nao sofrem preenchimento.

Pesos: vendor/deraindrop/weights/gen.pkl, o unico arquivo de pesos do repositorio dos autores.
"""

import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import re
import statistics
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

# Commit do repositorio dos autores usado em tudo (ultimo da master em 23/11/2026).
COMMIT_VENDOR = "a52440ded1c30c7755a338ffeb6945bdac2297e4"
URL_VENDOR = "https://github.com/rui1996/DeRaindrop"
# gen.pkl e' o peso do repositorio: unico commit que o tocou e' o f4abb1f (13/06/2018, "add_demo").
PESO_SHA256 = "d3a33a82b6bad049d414833213abaf5ee45c9db168ed7bb9d105615dcf30587d"
PESO_RELATIVO = "weights/gen.pkl"

REMENDOS = [
    # (padrao, substituicao, ocorrencias esperadas)
    (r"Variable\(torch\.ones\(batch_size, 1, row, col\)\)\.cuda\(\) / 2\.",
     "torch.ones(batch_size, 1, row, col, device=input.device) / 2.", 1),
    (r"Variable\(torch\.zeros\(batch_size, 32, row, col\)\)\.cuda\(\)",
     "torch.zeros(batch_size, 32, row, col, device=input.device)", 2),
    (r"F\.tanh\(c\)", "torch.tanh(c)", 1),
]


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def carregar_gerador(vendor: Path, dispositivo: str = "cpu") -> torch.nn.Module:
    """Gerador dos autores, remendado para rodar em CPU ou CUDA, com o peso conferido pelo sha256."""
    peso = vendor / PESO_RELATIVO
    if sha256(peso) != PESO_SHA256:
        raise SystemExit(f"{peso} nao e' o peso esperado (sha256 diferente de {PESO_SHA256[:12]}...)")
    fonte = (vendor / "models" / "generator.py").read_text(encoding="utf-8")
    for padrao, novo, esperado in REMENDOS:
        fonte, n = re.subn(padrao, novo, fonte)
        if n != esperado:
            raise SystemExit(f"remendo {padrao!r}: {n} ocorrencias, esperava {esperado}: "
                             f"o generator.py nao e' o do commit {COMMIT_VENDOR[:7]}")
    assert ".cuda()" not in fonte, "sobrou .cuda() no gerador"
    espaco: dict = {}
    exec(compile(fonte, str(vendor / "models" / "generator.py") + " (remendado)", "exec"), espaco)
    modelo = espaco["Generator"]()
    modelo.load_state_dict(torch.load(peso, map_location="cpu", weights_only=True))
    return modelo.to(dispositivo).eval()


def derain(modelo: torch.nn.Module, bgr: np.ndarray, dispositivo: str = "cpu",
           cortar_como_original: bool = False) -> np.ndarray:
    """Imagem BGR uint8 -> BGR uint8 do mesmo tamanho (preenchimento por reflexao e recorte).

    `cortar_como_original` reproduz o align_to_four do predict.py dos autores (corta, o tamanho muda);
    existe so para a conferencia do porte.
    """
    h, w = bgr.shape[:2]
    if cortar_como_original:
        bgr = bgr[: h // 4 * 4, : w // 4 * 4]
        pad = (0, 0)
    else:
        pad = ((-h) % 4, (-w) % 4)
    if pad != (0, 0):
        bgr = cv2.copyMakeBorder(bgr, 0, pad[0], 0, pad[1], cv2.BORDER_REFLECT_101)
    x = torch.from_numpy(np.ascontiguousarray(bgr.transpose(2, 0, 1)).astype(np.float32) / 255.)[None]
    with torch.inference_mode():
        mapas = modelo(x.to(dispositivo))
        saida = mapas[-1][0].float().cpu().numpy()  # o predict.py dos autores usa model(image)[-1]
    saida = np.clip(np.rint(saida * 255.), 0, 255).astype(np.uint8).transpose(1, 2, 0)
    if pad != (0, 0):
        saida = saida[:h, :w]
    return np.ascontiguousarray(saida)


# ---------------------------------------------------------------------------------------------
# Ponta do Colab: le o pacote locate_pareado_completo_3para1 (zip + json do Drive), roda nas imagens
# do grupo de chuva e grava PNG em saida/<run_id>/ com um manifest_colab.json. Retoma de onde parou.


def colab(args) -> int:
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    vendor = Path(args.vendor)
    commit = subprocess.run(["git", "-C", str(vendor), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert commit == COMMIT_VENDOR, f"vendor em {commit}, esperado {COMMIT_VENDOR}"
    pacote = json.loads(Path(args.pacote_json).read_text(encoding="utf-8"))
    chuva = [i for i in pacote["imagens"] if i["grupo"] == "chuva"]
    if args.limite:
        chuva = chuva[: args.limite]
    raiz = Path(args.imagens) / pacote["pacote"]["raiz"]

    from zoneinfo import ZoneInfo
    agora = datetime.now(ZoneInfo("America/Sao_Paulo"))
    run_id = args.retomar or f"{agora:%Y%m%d-%H%M}-deraindrop-{pacote['nome'].removeprefix('locate_')}"
    pasta = Path(args.saida) / run_id
    pasta.mkdir(parents=True, exist_ok=bool(args.retomar))
    modelo = carregar_gerador(vendor, dispositivo)

    tempos, ja_feitas = [], 0
    t_inicio = time.perf_counter()
    for k, img in enumerate(chuva, 1):
        arquivo = raiz / img["file_name"]
        assert sha256(arquivo) == img["sha256"], f"{arquivo.name} difere do json do pacote"
        destino = pasta / f"{Path(img['file_name']).stem}.png"
        if destino.exists():
            ja_feitas += 1
            continue
        bgr = cv2.imread(str(arquivo))
        t = time.perf_counter()
        limpa = derain(modelo, bgr, dispositivo)
        if dispositivo == "cuda":
            torch.cuda.synchronize()
        tempos.append(time.perf_counter() - t)
        assert limpa.shape == bgr.shape
        if not cv2.imwrite(str(destino) + ".tmp.png", limpa):
            raise OSError(f"nao consegui gravar {destino}")
        Path(str(destino) + ".tmp.png").replace(destino)
        if k % 25 == 0 or k == len(chuva):
            print(f"  {k}/{len(chuva)} imagens, {statistics.median(tempos):.2f} s por imagem (mediana)", flush=True)

    feitas = sorted(p.name for p in pasta.glob("*.png"))
    manifest = {
        "run_id": run_id,
        "data": agora.isoformat(timespec="seconds"),
        "origem": "colab",
        "metodo": "deraindrop",
        "pacote": pacote["nome"],
        "pacote_json_sha256": sha256(Path(args.pacote_json)),
        "pacote_zip_sha256": pacote["pacote"]["sha256"],
        "origem_conjunto": pacote["origem"],
        "aplicado_ao_grupo": "chuva",
        "n_imagens": len(feitas),
        "n_esperado": len(chuva),
        "imagens_ja_feitas_em_sessao_anterior": ja_feitas,
        "saida_png_sha256": {n: sha256(pasta / n) for n in feitas},
        "peso": PESO_RELATIVO,
        "peso_sha256": PESO_SHA256,
        "commit_vendor": {"deraindrop": commit},
        "nucleo_sha256": sha256(Path(__file__)),
        "bibliotecas": {"python": platform.python_version(), "torch": torch.__version__,
                        "opencv-python": cv2.__version__, "numpy": np.__version__},
        "hardware": torch.cuda.get_device_name(0) if dispositivo == "cuda" else f"{platform.processor()} (cpu)",
        "dispositivo": dispositivo,
        "duracao_s_sessao": round(time.perf_counter() - t_inicio, 1),
        "tempo_por_imagem_s": ({"mediana": round(statistics.median(tempos), 3), "media": round(statistics.mean(tempos), 3)}
                               if tempos else None),
    }
    (pasta / "manifest_colab.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n{run_id}: {len(feitas)}/{len(chuva)} imagens. Pasta: {pasta}")
    return 0 if len(feitas) == len(chuva) else 1


def main() -> int:
    p = argparse.ArgumentParser(description="Ponta do Colab do DeRaindrop (a ponta local e' deraindrop.py)")
    p.add_argument("--vendor", required=True, help="clone de github.com/rui1996/DeRaindrop no commit fixado")
    p.add_argument("--pacote-json", required=True, help="locate_pareado_completo_3para1.json")
    p.add_argument("--imagens", required=True, help="pasta onde o zip foi extraido")
    p.add_argument("--saida", required=True, help="pasta de saida (Drive)")
    p.add_argument("--limite", type=int, default=None, help="so as N primeiras imagens de chuva")
    p.add_argument("--retomar", default=None, help="run_id a continuar (pula os PNG que ja existem)")
    return colab(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
