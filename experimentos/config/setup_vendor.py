"""Clona o codigo de terceiros em vendor/, fixando o commit.

O codigo de terceiros nao entra no repositorio. Fica em vendor/, que esta
fora do versionamento, e o hash do commit de cada um vai gravado em
vendor/vendor.lock.json.

O lock e' o que torna "qual versao do IA-YOLO gerou este numero" uma pergunta
respondivel seis meses depois. Na primeira execucao o script clona o HEAD e
grava o hash resolvido. Nas seguintes, faz checkout do hash gravado.

    python experimentos/config/setup_vendor.py            # instala tudo
    python experimentos/config/setup_vendor.py ia-yolo     # so um
"""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import VENDOR  # noqa: E402

LOCK = VENDOR / "vendor.lock.json"

# IA-YOLO: Apache-2.0, TensorFlow 1.x.
# PReNet: repositorio dos autores (Ren et al., CVPR 2019), com os pesos
# publicados em logs/.
REPOS = {
    "ia-yolo": {
        "url": "https://github.com/wenyyu/Image-Adaptive-YOLO",
        "confirmado": True,
        "nota": "Apache-2.0. TensorFlow 1.x, so roda em Colab.",
    },
    "prenet": {
        "url": "https://github.com/csdwren/PReNet",
        "confirmado": True,
        "nota": "Repositorio dos autores. PyTorch, roda em CPU (experimentos/deraining/prenet.py).",
    },
    "deraindrop": {
        "url": "https://github.com/rui1996/DeRaindrop",
        "confirmado": True,
        "nota": "Repositorio dos autores (Qian et al., CVPR 2018). PyTorch 0.3.1 no original; "
                "porte em experimentos/deraining/deraindrop_nucleo.py. Sem licenca no README.",
    },
}


def git(*args: str, cwd: Path | None = None) -> str:
    saida = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=600
    )
    if saida.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} falhou:\n{saida.stderr.strip()}")
    return saida.stdout.strip()


def ler_lock() -> dict:
    if LOCK.exists():
        return json.loads(LOCK.read_text(encoding="utf-8"))
    return {}


def gravar_lock(lock: dict) -> None:
    VENDOR.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def instalar(nome: str, lock: dict) -> None:
    info = REPOS[nome]
    destino = VENDOR / nome

    if not info["confirmado"]:
        print(f"  ATENCAO: a URL de {nome} ainda nao foi confirmada. {info['nota']}")

    if not destino.exists():
        print(f"  clonando {info['url']}")
        git("clone", info["url"], str(destino))

    if nome in lock:
        commit = lock[nome]["commit"]
        print(f"  checkout do commit fixado {commit[:10]}")
        git("checkout", "--quiet", commit, cwd=destino)
    else:
        commit = git("rev-parse", "HEAD", cwd=destino)
        lock[nome] = {"url": info["url"], "commit": commit}
        print(f"  fixando em {commit[:10]} (primeira instalacao)")


def commits_atuais() -> dict:
    """Para o manifest.json de cada run. Chave commit_vendor."""
    return {nome: dados["commit"] for nome, dados in ler_lock().items()}


def main(argv: list[str]) -> int:
    alvos = argv or list(REPOS)
    desconhecidos = [a for a in alvos if a not in REPOS]
    if desconhecidos:
        print(f"nao conheco: {', '.join(desconhecidos)}. Conhecidos: {', '.join(REPOS)}")
        return 1

    lock = ler_lock()
    for nome in alvos:
        print(f"{nome}:")
        try:
            instalar(nome, lock)
        except RuntimeError as erro:
            print(f"  FALHOU: {erro}")
            continue
    gravar_lock(lock)

    print(f"\nlock gravado em {LOCK}")
    print("Grave commits_atuais() no campo commit_vendor do manifest de cada run.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
