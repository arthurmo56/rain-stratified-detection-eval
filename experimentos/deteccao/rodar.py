"""Roda os detectores num conjunto e avalia cada run, um detector por vez.

E' o caminho da execucao completa: chama o inferir.py e o avaliar.py de cada
detector, na ordem, e para no primeiro erro. Run de verdade recusa codigo da
deteccao com alteracao nao comitada, entao comite antes de rodar.

Roda com prioridade baixa e poucas threads, para a maquina continuar usavel:
o sistema atende primeiro o que estiver em uso e a run fica com a sobra. Isso
so muda o tempo, nunca as caixas.

    python experimentos/deteccao/rodar.py --conjunto pareado_completo
    python experimentos/deteccao/rodar.py --conjunto pareado_completo --limite 4    (smoke dos tres)
    python experimentos/deteccao/rodar.py --conjunto pareado_completo_3para1 --deraining <run_id>
    python experimentos/deteccao/rodar.py --conjunto pareado_completo_3para1 --detectores yolo11n --treino <treino_id>
    python experimentos/deteccao/rodar.py --conjunto pareado_completo_3para1 --filtro nitidez
    python experimentos/deteccao/rodar.py --conjunto pareado_completo_3para1 --filtro gaussiano --valor 2
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deteccao.avaliar import avaliar_run, imprimir  # noqa: E402
from deteccao.detectores import DETECTORES  # noqa: E402
from deteccao.filtros import FILTROS  # noqa: E402
from deteccao.inferir import inferir  # noqa: E402


def baixar_prioridade() -> None:
    if sys.platform == "win32":
        import ctypes
        abaixo_do_normal = 0x4000  # BELOW_NORMAL_PRIORITY_CLASS
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), abaixo_do_normal)
    else:
        os.nice(10)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--conjunto", required=True, help="nome do CSV em resultados/conjuntos, sem extensao")
    p.add_argument("--detectores", nargs="+", choices=list(DETECTORES), default=list(DETECTORES))
    p.add_argument("--threads", type=int, default=6, help="threads do torch; o resto fica para a maquina")
    p.add_argument("--limite", type=int, default=None, help="so as N primeiras imagens: smoke test")
    p.add_argument("--deraining", default=None, help="run_id de experimentos/deraining/ cuja saida substitui "
                                                     "as imagens de chuva")
    p.add_argument("--treino", default=None, help="treino_id de resultados/treinos/: pesos do fine-tune do detector")
    p.add_argument("--filtro", default=None, choices=sorted(FILTROS),
                   help="filtro na luminancia de todas as imagens")
    p.add_argument("--valor", type=float, default=None, help="valor do filtro: desvio do gaussiano, janela da mediana")
    args = p.parse_args()

    baixar_prioridade()
    torch.set_num_threads(args.threads)
    for nome in args.detectores:
        print(f"\n=== {nome} ===", flush=True)
        t0 = time.perf_counter()
        imprimir(avaliar_run(inferir(nome, args.conjunto, args.limite, args.deraining, args.treino,
                                     args.filtro, args.valor)))
        print(f"{nome}: {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
