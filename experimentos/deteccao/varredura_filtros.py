"""Escolhe o valor do gaussiano e da mediana fora do val e roda o escolhido no val.

Passo 1, varredura: os quatro modelos (YOLO11n, EfficientDet-D0 e
Faster R-CNN com pesos COCO, e o YOLO11n do fine-tune) rodam no
treino_chuva_varredura (500 imagens de chuva do train, dados/montar_varredura.py)
sem filtro, com o gaussiano de desvio 1, 2 e 3 px e com a mediana de janela 3,
5 e 7. Cada run e' uma run normal, com manifest e metrics.json.

Passo 2, regra fixada antes de rodar: de cada filtro fica o valor de maior mAP
medio dos quatro modelos nessas imagens; no empate, o menor valor, que mexe
menos na imagem. A media junta pesos COCO e fine-tune so como regra de escolha,
nao como comparacao entre eles. A tabela vai para
resultados/tabelas/treino_chuva_varredura/varredura_filtros.csv. Se o escolhido
for o maior valor testado, um borrao maior poderia ser melhor e a escolha tem de
ser refeita com valores maiores; o menor valor na escolha nao pede isso, porque
abaixo dele o filtro quase nao muda a imagem.

Passo 3, com --val: cada filtro roda no pareado_completo_3para1, so com o valor
escolhido, nos mesmos quatro modelos. As linhas de base sem filtro no val ja
existem. A comparacao com e sem filtro e' do comparar_filtros.py.

Run ja feita com o mesmo modelo, conjunto, filtro e valor e' reaproveitada, nao
refeita: se a execucao parar no meio, rodar de novo continua de onde parou.

Roda com prioridade baixa, como o rodar.py. Comite antes: run de verdade recusa
codigo da deteccao com alteracao nao comitada.

    python experimentos/deteccao/varredura_filtros.py --val
    python experimentos/deteccao/varredura_filtros.py --val --limite 4    (smoke da cadeia inteira)
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CONJUNTOS, REPO, RUNS, tabela  # noqa: E402
from deteccao import filtros  # noqa: E402
from deteccao.avaliar import avaliar_run, git, sha256  # noqa: E402
from deteccao.inferir import inferir  # noqa: E402
from deteccao.rodar import baixar_prioridade  # noqa: E402

VARREDURA = "treino_chuva_varredura"
VAL = "pareado_completo_3para1"
TREINO_YOLO = "20261107-2321-yolo11n-treino_claro"  # o fine-tune do YOLO11n
# do mais rapido ao mais lento, para o resultado dos rapidos sair cedo
MODELOS = [("yolo11n", None), ("yolo11n", TREINO_YOLO), ("efficientdet", None), ("fasterrcnn", None)]
VALORES = {"gaussiano": (1.0, 2.0, 3.0), "mediana": (3.0, 5.0, 7.0)}


def nome_modelo(detector: str, treino: str | None) -> str:
    return f"{detector}-finetune" if treino else detector


def achar_run(conjunto: str, detector: str, treino: str | None, filtro: str | None,
              valor: float | None) -> Path | None:
    """Run de verdade, concluida e avaliada, com exatamente essa condicao, se houver."""
    arquivo = CONJUNTOS / f"{conjunto}.csv"
    hash_conjunto = sha256(arquivo)
    esperado = filtros.descrever(filtro, valor) if filtro else None
    achadas = []
    for m_arquivo in RUNS.glob("*/manifest.json"):
        m = json.loads(m_arquivo.read_text(encoding="utf-8"))
        if (m.get("subconjunto") == arquivo.name and m.get("subconjunto_sha256") == hash_conjunto
                and m.get("status") == "concluida" and m["detector"] == detector and m.get("treino") == treino
                and m["preprocessamento"] == (filtro or "nenhum") and m.get("filtro") == esperado
                and (m_arquivo.parent / "metrics.json").exists()):
            achadas.append(m_arquivo.parent)
    if len(achadas) > 1:
        raise SystemExit(f"mais de uma run para a mesma condicao: {', '.join(p.name for p in achadas)}")
    return achadas[0] if achadas else None


def rodar(conjunto: str, detector: str, treino: str | None, filtro: str | None, valor: float | None,
          limite: int | None) -> dict:
    """mAP do conjunto inteiro da run com essa condicao, rodando so se ainda nao existir."""
    pasta = None if limite else achar_run(conjunto, detector, treino, filtro, valor)
    condicao = filtros.rotulo(filtro, valor) if filtro else "sem filtro"
    if pasta:
        print(f"  {nome_modelo(detector, treino):20} {condicao:12} ja existe: {pasta.name}", flush=True)
        metricas = json.loads((pasta / "metrics.json").read_text(encoding="utf-8"))
    else:
        t0 = time.perf_counter()
        pasta = inferir(detector, conjunto, limite, None, treino, filtro, valor)
        metricas = avaliar_run(pasta)
        print(f"  {nome_modelo(detector, treino):20} {condicao:12} {(time.perf_counter() - t0) / 60:.1f} min",
              flush=True)
    r = metricas["recortes"]["todas"]
    return {"run_id": pasta.name, "mAP": r["mAP"], "mAP_50": r["mAP_50"]}


def escolher(linhas: list[dict]) -> dict:
    """Valor de maior mAP medio dos quatro modelos, por filtro; no empate, o menor."""
    escolha = {}
    for filtro, valores in VALORES.items():
        media = {v: sum(l["mAP"] for l in linhas if l["filtro"] == filtro and l["valor"] == v) / len(MODELOS)
                 for v in valores}
        melhor = max(valores, key=lambda v: (round(media[v], 4), -v))
        escolha[filtro] = {"valor": melhor, "mAP_medio": round(media[melhor], 4),
                           "mAP_medio_por_valor": {f"{v:g}": round(m, 4) for v, m in media.items()},
                           "na_ponta_de_cima": melhor == max(valores)}
    return escolha


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--val", action="store_true", help="depois da escolha, roda cada filtro no val com o valor escolhido")
    p.add_argument("--threads", type=int, default=6, help="threads do torch; o resto fica para a maquina")
    p.add_argument("--limite", type=int, default=None, help="so as N primeiras imagens: smoke da cadeia, sem tabela")
    args = p.parse_args()
    baixar_prioridade()
    torch.set_num_threads(args.threads)
    inicio = time.perf_counter()

    print(f"=== varredura em {VARREDURA} ===", flush=True)
    linhas = []
    for detector, treino in MODELOS:
        for filtro, valor in [(None, None)] + [(f, v) for f, vs in VALORES.items() for v in vs]:
            linhas.append({"modelo": nome_modelo(detector, treino), "filtro": filtro or "nenhum", "valor": valor,
                           **rodar(VARREDURA, detector, treino, filtro, valor, args.limite)})
    escolha = escolher(linhas)

    print("\nmAP no conjunto da varredura (500 imagens de chuva do train):")
    for l in linhas:
        valor = "" if l["valor"] is None else format(l["valor"], "g")
        print(f"  {l['modelo']:20} {l['filtro']:10} {valor:>3} mAP {l['mAP']}")
    for filtro, e in escolha.items():
        ponta = "  ATENCAO: no maior valor testado (refazer com valores maiores)" if e["na_ponta_de_cima"] else ""
        print(f"escolhido {filtro}: {e['valor']:g} (mAP medio {e['mAP_medio']}; por valor {e['mAP_medio_por_valor']})"
              f"{ponta}", flush=True)

    if args.limite is None:
        saida = tabela("varredura_filtros.csv", VARREDURA)
        with open(saida, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["modelo", "filtro", "valor", "run_id", "mAP", "mAP_50"],
                               lineterminator="\n")
            w.writeheader()
            w.writerows({**l, "valor": "" if l["valor"] is None else f"{l['valor']:g}"} for l in linhas)
        saida.with_suffix(".json").write_text(json.dumps({
            "gerado_em": datetime.now().isoformat(timespec="seconds"),
            "script": "experimentos/deteccao/varredura_filtros.py",
            "commit_codigo": git("rev-parse", "HEAD"),
            "conjunto": f"{VARREDURA}.csv",
            "conjunto_sha256": sha256(CONJUNTOS / f"{VARREDURA}.csv"),
            "modelos": [nome_modelo(d, t) for d, t in MODELOS],
            "treino_yolo11n_finetune": TREINO_YOLO,
            "valores_testados": {k: list(v) for k, v in VALORES.items()},
            "regra": "fixada em 18/11/2026 antes de rodar: maior mAP medio dos quatro modelos no conjunto "
                     "inteiro; no empate (4 casas), o menor valor",
            "escolha": escolha,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"tabela: {saida.relative_to(REPO)}", flush=True)

    if args.val:
        print(f"\n=== valores escolhidos no {VAL} ===", flush=True)
        for filtro, e in escolha.items():
            for detector, treino in MODELOS:
                rodar(VAL, detector, treino, filtro, e["valor"], args.limite)
    print(f"\ntotal: {(time.perf_counter() - inicio) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
