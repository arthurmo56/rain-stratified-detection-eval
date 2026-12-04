"""Quantas caixas cada detector desenha e quantas acertam um objeto.

O destino_objetos.csv responde "dos objetos, quantos foram achados" (revocacao).
Esta tabela responde o outro lado, "das caixas, quantas acertaram um objeto"
(precisao), com score >= LIMIAR_DESCARTE, por detector e grupo. Serve para
explicar por que o Faster R-CNN acha mais objetos e erra mais caixas.

A precisao e' aproximada: achados (do erros_por_imagem.csv) dividido pelas
caixas de classe avaliada. Caixa repetida no mesmo objeto conta como erro, e
caixa sobre regiao ignorada (rider) entra no denominador.

Le o erros_por_imagem.csv do decompor_erros.py e os predictions.json das runs.

    python experimentos/deteccao/caixas_por_imagem.py resultados/runs/<run_id> [...]
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CODIGO_RUN, REPO, tabela  # noqa: E402
from deteccao.avaliar import LIMIAR_DESCARTE, base_da_run, conferir_familia, familia, git  # noqa: E402
from deteccao.coco import NOMES_COCO  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path, help="pastas resultados/runs/<run_id>")
    args = p.parse_args()

    manifests = [json.loads((r / "manifest.json").read_text(encoding="utf-8")) for r in args.runs]
    conferir_familia(manifests)
    origem_imagens = tabela("erros_por_imagem.csv", manifests[0]["subconjunto"], familia(manifests[0]))

    linhas = []
    for pasta, m in zip(args.runs, manifests):
        _, regras = base_da_run(m)
        grupo, conta = {}, defaultdict(Counter)
        with open(origem_imagens, encoding="utf-8") as f:
            for l in csv.DictReader(f):
                if l["run_id"] != m["run_id"]:
                    continue
                g = grupo[int(l["image_id"])] = l["grupo"]
                conta[g]["imagens"] += 1
                conta[g]["objetos"] += int(l["n_pequeno"]) + int(l["n_medio_grande"])
                conta[g]["achados"] += int(l["achado_pequeno"]) + int(l["achado_medio_grande"])
                conta[g]["caixas_no_fundo"] += int(l["caixas_no_fundo"])
        if not grupo:
            raise SystemExit(f"{m['run_id']} nao esta em {origem_imagens.name}: rode o decompor_erros.py antes")
        for d in json.loads((pasta / "predictions.json").read_text(encoding="utf-8")):
            g = grupo.get(d["image_id"])
            if g is None or d["score"] < LIMIAR_DESCARTE:
                continue
            avaliada = NOMES_COCO[d["category_id"]] in regras["para"]
            conta[g]["caixas_avaliadas" if avaliada else "caixas_sem_equivalente"] += 1
        for g in sorted(conta):
            c = conta[g]
            linhas.append({
                "run_id": m["run_id"], "detector": m["detector"], "preprocessamento": m["preprocessamento"],
                "grupo": g, "n_imagens": c["imagens"], "n_objetos": c["objetos"], "achados": c["achados"],
                "caixas_avaliadas": c["caixas_avaliadas"], "caixas_sem_equivalente": c["caixas_sem_equivalente"],
                "caixas_no_fundo": c["caixas_no_fundo"],
                "caixas_avaliadas_por_imagem": round(c["caixas_avaliadas"] / c["imagens"], 2),
                "fracao_objetos_achados": round(c["achados"] / c["objetos"], 4),
                "fracao_caixas_que_acertam": round(c["achados"] / c["caixas_avaliadas"], 4),
                "caixas_no_fundo_por_imagem": round(c["caixas_no_fundo"] / c["imagens"], 2),
            })

    saida = origem_imagens.with_name("caixas_por_imagem.csv")
    with open(saida, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    origem = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve().relative_to(REPO)).replace("\\", "/"),
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": bool(git("status", "--porcelain", *map(str, CODIGO_RUN))),
        "runs": [m["run_id"] for m in manifests],
        "fonte_dos_achados": origem_imagens.name,
        "limiar_score": LIMIAR_DESCARTE,
        "unidades": "contagens; fracoes de 0 a 1; fracao_caixas_que_acertam e' aproximada (ver o script)",
    }
    saida.with_suffix(".json").write_text(json.dumps(origem, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{saida.relative_to(REPO)}")
    for l in linhas:
        print(f"{l['detector']:12} {l['preprocessamento']:7} {l['grupo']:9} caixas/imagem "
              f"{l['caixas_avaliadas_por_imagem']:5.1f} | acertam {100 * l['fracao_caixas_que_acertam']:5.1f}% | "
              f"objetos achados {100 * l['fracao_objetos_achados']:5.1f}% | no fundo/imagem "
              f"{l['caixas_no_fundo_por_imagem']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
