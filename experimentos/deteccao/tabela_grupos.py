"""Tabela do mAP de cada grupo em valor absoluto, sem e com PReNet.

Poe lado a lado o valor de cada grupo, e nao so a diferenca entre chuva e
controle. Junta, por detector:

- recorte "grupo": a chuva inteira e o controle inteiro (metrics.json de cada
  run), com o intervalo de 95% do comparar_grupos.py onde ele existe;
- cada estrato de degradacao ao lado do seu controle pareado
  (avaliar_tipos.py). Aqui o controle e' a media dos sorteios do controle com a
  mesma composicao de scene e timeofday do estrato, nao o controle
  inteiro.

Nao calcula nada novo. Le o que ja foi gravado e confere que as fontes batem
entre si: o valor de grupo do bootstrap tem que ser o do metrics.json, e o
controle das runs com PReNet tem que ser o das runs sem PReNet, porque o
PReNet so roda nas imagens de chuva.

    python experimentos/deteccao/tabela_grupos.py \\
        --baseline resultados/runs/<run_id> [...] --prenet resultados/runs/<run_id> [...]
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CODIGO_RUN, REPO, tabela  # noqa: E402
from deteccao.avaliar import conferir_familia, familia, git  # noqa: E402

MEDIDAS = ["mAP", "AP_pequeno", "AP_medio", "AP_grande"]
TOLERANCIA = 1e-4  # as fontes gravam 4 casas


def ler_run(pasta: Path) -> dict:
    return {"manifest": json.loads((pasta / "manifest.json").read_text(encoding="utf-8")),
            "metrics": json.loads((pasta / "metrics.json").read_text(encoding="utf-8"))}


def ler_csv(arquivo: Path) -> list[dict]:
    with open(arquivo, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def valor(texto: str) -> float | None:
    return float(texto) if texto not in ("", None) else None


def conferir(a: float | None, b: float | None, onde: str) -> None:
    if a is None or b is None or abs(a - b) > TOLERANCIA:
        raise SystemExit(f"fontes nao batem em {onde}: {a} contra {b}")


def parear(baseline: list[dict], prenet: list[dict]) -> list[tuple[dict, dict]]:
    """Uma run sem e uma com PReNet por detector, comparaveis entre si."""
    por_detector = {r["manifest"]["detector"]: r for r in prenet}
    pares = []
    for b in baseline:
        mb = b["manifest"]
        p = por_detector.get(mb["detector"])
        if p is None:
            raise SystemExit(f"falta a run com PReNet do {mb['detector']}")
        conferir_familia([mb, p["manifest"]])
        pares.append((b, p))
    return pares


def linhas_grupo(b: dict, p: dict, bootstrap: dict) -> list[dict]:
    rb, rp = b["metrics"]["recortes"], p["metrics"]["recortes"]
    run_b, run_p = b["manifest"]["run_id"], p["manifest"]["run_id"]
    linhas = []
    for medida in MEDIDAS:
        conferir(rb["grupo=controle"][medida], rp["grupo=controle"][medida], f"{run_p} controle {medida}")
        ic = bootstrap.get((run_b, medida), {})
        if ic:
            conferir(valor(ic["chuva"]), rb["grupo=chuva"][medida], f"{run_b} chuva {medida}")
            conferir(valor(ic["controle"]), rb["grupo=controle"][medida], f"{run_b} controle {medida}")
        ic_p = bootstrap.get((run_p, medida), {})
        linhas.append({
            "detector": b["manifest"]["detector"], "recorte": "grupo", "medida": medida,
            "n_chuva": rb["grupo=chuva"]["n_imagens"], "n_controle": rb["grupo=controle"]["n_imagens"],
            "chuva": rb["grupo=chuva"][medida],
            "chuva_ic95_inf": ic.get("chuva_ic95_inf"), "chuva_ic95_sup": ic.get("chuva_ic95_sup"),
            "chuva_prenet": rp["grupo=chuva"][medida],
            "chuva_prenet_ic95_inf": ic_p.get("chuva_ic95_inf"), "chuva_prenet_ic95_sup": ic_p.get("chuva_ic95_sup"),
            "controle": rb["grupo=controle"][medida],
            "controle_ic95_inf": ic.get("controle_ic95_inf"), "controle_ic95_sup": ic.get("controle_ic95_sup"),
            "run_baseline": run_b, "run_prenet": run_p,
        })
    return linhas


def linhas_estrato(b: dict, p: dict, tipos: dict) -> list[dict]:
    run_b, run_p = b["manifest"]["run_id"], p["manifest"]["run_id"]
    estratos = [e for (r, e, m) in tipos if r == run_b and m == "mAP"]
    linhas = []
    for e in estratos:
        for medida in MEDIDAS:
            lb, lp = tipos[(run_b, e, medida)], tipos[(run_p, e, medida)]
            if not int(lb["n_imagens"]):
                continue
            conferir(valor(lb["controle"]), valor(lp["controle"]), f"{run_p} {e} controle {medida}")
            linhas.append({
                "detector": b["manifest"]["detector"], "recorte": e, "medida": medida,
                "n_chuva": int(lb["n_imagens"]), "n_controle": int(lb["n_imagens"]),
                "chuva": valor(lb["estrato_valor"]),
                "chuva_ic95_inf": valor(lb["estrato_ic95_inf"]), "chuva_ic95_sup": valor(lb["estrato_ic95_sup"]),
                "chuva_prenet": valor(lp["estrato_valor"]),
                "chuva_prenet_ic95_inf": valor(lp["estrato_ic95_inf"]),
                "chuva_prenet_ic95_sup": valor(lp["estrato_ic95_sup"]),
                "controle": valor(lb["controle"]),
                "controle_ic95_inf": valor(lb["controle_ic95_inf"]), "controle_ic95_sup": valor(lb["controle_ic95_sup"]),
                "run_baseline": run_b, "run_prenet": run_p,
            })
    return linhas


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", nargs="+", type=Path, required=True, help="runs sem deraining")
    p.add_argument("--prenet", nargs="+", type=Path, required=True, help="runs com PReNet")
    p.add_argument("--anotador", default="arthur")
    args = p.parse_args()

    pares = parear([ler_run(r) for r in args.baseline], [ler_run(r) for r in args.prenet])
    subconjunto, treino = pares[0][0]["manifest"]["subconjunto"], familia(pares[0][0]["manifest"])
    fonte_grupo = tabela("chuva_controle.csv", subconjunto, treino)
    fonte_tipos = tabela(f"tipos_{args.anotador}.csv", subconjunto, treino)
    bootstrap = {(l["run_id"], l["medida"]): l for l in ler_csv(fonte_grupo) if l["recorte"] == "grupo"}
    tipos = {(l["run_id"], l["estrato"], l["medida"]): l for l in ler_csv(fonte_tipos)}

    linhas = []
    for b, pr in pares:
        linhas += linhas_grupo(b, pr, bootstrap) + linhas_estrato(b, pr, tipos)

    saida = tabela("grupos_absoluto.csv", subconjunto, treino)
    with open(saida, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    origem = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve().relative_to(REPO)).replace("\\", "/"),
        "commit_codigo": git("rev-parse", "HEAD"),
        "codigo_com_alteracoes_nao_comitadas": bool(git("status", "--porcelain", *map(str, CODIGO_RUN))),
        "fontes": [f.name for f in (fonte_grupo, fonte_tipos)] + ["metrics.json de cada run"],
        "runs": [r["manifest"]["run_id"] for par in pares for r in par],
        "controle_no_estrato": "media dos sorteios do controle com a mesma composicao do estrato (avaliar_tipos.py)",
        "ic95_vazio": "intervalo ainda nao calculado para esse valor",
    }
    saida.with_suffix(".json").write_text(json.dumps(origem, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{saida.relative_to(REPO)}: {len(linhas)} linhas, fontes conferidas")
    print("\nmAP x 100 | detector | recorte | n | chuva | chuva com PReNet | controle")
    for l in linhas:
        if l["medida"] == "mAP":
            print(f"{l['detector']:12} {l['recorte']:11} {l['n_chuva']:4}  {100 * l['chuva']:6.2f}  "
                  f"{100 * l['chuva_prenet']:6.2f}  {100 * l['controle']:6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
