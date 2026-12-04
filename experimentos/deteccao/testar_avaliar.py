"""Testa o avaliar.py passando a propria verdade como predicao.

Se a verdade e' a predicao, o mAP tem que dar 1,0 em todo recorte e em toda
classe com verdade. Qualquer coisa abaixo disso e' erro de mapeamento de classe,
de formato de caixa ou de recorte, que numa run de verdade passaria por queda
causada pela chuva.

A predicao falsa tambem exercita as duas regras do mapeamento de classes:
- cada rider vira uma deteccao person com score acima de todas as outras.
  Como rider e' regiao ignorada, elas nao podem virar falso positivo. Se
  virassem, ficariam no topo da curva e o AP de person cairia (com score
  abaixo das outras ficariam no fim da curva e o teste nao enxergaria);
- cada traffic sign vira uma deteccao stop sign, que nao tem equivalente e tem
  que ir para os descartes, nao para o mAP.

E um teste negativo, para o teste saber falhar: deslocar cada classe para a
vizinha na lista do COCO (carro vira moto) tem que derrubar o mAP.

    python experimentos/deteccao/testar_avaliar.py --conjunto pareado_completo
"""

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.caminhos import CONJUNTOS, SPLIT_AVALIACAO, labels_coco  # noqa: E402
from deteccao.avaliar import COCO_PARA_BDD, avaliar_run  # noqa: E402
from deteccao.coco import COCO80_PARA_ID, NOMES_COCO  # noqa: E402

VERDADE = labels_coco()
ID_COCO = {nome: i for i, nome in NOMES_COCO.items()}
BDD_PARA_COCO = {bdd: ID_COCO[coco] for coco, bdd in COCO_PARA_BDD.items()}
BDD_PARA_COCO.update({"rider": ID_COCO["person"], "traffic sign": ID_COCO["stop sign"]})
SCORE = {"rider": 1.0}  # as demais ficam em 0,9


def predicoes_da_verdade(ids: set[int], deslocar: bool = False) -> list:
    doc = json.loads(VERDADE.read_text(encoding="utf-8"))
    nome = {c["id"]: c["name"] for c in doc["categories"]}
    saida = []
    for a in doc["annotations"]:
        if a["image_id"] not in ids:
            continue
        cid = BDD_PARA_COCO[nome[a["category_id"]]]
        if deslocar:
            cid = COCO80_PARA_ID[(COCO80_PARA_ID.index(cid) + 1) % 80]
        saida.append({"image_id": a["image_id"], "category_id": cid, "bbox": a["bbox"],
                      "score": SCORE.get(nome[a["category_id"]], 0.9)})
    return saida


def rodar(conjunto: Path, deslocar: bool) -> dict:
    with open(conjunto, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    with tempfile.TemporaryDirectory() as tmp:
        pasta = Path(tmp)
        (pasta / "manifest.json").write_text(json.dumps({
            "run_id": "teste-verdade-como-predicao", "status": "concluida", "smoke_test": True,
            "split": SPLIT_AVALIACAO, "subconjunto": conjunto.name,
            "subconjunto_sha256": hashlib.sha256(conjunto.read_bytes()).hexdigest(),
            "n_imagens": len(linhas)}), encoding="utf-8")
        preds = predicoes_da_verdade({int(l["image_id"]) for l in linhas}, deslocar)
        (pasta / "predictions.json").write_text(json.dumps(preds), encoding="utf-8")
        return avaliar_run(pasta, indexar=False)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--conjunto", default="pareado_completo")
    args = p.parse_args()
    conjunto = CONJUNTOS / f"{args.conjunto}.csv"
    falhas = []

    m = rodar(conjunto, deslocar=False)
    for nome, r in m["recortes"].items():
        if r["mAP"] != 1.0:
            falhas.append(f"{nome}: mAP {r['mAP']}, esperado 1,0")
        for classe, c in r["por_classe"].items():
            if c["n_verdade"] and c["AP"] != 1.0:
                falhas.append(f"{nome}, {classe}: AP {c['AP']} com {c['n_verdade']} caixas, esperado 1,0")
            if not c["n_verdade"] and c["AP"] is not None:
                falhas.append(f"{nome}, {classe}: AP {c['AP']} sem nenhuma caixa na verdade")

    doc = json.loads(VERDADE.read_text(encoding="utf-8"))
    nome_cat = {c["id"]: c["name"] for c in doc["categories"]}
    ids = {int(l["image_id"]) for l in csv.DictReader(open(conjunto, encoding="utf-8"))}
    n = {k: sum(1 for a in doc["annotations"] if a["image_id"] in ids and nome_cat[a["category_id"]] == k)
         for k in ("rider", "traffic sign")}
    todas = m["recortes"]["todas"]
    if todas["n_regioes_ignoradas"] != n["rider"]:
        falhas.append(f"regioes ignoradas {todas['n_regioes_ignoradas']}, a verdade tem {n['rider']} rider")
    placas = sum(d["por_classe_coco"].get("stop sign", {}).get("total", 0) for d in m["descartes"].values())
    if placas != n["traffic sign"]:
        falhas.append(f"{placas} stop sign descartadas, a verdade tem {n['traffic sign']} traffic sign")
    print(f"verdade como predicao: {len(m['recortes'])} recortes, mAP de 'todas' = {todas['mAP']}, "
          f"{todas['n_regioes_ignoradas']} rider ignorados, {placas} traffic sign descartadas")

    ruim = rodar(conjunto, deslocar=True)["recortes"]["todas"]["mAP"]
    print(f"classes deslocadas para a vizinha: mAP de 'todas' = {ruim}")
    if ruim is None or ruim >= 0.5:
        falhas.append(f"com as classes deslocadas o mAP deu {ruim}: o teste nao detecta erro de mapeamento")

    print("\n".join(["", "FALHOU:", *falhas]) if falhas else "\nOK")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
