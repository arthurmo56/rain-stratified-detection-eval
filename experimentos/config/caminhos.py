"""Caminhos do projeto, definidos em um lugar so.

O dataset BDD100K, os PDFs dos artigos e o texto extraido ficam FORA do
repositorio, um nivel acima. Isto existe para que nenhum script tenha caminho
absoluto cravado: o repositorio precisa continuar funcionando se a pasta mudar
de lugar ou de maquina.

Uso:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from config.caminhos import imagens, labels, RAINY_INDEX
"""

from pathlib import Path

# experimentos/config/caminhos.py -> sobe 3 niveis ate a raiz do repositorio
REPO = Path(__file__).resolve().parents[2]

# A pasta que contem o repositorio. O dataset vive aqui, fora do versionamento.
TCC = REPO.parent

# --- fora do repositorio -------------------------------------------------
IMAGENS = TCC / "100k"                      # 100k/train, 100k/val, 100k/test
LABELS = TCC / "100k_labels" / "100k"       # JSON Scalabel por imagem
ARTIGOS = TCC / "artigos"                   # PDFs, direito autoral
TXT = TCC / "_txt"                          # texto extraido dos PDFs

# Anotacao convertida para COCO. Derivada, regeneravel, e grande demais para o
# repositorio (a val inteira passa de 5 MB).
# O Scalabel original em LABELS nunca e' sobrescrito.
LABELS_COCO = TCC / "100k_labels_coco"

# Pesos dos detectores pre-treinados no COCO, fora do repositorio. Centenas de
# MB, baixados da origem oficial; o hash de cada arquivo vai no manifest de
# cada run.
PESOS = TCC / "pesos"

# Imagens depois do deraining, uma pasta por execucao do metodo. Derivadas do
# BDD100K, que nao pode ser redistribuido, e grandes demais para o repositorio.
DERAINING = TCC / "100k_deraining"

# Pacote do fine-tune no Colab: imagens do tempo claro do train, rotulos no
# formato do YOLO e pesos iniciais, numa pasta que sobe inteira para o Google
# Drive. Derivado do BDD100K, que nao pode ser redistribuido: o Drive fica
# privado e nada daqui entra no repositorio.
FINETUNE = TCC / "finetune"

# COCO val2017 (val2017/ e annotations/instances_val2017.json). Nao e' base do
# estudo: serve so para conferir o pipeline contra o mAP publicado dos tres
# detectores. As runs nele avaliam as 80 classes do COCO e nao se comparam as
# do BDD100K.
COCO = TCC / "coco"
CONJUNTO_COCO = "coco_val2017"

# --- dentro do repositorio -----------------------------------------------
EXPERIMENTOS = REPO / "experimentos"
RESULTADOS = REPO / "resultados"
CONJUNTOS = RESULTADOS / "conjuntos"
RUNS = RESULTADOS / "runs"
# Smoke tests: mesma estrutura de uma run, mas nunca entram no index.csv nem
# em tabela. Existem para olhar as caixas antes de confiar no pipeline.
SMOKE = RESULTADOS / "smoke"
# Codigo de que o resultado de uma run depende. Run de verdade exige estes
# caminhos sem alteracao nao comitada; o resto de experimentos/ (anotacao,
# dados) pode estar em edicao enquanto ela roda.
CODIGO_RUN = [EXPERIMENTOS / "deteccao", EXPERIMENTOS / "deraining", EXPERIMENTOS / "config"]
# Manifest de cada execucao de deraining. As imagens ficam em DERAINING.
RESULTADOS_DERAINING = RESULTADOS / "deraining"
TABELAS = RESULTADOS / "tabelas"
# Um treino de fine-tune por pasta: manifest_treino.json, results.csv,
# args.yaml e uso_maquina.csv. O best.pt fica em PESOS_FINETUNE / <treino_id>.
TREINOS = RESULTADOS / "treinos"
# Pesos dos fine-tunes: um best.pt por treino, em pesos/finetune/<treino_id>/.
PESOS_FINETUNE = REPO / "pesos" / "finetune"
# Uma sondagem do LocateAnything por pasta: o texto cru do modelo e o
# manifest, como sairam do Colab, e as caixas e contagens lidas desse texto.
SONDAGENS = RESULTADOS / "sondagens"
# Rotulos de tipo de degradacao, um CSV por anotador (experimentos/anotacao/anotar.py)
ANOTACAO = RESULTADOS / "anotacao"
FIGURAS = RESULTADOS / "figuras"
INDICE_RUNS = RESULTADOS / "index.csv"
RAINY_INDEX = RESULTADOS / "rainy_index.csv"
ARTIGO = REPO / "artigo"

# Codigo de terceiros (IA-YOLO, PReNet), clonado em commit fixado. Fora do
# versionamento.
VENDOR = REPO / "vendor"

# Split de avaliacao. Os rotulos de test em disco nao sao oficiais.
SPLIT_AVALIACAO = "val"

SEED = 42


def imagens(split: str = SPLIT_AVALIACAO) -> Path:
    """Pasta de imagens de um split."""
    return IMAGENS / split


def labels(split: str = SPLIT_AVALIACAO) -> Path:
    """Pasta de anotacoes Scalabel de um split."""
    return LABELS / split


def labels_coco(split: str = SPLIT_AVALIACAO, conjunto: str | None = None) -> Path:
    """Arquivo COCO de um split, ou so das imagens de um conjunto dele.

    O do split inteiro sai do experimentos/dados/scalabel_para_coco.py. O de um
    conjunto do train sai do script que monta o conjunto: o train inteiro tem
    70 mil imagens e nenhuma run usa todas.
    """
    return LABELS_COCO / (f"bdd100k_{split}_{conjunto}_coco.json" if conjunto else f"bdd100k_{split}_coco.json")


def base(conjunto: str) -> dict:
    """Base de um conjunto: nome, split, pasta das imagens e verdade em formato COCO.

    So o conjunto coco_val2017 e' do COCO; todos os outros sao do BDD100K. Os
    conjuntos com nome comecando em "treino_" sao do train: servem para escolher
    um parametro fora do val, que e' o conjunto de teste, nunca para
    resultado do estudo. A verdade e' o arquivo COCO so das imagens do conjunto.
    """
    nome = Path(conjunto).stem
    if nome == CONJUNTO_COCO:
        return {"dataset": "COCO", "split": "val2017", "imagens": COCO / "val2017",
                "verdade": COCO / "annotations" / "instances_val2017.json"}
    if nome.startswith("treino_"):
        return {"dataset": "BDD100K", "split": "train", "imagens": imagens("train"),
                "verdade": labels_coco("train", nome)}
    return {"dataset": "BDD100K", "split": SPLIT_AVALIACAO, "imagens": imagens(),
            "verdade": labels_coco()}


def run(run_id: str) -> Path:
    """Pasta de uma execucao. Nunca sobrescreva uma existente."""
    return RUNS / run_id


def tabela(nome: str, subconjunto: str, treino: str | None = None) -> Path:
    """Arquivo de uma tabela feita com as runs de um conjunto.

    Cada conjunto tem a sua pasta, para a tabela de um nao sobrescrever a do
    outro. As do pareado_completo ficam na raiz de TABELAS. As runs de um
    fine-tune sao outra familia: ficam numa subpasta com o treino_id, dentro
    da pasta do conjunto.
    """
    conjunto = Path(subconjunto).stem
    if treino:
        pasta = TABELAS / conjunto / treino
    else:
        pasta = TABELAS if conjunto == "pareado_completo" else TABELAS / conjunto
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta / nome


def verificar() -> list[str]:
    """Devolve a lista de caminhos externos que estao faltando.

    Lista vazia significa que o ambiente esta montado. Chame no inicio de
    qualquer script que dependa do dataset, para falhar cedo e com mensagem
    clara em vez de estourar no meio de um loop de 7 mil imagens.
    """
    faltando = []
    for nome, caminho in (
        ("imagens", IMAGENS),
        ("labels", LABELS),
        ("imagens/val", imagens("val")),
        ("labels/val", labels("val")),
    ):
        if not caminho.exists():
            faltando.append(f"{nome}: {caminho}")
    return faltando


if __name__ == "__main__":
    print(f"repositorio: {REPO}")
    print(f"dataset:     {IMAGENS}")
    ausentes = verificar()
    if ausentes:
        print("\nFALTANDO:")
        for item in ausentes:
            print(f"  - {item}")
    else:
        print("\nTodos os caminhos externos existem.")
