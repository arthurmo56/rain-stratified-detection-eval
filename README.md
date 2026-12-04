# rain-stratified-object-detection

Código, dados derivados e resultados do TCC que investiga se estratificar por **tipo de degradação
da chuva** (névoa, rastro, gota na lente) explica variação na queda de desempenho de detectores de
objetos que a média agregada esconde.

A estratificação é por **tipo** de degradação, e não por intensidade de chuva: dentro do grupo de
chuva, os tipos variam de forma quase independente.

Autor: Arthur M. M. Oliveira. Orientador: Silvio Jamil F. Guimarães.

## O que foi avaliado

- Três detectores com pesos do COCO: YOLO11n, EfficientDet-D0 e Faster R-CNN.
- Os mesmos três com ajuste fino no tempo claro do `train` do BDD100K (Colab).
- LocateAnything-3B, sem ajuste fino.
- Dois métodos de deraining antes da detecção (PReNet e DeRaindrop) e três filtros clássicos
  (máscara de nitidez, gaussiano e mediana).

Base: imagens de chuva da `val` do BDD100K, anotadas à mão por tipo de degradação, contra um
controle de tempo claro pareado por cena e hora do dia.

## Pastas

| Pasta | Conteúdo |
|---|---|
| `experimentos/` | código: preparo dos dados, anotação, detecção, deraining, avaliação e análises |
| `experimentos/notebooks/` | notebooks e scripts que rodaram no Google Colab (ajuste fino, DeRaindrop, LocateAnything) |
| `resultados/` | runs, métricas, predições, tabelas, treinos e figuras. Detalhes em `resultados/README.md` |
| `pesos/finetune/` | os pesos (`best.pt`) de cada ajuste fino, um por `treino_id` |
| `artigo/` | artigo em LaTeX (formato SBC) e figuras |

O protocolo de anotação está em `experimentos/anotacao/criterios.md`.

## O que fica fora

Os scripts procuram estas pastas **um nível acima** do repositório, pelo `experimentos/config/caminhos.py`:

| Pasta | Conteúdo |
|---|---|
| `100k/` | imagens do BDD100K (`100k/train`, `100k/val`) |
| `100k_labels/100k/` | rótulos do BDD100K no formato Scalabel, um JSON por imagem |
| `100k_labels_coco/` | verdade em formato COCO, gerada por `experimentos/dados/scalabel_para_coco.py` |
| `100k_deraining/` | imagens depois do deraining, uma pasta por execução |
| `coco/` | COCO val2017 (`val2017/` e `annotations/instances_val2017.json`), só para conferir o pipeline |
| `pesos/` | pesos pré-treinados no COCO (`yolo11/yolo11n.pt` e `torch/`, baixados da origem oficial) |
| `finetune/colab/` | pacotes montados localmente para subir ao Google Drive |

O BDD100K não pode ser redistribuído e precisa ser baixado do site oficial. O código de terceiros
(PReNet e DeRaindrop) é clonado em `vendor/`, num commit fixado, por
`python experimentos/config/setup_vendor.py`.

As imagens em `resultados/figuras/`, nas pastas `caixas/` dos smoke tests e em `artigo/figuras/*.jpg`
vêm do BDD100K e seguem a licença dele (uso de pesquisa e educacional).

## Ambiente

Python 3.13, em CPU. Versões exatas em `requirements.txt`:

```bash
python -m pip install -r requirements.txt
python experimentos/config/caminhos.py
```

O segundo comando confere se o dataset está no lugar esperado. A `ultralytics` às vezes tenta
instalar pacotes sozinha; para evitar, defina `YOLO_OFFLINE=1` antes de rodar.

Tudo roda a partir da raiz do repositório.

## Como rodar

### Um detector numa imagem

```bash
python experimentos/deteccao/ver_imagem.py c5d864fa-20290c25
python experimentos/deteccao/ver_imagem.py b2156f8e-72e1547c --detector fasterrcnn
python experimentos/deteccao/ver_imagem.py caminho/da/foto.jpg --limiar 0.5
```

Roda os três detectores (ou um, com `--detector yolo11n`, `efficientdet` ou `fasterrcnn`) e salva
uma figura por detector em `resultados/figuras/ver_imagem/`. Com o nome de uma imagem da val do
BDD100K, desenha também a verdade. Entram as caixas com score a partir de 0,3.

| Cor | O que é |
|---|---|
| verde | verdade que entra no mAP |
| cinza | verdade fora do mAP: `traffic sign` e `rider` |
| magenta | predição de classe com equivalente no BDD100K |
| laranja | predição de classe sem equivalente, que o mAP não vê (por exemplo, gotas detectadas como `bird`) |

### Experimento

```bash
# detectores num conjunto de resultados/conjuntos/ (--limite 20 faz um smoke test)
python experimentos/deteccao/rodar.py --conjunto pareado_completo_3para1 --limite 20
python experimentos/deteccao/rodar.py --conjunto pareado_completo_3para1

# com os pesos de um ajuste fino (pesos/finetune/<treino_id>/best.pt)
python experimentos/deteccao/rodar.py --conjunto pareado_completo_3para1 --detectores yolo11n --treino <treino_id>

# PReNet nas imagens de chuva, depois os detectores na saída
python experimentos/deraining/prenet.py --conjunto pareado_completo_3para1
python experimentos/deteccao/rodar.py --conjunto pareado_completo_3para1 --deraining <run_id>

# filtro clássico antes da detecção
python experimentos/deteccao/rodar.py --conjunto pareado_completo_3para1 --filtro gaussiano --valor 1

# chuva contra controle e por tipo de degradação, com intervalo por bootstrap
python experimentos/deteccao/comparar_grupos.py resultados/runs/<run_id> [...] --conjunto pareado_3para1_sem_descarte
python experimentos/deteccao/avaliar_tipos.py resultados/runs/<run_id> [...] --conjunto pareado_3para1_sem_descarte

# anotação do tipo de degradação
python experimentos/anotacao/anotar.py --anotador arthur
```

Cada run vai para `resultados/runs/<run_id>/`, com manifest, métricas e predições, e ganha linhas
em `resultados/index.csv`. Quando a pasta é um repositório git, as runs de verdade gravam o commit
do código no manifest e recusam rodar com alteração não comitada nos scripts de que dependem. As tabelas vão para
`resultados/tabelas/<conjunto>/`. A ordem dos scripts das análises A1 a A6 está no fim de
`resultados/tabelas/pareado_3para1_sem_descarte/relatorio_a1a4.md`.

As predições das runs estão compactadas (`predictions.json.gz`); o `resultados/README.md` mostra
como descompactar antes de refazer uma tabela.

### Google Colab

Os treinos e os modelos grandes rodaram no Colab, a partir de uma pasta `tcc_finetune` no Google
Drive. Os pacotes de dados são montados localmente (`experimentos/dados/treino_yolo.py` e
`experimentos/dados/pacote_sondagem.py`, em `../finetune/colab/`) e sobem para essa pasta junto com
os scripts.

| Notebook | Script | O que faz |
|---|---|---|
| `treino_yolo11n.ipynb` | (ultralytics) | ajuste fino do YOLO11n |
| `treino_fasterrcnn.ipynb`, `treino_efficientdet.ipynb` | `treinar_finetune.py` | ajuste fino do Faster R-CNN e do EfficientDet-D0 |
| `treino_efficientdet_v2.ipynb` | `treinar_efficientdet_v2.py` | retreino do EfficientDet-D0 com variação de escala e média móvel dos pesos |
| `deraindrop_colab.ipynb` | `experimentos/deraining/deraindrop_nucleo.py` | DeRaindrop nas imagens de chuva |
| `sondagem_locateanything.ipynb` | `sondar_locateanything.py` | LocateAnything-3B nas imagens do conjunto |

Depois de cada treino, `manifest_treino.json`, `results.csv` e `uso_maquina.csv` vão para
`resultados/treinos/<treino_id>/`, e o `best.pt` vai para `pesos/finetune/<treino_id>/`.

O `best.pt` do Faster R-CNN com ajuste fino tem 159 MB, acima do limite de arquivo do GitHub, e é
distribuído à parte, como anexo de release.

## Artigo

`artigo/main.tex` compila com `pdflatex` e `bibtex` (`sbc-template.sty` e `sbc.bst` estão na pasta).
Os comentários no código-fonte indicam a tabela de `resultados/` de onde sai cada número.
