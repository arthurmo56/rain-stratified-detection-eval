# Resultados

Tudo o que os scripts de `experimentos/` gravaram. Todo número do artigo sai de um arquivo desta
pasta, e os comentários do `artigo/main.tex` dizem de qual.

## Estrutura

```
index.csv              uma linha por run e recorte (todas, grupo=chuva, grupo=controle), com mAP e mAP_50
rainy_index.csv        as 7.127 imagens de chuva do BDD100K (5.083 train, 738 val, 1.306 test)
anotacao/arthur.csv    tipo de degradação de cada imagem de chuva da val (névoa, rastro, gota, reflexo,
                       descartar, dúvida), com o tempo gasto em cada uma
conjuntos/             listas de imagens, sorteadas uma vez com semente 42 e congeladas
runs/<run_id>/         manifest.json, metrics.json e predictions.json.gz (formato COCO)
smoke/<run_id>/        testes em poucas imagens, com as caixas desenhadas em caixas/; nunca entram em tabela
deraining/<id>/        manifest de cada execução do PReNet e do DeRaindrop
treinos/<treino_id>/   ajuste fino no Colab: manifest_treino.json, results.csv, uso_maquina.csv
sondagens/<id>/        LocateAnything nas folhas de casos extremos: texto cru do modelo, caixas e contagens
tabelas/               tabelas e relatórios, uma pasta por conjunto
casos_extremos/        leitura das folhas de casos extremos (resultados/figuras/casos_extremos/)
figuras/               figuras geradas pelos scripts, com imagens do BDD100K
```

## Conjuntos

| Arquivo | Imagens | Uso |
|---|---|---|
| `chuva_val_completo.csv` | 738 de chuva da val | base da anotação |
| `pareado_completo.csv` | 732 de chuva e 732 claras | primeira comparação, pareada por cena e hora do dia |
| `pareado_diurno.csv` | 391 e 391 | o mesmo, só de dia |
| `pareado_completo_3para1.csv` | 730 de chuva e 2.190 claras | comparação com controle três vezes maior |
| `pareado_3para1_sem_descarte.csv` | 625 de chuva e 1.875 claras | o anterior sem as imagens descartadas na anotação; é o conjunto do artigo |
| `treino_claro.csv` | 35.412 de treino e 2.000 de validação, do train | ajuste fino no tempo claro |
| `treino_chuva_varredura.csv` | 500 de chuva do train | escolher o parâmetro dos filtros fora do val |
| `coco_val2017.csv` | 5.000 do COCO val2017 | conferir o pipeline contra o mAP publicado de cada detector |

O controle é de tempo claro, pareado com a chuva por `scene` e `timeofday`. O grupo claro da val é
mais noturno que o de chuva, então comparar os totais sem parear misturaria o efeito da chuva com o
da noite.

Nas 625 imagens de chuva do conjunto do artigo, os estratos exclusivos da anotação são: sem tipo
(201), só névoa (56), só gota (308) e combinação (60). Nenhuma tem só rastro.

## Runs

`run_id` tem o formato `AAAAMMDD-HHMM-<detector>[-finetune]-<conjunto>-<pré-processamento>`. Uma run
nunca é sobrescrita: rodar de novo gera outro `run_id`.

O `manifest.json` registra detector, checkpoint e sha256, treino de origem (no ajuste fino),
mapeamento de classes, pré-processamento, conjunto e sha256, semente, versões das bibliotecas,
hardware e duração. O `metrics.json` traz o resumo do COCOeval por recorte.

Runs com `checkpoint_treino` ou `mapeamento_classes` diferentes não entram na mesma tabela: a
diferença entre elas não isolaria a chuva. Por isso as tabelas das runs com ajuste fino ficam numa
subpasta com o `treino_id`, e as do LocateAnything em `locateanything/`.

Os manifests guardam o commit e, em alguns casos, o sha256 dos scripts que geraram cada
resultado, numa versão anterior deste código. Os scripts daqui fazem o mesmo cálculo: mudaram
comentários, mensagens, campos descritivos dos manifests e o caminho dos pesos do ajuste fino.
Por isso esses commits e hashes de script não batem com os arquivos daqui. Os hashes que o código
confere ao rodar (conjuntos, pesos, `best.pt`) continuam valendo.

As predições estão compactadas. Para descompactar todas:

```bash
python -c "import gzip, shutil, pathlib; [shutil.copyfileobj(gzip.open(p), open(p.with_suffix(''), 'wb')) for p in pathlib.Path('resultados').rglob('predictions.json.gz')]"
```

## Tabelas do conjunto do artigo

Em `tabelas/pareado_3para1_sem_descarte/` (e nas subpastas de cada ajuste fino e do LocateAnything):

| Arquivo | O que mede |
|---|---|
| `chuva_controle.csv` | mAP e AP por tamanho, chuva contra controle, com intervalo de 95% por bootstrap |
| `tipos_arthur.csv` | o mesmo, por estrato de degradação da anotação |
| `precisao_chuva_controle.csv` | caixas finais (corte de score 0,3): cobertura, precisão e F1 |
| `destino_chuva_controle.csv` | destino de cada objeto da verdade: achado ou sem caixa |
| `erros_tide.csv` | decomposição dos erros com o TIDE |
| `prenet_arthur.csv`, `deraindrop_arthur.csv` | efeito do deraining, por estrato |
| `nitidez_arthur.csv`, `gaussiano_arthur.csv`, `mediana_arthur.csv` | efeito dos filtros clássicos, por estrato |
| `interacao_estratos.csv` | A1: diferença entre estratos |
| `precisao_cortes.csv` | A2: caixas finais em outros cortes de score |
| `ap50_chuva_controle.csv` | A3a: AP50, AP70 e mAP nas mesmas reamostras |
| `score_acertos.csv` | A3b: score das caixas certas |
| `cobertura_por_corte.csv` | A3c: cobertura em cada corte de score |
| `multiplas_comparacoes.csv` | A4: contagem das comparações fora do acaso |
| `composicao_objetos.csv`, `cobertura_nao_ocluidos.csv` | A5: composição dos objetos e cobertura sem os ocluídos |
| `erros_chuva_controle.csv` | A6: erros por imagem de cada tipo do TIDE, chuva contra controle |
| `precisao_cortes_iou70.csv`, `encaixe_iou.csv` | caixas finais com IoU 0,7 e encaixe das caixas |

Os relatórios `relatorio_a1a4.md` e `relatorio_a5a6.md` resumem as análises A1 a A6.
`tabelas/treino_chuva_varredura/varredura_filtros.csv` tem a escolha do parâmetro dos filtros.
