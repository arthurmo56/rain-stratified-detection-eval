# Leitura dos casos extremos

Uma seção por folha de `resultados/figuras/casos_extremos/`. A escolha e as contagens estão em `resultados/tabelas/pareado_completo_3para1/casos_extremos.csv`, gerados pelo `experimentos/deteccao/folhas_casos.py`.

Cada folha tem a foto original e as caixas dos três detectores, com score a partir de 0,3. Verde é verdade no mAP, cinza é verdade fora dele, magenta é predição avaliada e laranja é predição de classe sem equivalente.

Para cada caso, anotar o que se vê nos objetos perdidos e nas caixas no fundo: atrás de uma gota, na névoa, no escuro, cortado na borda, pequeno demais, ou nada de estranho.

## Leitura geral

*02/11, parcial (folhas 01 a 06 e 12). Leitura de Arthur.*

A maior dificuldade é identificar objetos médios e pequenos, a certa distância de onde a foto foi
tirada. Em cenas com carros e pessoas próximos, os três detectores acham. A gota na lente atrapalha
bastante nas imagens com muita gota. O problema pode estar relacionado a os modelos não estarem
acostumados com o dataset.

*05/11, folhas 21 a 24 (controle, tempo claro). Leitura de Arthur.*

No tempo claro acontece a mesma coisa: os objetos mais próximos são achados, e os mais distantes,
não. O Faster R-CNN acha bem mais que o YOLO11n e o EfficientDet-D0, mas marca muitos objetos de
classe sem equivalente. Nem todos são erro: parte são objetos reais que o BDD100K não anota.

## 01 · c595de6c-1fe5d3df.jpg

- Por que está aqui: exemplo de Arthur. Recorte so_gota, rótulos de Arthur: gota, reflexo, dawn/dusk.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 1 de 12 / 4 de 12 / 0 de 12.
- Caixas no fundo: 0 / 0 / 0.

O que vejo: nada demais.

## 02 · b9d34460-eb5b8d34.jpg

- Por que está aqui: exemplo de Arthur. Recorte combinacao, rótulos de Arthur: névoa, gota, reflexo, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 1 de 9 / 3 de 9 / 0 de 9.
- Caixas no fundo: 0 / 1 / 3.

O que vejo: nada demais.

## 03 · c5d864fa-20290c25.jpg

- Por que está aqui: exemplo de Arthur. Recorte so_gota, rótulos de Arthur: gota, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 4 de 9 / 5 de 9 / 0 de 9.
- Caixas no fundo: 0 / 0 / 4.

O que vejo: nada demais.

## 04 · c038cdca-4df5e979.jpg

- Por que está aqui: exemplo de Arthur. Recorte so_gota, rótulos de Arthur: gota, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 4 de 4 / 3 de 4 / 1 de 4.
- Caixas no fundo: 2 / 2 / 2.

O que vejo: excelente exemplo. Os três detectores erram, com predições
malucas. A caixa de score 0,3 não é o que mais pesa no mAP, mas mostra que a gota está gerando
confusão.

## 05 · bca10f4f-2deaf782.jpg

- Por que está aqui: sem_tipo: mais medios e grandes sem caixa. Recorte sem_tipo, rótulos de Arthur: reflexo, night.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 9 de 16 / 11 de 16 / 7 de 16.
- Caixas no fundo: 0 / 0 / 1.

O que vejo: bom exemplo, com muita informação e muitos objetos. Mesmo com score 0,3, falta muita
caixa. Não acha as pessoas na frente do carro; na extrema direita acha uma pessoa só. Não acha os
semáforos.

## 06 · bcc5eb03-0660b926.jpg

- Por que está aqui: sem_tipo: mais medios e grandes sem caixa. Recorte sem_tipo, rótulos de Arthur: reflexo, night.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 11 de 11 / 9 de 11 / 6 de 11.
- Caixas no fundo: 0 / 0 / 3.

O que vejo: o YOLO11n e o EfficientDet-D0 foram pífios. Marcaram muito pouca coisa, com muita
informação na tela.

## 07 · c1b93aa0-3f3c05a3.jpg

- Por que está aqui: sem_tipo: mais caixas no fundo. Recorte sem_tipo, rótulos de Arthur: reflexo, night.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 9 de 9 / 6 de 9 / 3 de 9.
- Caixas no fundo: 0 / 1 / 15.

O que vejo:

## 08 · bf1af4ce-dcf62242.jpg

- Por que está aqui: sem_tipo: mais caixas no fundo. Recorte sem_tipo, rótulos de Arthur: reflexo, night.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 4 de 11 / 7 de 11 / 1 de 11.
- Caixas no fundo: 0 / 0 / 15.

O que vejo:

## 09 · b447a3cf-10656b18.jpg

- Por que está aqui: so_gota: mais medios e grandes sem caixa. Recorte so_gota, rótulos de Arthur: gota, reflexo, night.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 15 de 16 / 15 de 16 / 11 de 16.
- Caixas no fundo: 1 / 1 / 3.

O que vejo:

## 10 · c11a0015-fc7c0b35.jpg

- Por que está aqui: so_gota: mais medios e grandes sem caixa. Recorte so_gota, rótulos de Arthur: gota, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 13 de 13 / 10 de 13 / 10 de 13.
- Caixas no fundo: 0 / 0 / 0.

O que vejo:

## 11 · b2156f8e-72e1547c.jpg

- Por que está aqui: so_gota: mais caixas no fundo. Recorte so_gota, rótulos de Arthur: gota, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 0 de 0 / 0 de 0 / 0 de 0.
- Caixas no fundo: 0 / 1 / 21.

O que vejo:

## 12 · beaa8787-b07dfe8e.jpg

- Por que está aqui: so_gota: mais caixas no fundo. Recorte so_gota, rótulos de Arthur: gota, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 5 de 9 / 7 de 9 / 0 de 9.
- Caixas no fundo: 0 / 1 / 19.

O que vejo: muitos objetos pequenos. O YOLO11n e o EfficientDet-D0 não reconheceram quase nada.
O Faster R-CNN foi melhor, mas marca coisas bem erradas.

## 13 · c9bdd74a-9dc0ad2e.jpg

- Por que está aqui: so_nevoa: mais medios e grandes sem caixa. Recorte so_nevoa, rótulos de Arthur: névoa, reflexo, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 9 de 16 / 9 de 16 / 4 de 16.
- Caixas no fundo: 0 / 2 / 3.

O que vejo:

## 14 · c9bbc56e-b61223fd.jpg

- Por que está aqui: so_nevoa: mais medios e grandes sem caixa. Recorte so_nevoa, rótulos de Arthur: névoa, reflexo, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 6 de 11 / 7 de 11 / 5 de 11.
- Caixas no fundo: 0 / 0 / 7.

O que vejo:

## 15 · c055ff34-c10a74d4.jpg

- Por que está aqui: so_nevoa: mais caixas no fundo. Recorte so_nevoa, rótulos de Arthur: névoa, reflexo, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 4 de 7 / 3 de 7 / 0 de 7.
- Caixas no fundo: 0 / 0 / 21.

O que vejo:

## 16 · b266db29-403143cc.jpg

- Por que está aqui: so_nevoa: mais caixas no fundo. Recorte so_nevoa, rótulos de Arthur: névoa, reflexo, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 2 de 10 / 3 de 10 / 0 de 10.
- Caixas no fundo: 1 / 1 / 11.

O que vejo:

## 17 · c5d864fa-dec84644.jpg

- Por que está aqui: combinacao: mais medios e grandes sem caixa. Recorte combinacao, rótulos de Arthur: névoa, gota, reflexo, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 9 de 16 / 9 de 16 / 2 de 16.
- Caixas no fundo: 0 / 0 / 1.

O que vejo:

## 18 · b97124d9-bea19450.jpg

- Por que está aqui: combinacao: mais medios e grandes sem caixa. Recorte combinacao, rótulos de Arthur: névoa, gota, reflexo, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 8 de 14 / 9 de 14 / 0 de 14.
- Caixas no fundo: 0 / 1 / 4.

O que vejo:

## 19 · c5d864fa-b0b2380b.jpg

- Por que está aqui: combinacao: mais caixas no fundo. Recorte combinacao, rótulos de Arthur: névoa, gota, reflexo, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 3 de 12 / 4 de 12 / 1 de 12.
- Caixas no fundo: 3 / 1 / 17.

O que vejo:

## 20 · bb5cc516-c98d1fbe.jpg

- Por que está aqui: combinacao: mais caixas no fundo. Recorte combinacao, rótulos de Arthur: névoa, gota, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 0 de 4 / 0 de 4 / 0 de 4.
- Caixas no fundo: 1 / 2 / 9.

O que vejo:

## 21 · c79687a5-c8dae3f7.jpg

- Por que está aqui: controle: mais medios e grandes sem caixa. Recorte controle, night.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 22 de 24 / 22 de 24 / 10 de 24.
- Caixas no fundo: 0 / 0 / 2.

O que vejo: é um reflexo do que apareceu nas outras folhas. Há muitos objetos, de porte médio a
pequeno. O YOLO11n e o EfficientDet-D0 marcam só dois objetos cada, uma pessoa e um carro, e nos dois
é o mesmo objeto. Não identificam os outros. O Faster R-CNN detecta mais coisas e se sai bem melhor.
Não sei se é por causa da arquitetura de dois estágios.

## 22 · bdfc6bf1-523e96ae.jpg

- Por que está aqui: controle: mais medios e grandes sem caixa. Recorte controle, night.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 19 de 26 / 20 de 26 / 1 de 26.
- Caixas no fundo: 0 / 2 / 7.

O que vejo: a mesma coisa. O YOLO11n e o EfficientDet-D0 detectam os objetos mais próximos, e
provavelmente não chegam nem à metade do total: há muitas pessoas na cena. O Faster R-CNN vai muito
bem e detecta uma quantidade muito grande. Faz algumas predições erradas: `umbrella`, que dá para
entender, porque há uma tenda; `bench` sobre o carro; e `handbag`. Mas detecta grande parte.

## 23 · b1f0efd9-e900c6e5.jpg

- Por que está aqui: controle: mais caixas no fundo. Recorte controle, daytime.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 0 de 3 / 0 de 3 / 0 de 3.
- Caixas no fundo: 0 / 1 / 21.

O que vejo: os objetos mais próximos são detectados com facilidade pelo YOLO11n e pelo
EfficientDet-D0, que têm desempenhos bem parecidos. O Faster R-CNN preocupa um pouco: marca muitas
coisas, mas não está de todo errado, porque as caixas `bench` caem sobre bancos e cadeiras que
existem na cena. Como a classe não existe no BDD100K, viram predição sem equivalente. Há também uma
caixa de carro no Faster R-CNN, talvez por causa do capô do próprio carro de onde a foto foi tirada.
A imagem é ok; o que preocupa é a quantidade de predições sem equivalente do Faster R-CNN.

## 24 · ba47af6d-548205ea.jpg

- Por que está aqui: controle: mais caixas no fundo. Recorte controle, night.
- Médios e grandes sem caixa (YOLO11n / EfficientDet-D0 / Faster R-CNN): 1 de 8 / 1 de 8 / 1 de 8.
- Caixas no fundo: 0 / 1 / 18.

O que vejo: o Faster R-CNN tem muitas predições sem equivalente, o que preocupa; deve ser um padrão
dele. Nem todas são erro: ele marca `tv` sobre uma placa de trânsito clara, provavelmente de LED, que
brilha, e essa classe não está nas anotações. Nos outros dois, o resultado é ok para o que está
perto: os três carros mais próximos e as pessoas mais próximas são achados pelo YOLO11n e pelo
EfficientDet-D0, e os mais distantes não. Isso reforça o que a gente vinha supondo.
