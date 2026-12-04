# Correção do manifest

O `manifest_treino.json` lista três épocas, mas o treino fez duas. A terceira entrada (época 3,
589,5 s) repete o tempo da época 2: a validação final do `best.pt` chama o callback
`on_fit_epoch_end` mais uma vez (`final_eval` da `ultralytics` 8.4.177), e o notebook usado neste
treino não filtrava essa chamada. O valor certo de `epocas_feitas` é 2.

Os tempos certos saem do `results.csv`, cuja coluna `time` é acumulada: 613,04 s e 1.202,55 s, ou
seja, 613,0 s na época 1 e 589,5 s na época 2.

O `args.yaml` grava `optimizer: auto` porque é escrito antes de a biblioteca escolher. O otimizador
usado foi o MuSGD, com taxa inicial de 0,01 e momento de 0,9 (log do treino e `train_args` do
`best.pt`).

O manifest fica como saiu do Colab. O notebook foi corrigido para os próximos treinos.
