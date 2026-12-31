# Reconhecimento de Emoções Faciais

Trabalho final que compara extratores de características, classificadores e formas de fusão no dataset [Human Face Emotions](https://www.kaggle.com/datasets/samithsachidanandan/human-face-emotions) (Kaggle).

**Autor:** Bruno Masayuki Guskuma

## O que foi feito

- **Extratores:** ResNet50, EfficientNet-B0, ConvNeXt-T, DINOv2 ViT-S e HOG+LBP
- **Classificadores:** Regressão Logística, SVM, kNN, Random Forest e MLP
- **Fusões:** precoce, tardia, stacking e MRCW (proposta)
- **Análises:** aumento de dados, fine-tuning, t-SNE, Grad-CAM e LIME

## Proposta (MRCW)

Cada rede analisa a face inteira, a metade superior e a metade inferior, gerando 12 modelos. Na fusão, cada modelo tem um peso diferente para cada emoção, definido pelo F1 na validação.

## Dados

Cinco classes: Angry, Fear, Happy, Sad e Surprise. Foi usada uma amostra de 1.000 imagens por classe (5.000 das 59.099), dividida em 70% treino, 15% validação e 15% teste.

## Como executar

1. Abra `emocoes_faciais_mrcw.ipynb` no Google Colab.
2. Ative a GPU em *Ambiente de execução → Alterar tipo de ambiente → T4*.
3. Execute todas as células. O dataset é baixado automaticamente.

## Resultados (teste)

| Modelo | F1-macro | Acurácia |
|---|---|---|
| MRCW (proposta) | 0,628 | 63,1% |
| Fusão por produto | 0,628 | 62,9% |
| ConvNeXt-T + SVM | 0,606 | 60,7% |
| Fine-tuning EfficientNet-B0 | 0,524 | 52,1% |

O ganho da MRCW sobre o melhor modelo individual não foi estatisticamente significativo (McNemar, p = 0,10).
