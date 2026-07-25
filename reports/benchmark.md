| Model | Accuracy | Precision | Recall | F1 | Macro-F1 | ROC-AUC | Log-loss | Brier |
|---|---|---|---|---|---|---|---|---|
| AlloyBERT (RoBERTa-base, text) | 0.9448 | 0.9500 | 0.9383 | 0.9441 | 0.9448 | n/a | n/a | n/a |
| MLP (Keras, 2x64 + dropout) | 0.9325 | 0.9487 | 0.9136 | 0.9308 | 0.9325 | 0.9857 | 0.1500 | 0.0463 |
| Random Forest (300 trees) | 0.9264 | 0.9259 | 0.9259 | 0.9259 | 0.9264 | 0.9840 | 0.1781 | 0.0511 |
| Majority class | 0.5031 | 0.0000 | 0.0000 | 0.0000 | 0.3347 | 0.5000 | 0.6931 | 0.2500 |
