# Diyabet Tahmini

100.000 kayıtlık veri setiyle bir kişinin diyabet olup olmadığını tahmin eden sinir ağı. Derste verilen temel modelde (128-64-32 nöron, Dropout 0.2, 10 epoch) her seferinde tek bir şey değiştirilip sonuç karşılaştırıldı.

| Deney | Temel modelde | Değişiklik |
|---|---|---|
| 1 | `drop_first=True` | `drop_first=False` |
| 2 | %80/%20 `train_test_split` | 5 katlı çapraz doğrulama |
| 3 | `StandardScaler` | Ölçekleme yok |
| 4a / 4b | `sigmoid` | `softmax` (1 nöron / 2 nöron) |
| 5 | `binary_crossentropy` | `MSE` |

## Sonuçlar

Test verisi üzerinde, seed = 30. Veride diyabetli oranı %8,5.

| Deney | Accuracy | Precision | Recall | Specificity | F1 | AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 Temel model | 0.9710 | 0.9921 | 0.6641 | 0.9995 | 0.7956 | 0.9773 | 18291 | 9 | 571 | 1129 |
| 1 drop_first=False | 0.9705 | 0.9776 | 0.6682 | 0.9986 | 0.7939 | 0.9768 | 18274 | 26 | 564 | 1136 |
| 2 5-Fold CV | 0.9711 | 0.9878 | 0.6678 | 0.9992 | 0.7968 | 0.9764 | 91430 | 70 | 2824 | 5676 |
| 3 Ölçekleme yok | 0.9426 | 1.0000 | 0.3253 | 1.0000 | 0.4909 | 0.9648 | 18300 | 0 | 1147 | 553 |
| 4a Softmax, 1 nöron | 0.0850 | 0.0850 | 1.0000 | 0.0000 | 0.1567 | 0.5000 | 0 | 18300 | 0 | 1700 |
| 4b Softmax, 2 nöron | 0.9706 | 0.9801 | 0.6671 | 0.9987 | 0.7938 | 0.9774 | 18277 | 23 | 566 | 1134 |
| 5 MSE kaybı | 0.9708 | 0.9912 | 0.6629 | 0.9995 | 0.7945 | 0.9760 | 18290 | 10 | 573 | 1127 |

5-Fold CV satırında oranlar 5 katın ortalaması, TN/FP/FN/TP ise toplamıdır.

![Metrikler](sonuclar/metrik_karsilastirma.png)
![Karmaşıklık matrisleri](sonuclar/karmasiklik_matrisleri.png)
![Temel modelin eğitimi](sonuclar/temel_model_egitimi.png)

## Çalıştırma

```
pip install tensorflow scikit-learn pandas matplotlib
python diyabet_deneyleri.py
```
