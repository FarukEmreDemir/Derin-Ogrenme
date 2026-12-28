# Karaciğer Hastalığı: Makine Öğrenmesi ve Sinir Ağı

583 kişilik Indian Liver Patient veri setinde 6 klasik model ile bir sinir ağı (YSA, 64-32-16 nöron) karşılaştırıldı.

- [karaciger_ml_vs_ysa.ipynb](karaciger_ml_vs_ysa.ipynb): asıl çalışma ([HTML hali](karaciger_ml_vs_ysa.html))
- [indian-liver-dataset-with-dl.ipynb](indian-liver-dataset-with-dl.ipynb): aynı çalışmanın ikinci çalıştırması

## Test sonuçları (175 kişi)

| Model | Accuracy | Dengeli doğruluk | Recall (hasta) | Specificity (sağlıklı) | ROC-AUC |
|---|---|---|---|---|---|
| **YSA** | 0.703 | **0.714** | 0.688 | 0.74 | 0.768 |
| Naive Bayes | 0.594 | 0.710 | 0.440 | 0.98 | **0.776** |
| Lojistik Regresyon | 0.714 | 0.506 | 0.992 | 0.02 | 0.744 |
| LDA | 0.697 | 0.518 | 0.936 | 0.10 | 0.719 |
| KNN | 0.680 | 0.566 | 0.832 | 0.30 | 0.668 |
| SVM | 0.714 | 0.500 | 1.000 | 0.00 | 0.651 |
| Karar Ağacı | 0.617 | 0.528 | 0.736 | 0.32 | 0.528 |
| Herkese "hasta" de | 0.714 | 0.500 | 1.000 | 0.00 | 0.500 |

## Sonuçlar neden böyle?

**SVM'in doğruluğu YSA'dan yüksek, neden YSA seçildi?** SVM herkese "hasta" demiştir (specificity 0.00). %71.4, test verisindeki hasta oranının kendisidir. YSA ise iki sınıfı da tanır: hastaların %69'unu, sağlıklıların %74'ünü.

**Dengeli doğruluk nedir?** Recall ile specificity'nin ortalamasıdır. YSA: (0.688 + 0.74) / 2 = 0.714. Herkese aynı cevabı veren model daima 0.50 alır.

**YSA'nın üstünlüğü derin öğrenmeden mi geliyor?** Büyük ölçüde hayır, **sınıf ağırlıklarından** geliyor. YSA'da az olan sınıfa daha büyük ağırlık verildi, klasik modellere verilmedi. Aynı 5 katlı çapraz doğrulamada lojistik regresyona da `class_weight="balanced"` verilince dengeli doğruluğu 0.51'den 0.70'e çıkar; bu, YSA'nın 0.68 ± 0.05'lik sonucuyla aynı düzeydedir. 583 satırlık tablo verisinde derin öğrenmeden belirgin üstünlük beklenmez.

**ROC-AUC'de Naive Bayes önde, neden o seçilmedi?** 0.776 ile 0.768 arasındaki fark önemsizdir; çapraz doğrulamada sıra değişir (YSA 0.739, NB 0.732). NB 0.5 eşiğinde hastaların %56'sını kaçırır.

**İki defterde YSA'nın sonucu neden farklı (0.703 ve 0.669)?** Aynı kod farklı ortamda çalıştırıldı; donanım ve kütüphane farkları seed sabitken de ağın eğitimini değiştirebilir. 175 kişilik testte bu fark 6 kişidir. Klasik modellerin sonuçları neredeyse hiç değişmemiştir.

**Eğitim neden 46. epoch'ta durdu?** EarlyStopping doğrulama kaybı 30 epoch boyunca iyileşmeyince durdurur ve en iyi epoch'un (16. epoch) ağırlıklarına döner.

**Ölçekleyici neden yalnızca eğitim verisine uygulandı (fit)?** Testin en küçük/en büyük değerleri eğitimde kullanılırsa testten bilgi sızar ve sonuç olduğundan iyi görünür.
