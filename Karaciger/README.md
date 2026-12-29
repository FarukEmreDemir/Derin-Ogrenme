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

**Tablo ne anlatıyor?** Accuracy sütununda modeller birbirine yakın görünür. Specificity sütununa bakınca fark ortaya çıkar: SVM ve lojistik regresyon sağlıklıları neredeyse hiç tanımaz.

| Terim | Anlamı |
|---|---|
| Recall | Gerçek hastaların kaçı bulundu |
| Specificity | Sağlıklıların kaçına "sağlıklı" denildi |
| Dengeli doğruluk | Recall ile Specificity'nin ortalaması |
| ROC-AUC | Hastaları sağlıklılardan ayırma gücü (0.5 = yazı-tura, 1 = kusursuz) |

## Grafikler

### 1. Veri
![Veri](grafikler/1_veri.png)

416 hasta, 167 sağlıklı var; sınıflar dengesizdir. Sağda hastalıkla en ilişkili değer bilirubindir, ama onun bile korelasyonu 0.25'tir. Tek bir değer hastayı ayırmaya yetmez, sonuçların 0.7 civarında kalmasının bir nedeni budur.

### 2. Sinir ağının eğitimi
![YSA eğitimi](grafikler/2_ysa_egitimi.png)

Doğrulama kaybı ilk 15 epoch civarında düşer, sonra yatay kalır; eğitim kaybı düşmeye devam eder. Bu ezberlemenin başlangıcıdır ve EarlyStopping bu yüzden kullanılır. Eğrilerin zikzaklı olması doğrulama kümesinin küçük olmasındandır (82 kişi).

### 3. Modellerin karşılaştırılması
![Karşılaştırma](grafikler/3_model_karsilastirma.png)

Mavi çubuklara (Accuracy) bakılırsa "herkese hasta de" modeli bile iyi görünür. Turuncu (dengeli doğruluk) ve yeşilde (Macro F1) YSA öne çıkar.

### 4. Karışıklık matrisleri
![Karışıklık matrisleri](grafikler/4_karisiklik_matrisleri.png)

Satırlar gerçeği, sütunlar tahmini gösterir. SVM'in sol sütunu boştur: kimseye "sağlıklı" dememiştir. Naive Bayes ters yöndedir, 125 hastanın 70'ini kaçırır. YSA arada, daha dengelidir: 39 hastayı kaçırır, 13 sağlıklıya hasta der.

### 5. ROC eğrileri
![ROC](grafikler/5_roc.png)

Eğri sol üst köşeye ne kadar yakınsa model o kadar iyidir; kesikli çizgi yazı-turadır. YSA (kalın turuncu) ile Naive Bayes neredeyse iç içedir, Karar Ağacı yazı-turaya yakındır.

### 6. 5 katlı çapraz doğrulama
![Çapraz doğrulama](grafikler/6_capraz_dogrulama.png)

Siyah çizgiler katlar arasındaki oynamayı gösterir. İlk modellerin çizgileri üst üste bindiği için aralarındaki küçük farklar kesin değildir.

## Neden bu fonksiyonlar?

| Yer | Seçilen | Neden? |
|---|---|---|
| Gizli katmanlar | ReLU | Hesabı kolaydır, gradyan katmanlar boyunca küçülmez |
| Çıkış | Sigmoid | 0–1 arası "hasta olma olasılığı" verir |
| Kayıp | Binary crossentropy | İki sınıflı olasılık tahmini için uygundur |
| Dropout 0.3 + EarlyStopping | | 583 kayıt azdır, ağ kolayca ezberler |
| Sınıf ağırlığı | | Az olan sağlıklı sınıfın göz ardı edilmesini önler |

Bu seçimler karşılaştırılmadı; ödevde karşılaştırılan şey modellerin kendisidir.

## Sonuçlar neden böyle?

**SVM'in doğruluğu YSA'dan yüksek, neden YSA seçildi?** SVM herkese "hasta" demiştir (specificity 0.00). %71.4, test verisindeki hasta oranının kendisidir. YSA ise iki sınıfı da tanır: hastaların %69'unu, sağlıklıların %74'ünü.

**Dengeli doğruluk nedir?** Recall ile specificity'nin ortalamasıdır. YSA: (0.688 + 0.74) / 2 = 0.714. Herkese aynı cevabı veren model daima 0.50 alır.

**YSA'nın üstünlüğü derin öğrenmeden mi geliyor?** Büyük ölçüde hayır, **sınıf ağırlıklarından** geliyor. YSA'da az olan sınıfa daha büyük ağırlık verildi, klasik modellere verilmedi. Aynı 5 katlı çapraz doğrulamada lojistik regresyona da `class_weight="balanced"` verilince dengeli doğruluğu 0.51'den 0.70'e çıkar; bu, YSA'nın 0.68 ± 0.05'lik sonucuyla aynı düzeydedir. 583 satırlık tablo verisinde derin öğrenmeden belirgin üstünlük beklenmez.

**ROC-AUC'de Naive Bayes önde, neden o seçilmedi?** 0.776 ile 0.768 arasındaki fark önemsizdir; çapraz doğrulamada sıra değişir (YSA 0.739, NB 0.732). NB 0.5 eşiğinde hastaların %56'sını kaçırır.

**İki defterde YSA'nın sonucu neden farklı (0.703 ve 0.669)?** Aynı kod farklı ortamda çalıştırıldı; donanım ve kütüphane farkları seed sabitken de ağın eğitimini değiştirebilir. 175 kişilik testte bu fark 6 kişidir. Klasik modellerin sonuçları neredeyse hiç değişmemiştir.

**Eğitim neden 46. epoch'ta durdu?** EarlyStopping doğrulama kaybı 30 epoch boyunca iyileşmeyince durdurur ve en iyi epoch'un (16. epoch) ağırlıklarına döner.

**Ölçekleyici neden yalnızca eğitim verisine uygulandı (fit)?** Testin en küçük/en büyük değerleri eğitimde kullanılırsa testten bilgi sızar ve sonuç olduğundan iyi görünür.
