# RPi5: IMDB Duygu Analizi ve Dropout

[IMDB_gelistirilmis.ipynb](IMDB_gelistirilmis.ipynb): Keras'ın hazır IMDB verisiyle (25.000 eğitim, 25.000 test) yorum sınıflandırma. Son hücrede aşırı öğrenmeye karşı Dropout(0.5) eklendi.

| | Dropout yok | Dropout 0.5 |
|---|---|---|
| En düşük doğrulama kaybı | 0.2767 (4. epoch) | 0.2738 (6. epoch) |
| 10. epoch doğrulama kaybı | 0.3431 | **0.3041** |
| 10. epoch eğitim doğruluğu | 0.9757 | 0.9412 |
| 10. epoch doğrulama doğruluğu | 0.8798 | **0.8886** |

| Test | Eğitim | Test Acc | Test Loss |
|---|---|---|---|
| Dropout yok | 4 epoch, 25.000 yorum | 0.8842 | 0.2890 |
| Dropout 0.5 | 10 epoch, 15.000 yorum | 0.8807 | 0.3199 |

**Tablolar ne anlatıyor?** İlk tablo Dropout'un ezberlemeyi geciktirdiğini gösterir. İkinci tabloda test doğrulukları neredeyse aynıdır; Dropout en iyi sonucu yükseltmemiş, modeli ezberlemeye karşı dayanıklı yapmıştır.

## Grafikler

### 1. Modelin yapısı
![Mimari](grafikler/1_mimari.png)

160.305 parametrenin 160.016'sı ilk katmandadır, çünkü 10.000 girişin her biri 16 nörona bağlanır.

### 2. Aşırı öğrenme nerede başlıyor?
![Aşırı öğrenme](grafikler/2_asiri_ogrenme.png)

Mavi (eğitim kaybı) hep düşer, kırmızı (doğrulama kaybı) 4. epoch'tan sonra yükselir: model artık öğrenmiyor, ezberliyor. Sağda bu farkın her epoch büyüdüğü görülür.

### 3. Nöron sayısı
![Nöron sayısı](grafikler/3_noron_sayisi.png)

512 nöronlu model en hızlı ezberler ve en çok zıplar. 4 nöronlu model geç öğrenir ama kaybı en yavaş yükselir. En düşük noktaları birbirine yakındır.

### 4. Tahminler ve karışıklık matrisi
![Karışıklık matrisi](grafikler/4_karisiklik_matrisi.png)

Tahminler 0 ve 1'e yığılmıştır, yani model çoğunlukla emindir. 25.000 yorumun 22.104'ü doğru bilinmiştir. İki hata türü birbirine yakındır (1521 ve 1375), model bir tarafa kaymamıştır.

### 5. ROC ve karar eşiği
![ROC ve eşik](grafikler/5_roc_esik.png)

AUC 0.95'tir. Sağda eşik yükseldikçe Precision artar, Recall düşer; doğruluk 0.5 civarında en yüksektir.

### 6. Modelin önem verdiği kelimeler
![Kelimeler](grafikler/6_kelimeler.png)

"waste, worst, awful" olumsuz, "perfect, excellent, superb" olumludur; model anlamlı kelimeler öğrenmiştir. 7 ve 8'in olumlu çıkması, yorumlarda geçen "7/10" gibi puanlardan kaynaklanıyor olabilir.

### 7. Dropout sonrası
![Dropout](grafikler/7_dropout.png)

En düşük doğrulama kaybı 6. epoch'tadır. Sonrasında kayıp 2. grafiğe göre çok daha yavaş yükselir.

## Neden bu fonksiyonlar?

| Yer | Seçilen | Neden? | Denendi mi? |
|---|---|---|---|
| Gizli katmanlar | ReLU | Hesabı kolaydır, gradyan küçülmez | Hayır |
| Çıkış | Sigmoid | 0–1 arası "olumlu olma olasılığı" verir | Hayır |
| Kayıp | Binary crossentropy | Emin olup yanılmayı ağır cezalandırır | Hayır |
| Optimizer | RMSprop | Adımı gradyana göre ölçekler, varsayılan ayarla iyi çalışır | Hayır |
| Nöron sayısı | 16 | 512'nin kazancı çok küçük, maliyeti büyük | Evet: 4, 16, 512 |
| Dropout | 0.5 | Ezberlemeyi geciktirir | Evet: var / yok |

## Sonuçlar neden böyle?

**Dropout eklendi ama test doğruluğu neden artmadı?** İki test adil bir karşılaştırma değildir. Dropout'suz son model en iyi epoch'ta (4) durdurulup verinin tamamıyla eğitildi; Dropout'lu model 10.000 yorum eksikle ve en iyi epoch'unu (6) geçerek eğitildi. Adil karşılaştırma ilk tablodur: aynı veri, aynı epoch.

**O zaman Dropout ne kazandırdı?** Dayanıklılık. Ulaşılan en iyi kayıp neredeyse aynıdır (0.277 ve 0.274), ama Dropout'lu model ezberlemeye daha geç başlar ve kaybı daha yavaş yükselir.

**Ezberleme nereden anlaşılıyor?** Dropout'suz modelde 20. epoch'ta eğitim doğruluğu 0.997, doğrulama 0.870'tir. Doğrulama kaybı da 0.28'den 0.55'e çıkmıştır.

**Dropout'lu modelde ilk epoch'larda eğitim doğruluğu neden doğrulamadan düşük?** Eğitimde nöronların yarısı kapalı, doğrulamada hepsi açıktır. Ayrıca eğitim değeri epoch boyunca alınan ortalamadır, doğrulama ise epoch sonunda ölçülür.

**Nöron sayısını 512 yapmak neden pek fayda etmedi?** En düşük kayıp 4 nöronda 0.278, 16 nöronda 0.279, 512 nöronda 0.271'dir. Darboğaz ağın büyüklüğü değil, kelime sırasını kaybeden giriş kodlamasıdır.

**"The film was not good at all" neden 0.45 gibi kararsız çıktı?** Multi-hot kodlama yalnızca kelimelerin varlığını bilir. "good" olumluya, "not" olumsuza çeker; ikisinin birlikte ne anlattığı görülmez.
