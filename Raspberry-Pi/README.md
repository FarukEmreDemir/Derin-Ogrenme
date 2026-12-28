# IMDB Sınıflandırma Defteri ve Dropout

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

## Sonuçlar neden böyle?

**Dropout eklendi ama test doğruluğu neden artmadı?** İki test adil bir karşılaştırma değildir. Dropout'suz son model en iyi epoch'ta (4) durdurulup verinin tamamıyla eğitildi; Dropout'lu model 10.000 yorum eksikle ve en iyi epoch'unu (6) geçerek eğitildi. Adil karşılaştırma ilk tablodur: aynı veri, aynı epoch.

**O zaman Dropout ne kazandırdı?** Dayanıklılık. Ulaşılan en iyi kayıp neredeyse aynıdır (0.277 ve 0.274), ama Dropout'lu model ezberlemeye daha geç başlar ve kaybı daha yavaş yükselir.

**Ezberleme nereden anlaşılıyor?** Dropout'suz modelde 20. epoch'ta eğitim doğruluğu 0.997, doğrulama 0.870'tir. Doğrulama kaybı da 0.28'den 0.55'e çıkmıştır.

**Dropout'lu modelde ilk epoch'larda eğitim doğruluğu neden doğrulamadan düşük?** Eğitimde nöronların yarısı kapalı, doğrulamada hepsi açıktır. Ayrıca eğitim değeri epoch boyunca alınan ortalamadır, doğrulama ise epoch sonunda ölçülür.

**Nöron sayısını 512 yapmak neden pek fayda etmedi?** En düşük kayıp 4 nöronda 0.278, 16 nöronda 0.279, 512 nöronda 0.271'dir. Darboğaz ağın büyüklüğü değil, kelime sırasını kaybeden giriş kodlamasıdır.

**"The film was not good at all" neden 0.45 gibi kararsız çıktı?** Multi-hot kodlama yalnızca kelimelerin varlığını bilir. "good" olumluya, "not" olumsuza çeker; ikisinin birlikte ne anlattığı görülmez.
