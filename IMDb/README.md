# IMDb Duygu Analizi

50.000 film yorumunu olumlu / olumsuz diye sınıflandırma. Kelimeler TF-IDF ile 10.000 sayılık vektöre çevrildi; katman sayısının ve Dropout'un etkisi incelendi. Seed = 30, 12 epoch.

- Rapor: [IMDB Veri Seti Parametre ve Katman Analizi Raporu.docx](<IMDB Veri Seti Parametre ve Katman Analizi Raporu.docx>)
- Veri seti (IMDB Dataset.csv): https://drive.google.com/file/d/1qFhj8u7Zzh-Uo7agViIMqrrnL68PWsoq/view?usp=drive_link

| Model | Gizli katmanlar | Dropout | Son Val Acc | Test Acc | Test Loss |
|---|---|---|---|---|---|
| 0 Temel | [16] | 0 | 0.8813 | 0.8745 | 0.5225 |
| 1 Katman artışı | [64, 32, 16] | 0 | 0.8837 | 0.8785 | 0.9338 |
| **2 Dropout** | [64, 32, 16] | 0.5 | **0.8909** | **0.8836** | **0.3928** |

**Tablo ne anlatıyor?** Doğruluklar birbirine yakındır, asıl fark Test Loss sütunundadır: katman eklenince kayıp büyür, Dropout eklenince temel modelin de altına iner.

| Terim | Anlamı |
|---|---|
| Val Acc | Eğitimde kullanılmayan doğrulama yorumlarındaki doğruluk |
| Test Acc | Hiç görülmemiş test yorumlarındaki doğruluk |
| Test Loss | Hatanın büyüklüğü; emin olup yanılmayı ağır cezalandırır, düşük olan iyidir |
| TF-IDF | Yorumda sık, diğer yorumlarda seyrek geçen kelimeye yüksek puan verir |

![Doğrulama eğrileri](imdb_2param_seed30.png)

**Grafik ne anlatıyor?** Solda doğruluk (yüksek iyi), sağda kayıp (düşük iyi). Yeşil çizgi Dropout'lu modeldir: ilk epoch'ta en kötüdür, sonra ikisinde de öne geçer. Turuncu çizginin sağda dik yükselmesi ezberlemedir. Grafikte epoch'lar 0'dan başlar, yani "4" beşinci epoch'tur.

## Neden bu fonksiyonlar?

| Yer | Seçilen | Neden? |
|---|---|---|
| Kayıp | Binary crossentropy | İki sınıf var ve model olasılık üretiyor |
| Optimizer | Adam (lr = 0.001) | Her ağırlığın adımını kendisi ayarlar; TF-IDF gibi çoğu 0 olan girişlerde iyi çalışır |
| Dropout oranı | 0.5 | Yaygın ve güçlü bir değerdir. Başka oran denenmedi, yani "en iyi oran 0.5" denemez |

## Sonuçlar neden böyle?

**Katman artınca doğruluk arttı ama kayıp neden neredeyse iki katına çıktı?** Doğruluk yalnızca 0.5'in hangi tarafında kalındığına bakar. Kayıp ise ne kadar emin olunduğuna da bakar: 0.99 olasılıkla yanlış yapmak, 0.55 ile yanlış yapmaktan çok daha fazla cezalandırılır. Büyük model yaklaşık aynı sayıda hata yapar, ama hatalarında **çok daha emindir**.

**Aşırı öğrenme grafikte nerede?** Sağdaki doğrulama kaybında. Dropout'suz iki modelde kayıp daha ilk epoch'tan sonra yükselmeye başlar. Dropout'lu modelde yaklaşık 5. epoch'a kadar en düşük seviyede kalır, sonra yavaşça yükselir.

**Dropout neden işe yaradı?** Eğitimde her adımda nöronların yarısı rastgele kapatılır. Ağ tek bir kelimeye veya nörona güvenemez, bilgiyi yaymak zorunda kalır. Testte Dropout kapalıdır, bütün nöronlar çalışır.

**Dropout'lu model ilk epoch'ta neden en kötüsü (≈0.83)?** Nöronların yarısı kapalıyken öğrenmek daha yavaştır. Bu ezberlemeyi geciktirmenin bedelidir; 3. epoch'ta diğerlerini yakalar.

**%88.36 ile %87.45 arasındaki fark büyük mü?** Değil. 7.500 test yorumunda yaklaşık 68 yorumluk farktır ve tek seed ile ölçülmüştür. Asıl kazanç kayıptadır (0.93'ten 0.39'a).

**12 epoch gerekli miydi?** Hayır. En düşük doğrulama kaybında duran *EarlyStopping* kullanılsa ilk iki model 1–2. epoch'ta, Dropout'lu model 5. epoch civarında durur ve kayıplar çok daha düşük çıkardı.

**Accuracy burada güvenilir mi?** Evet; 25.000 olumlu, 25.000 olumsuz yorum var, sınıflar dengeli. ([Diyabet](../Diyabet) verisinde ise yanıltıcıdır.)

**TF-IDF'in eksiği ne?** Kelime sırası kaybolur; "good, not bad" ile "bad, not good" aynı vektöre dönüşür. Sırayı okuyan modeller (LSTM gibi) bunun için kullanılır.

## Ek çalışma: LSTM

[imdb_lstm.py](imdb_lstm.py) kelime sırasını okuyan LSTM'yi sıraya bakmayan bir ağla karşılaştırır; Dropout'un ve sıfır dolgusunun başta/sonda olmasının etkisini dener.

> **Durum:** Kod hazır, gerçek veriyle henüz çalıştırılmadı; bu yüzden burada sonuç yok. `python imdb_lstm.py` (ya da Colab) çalıştırılınca tablo ve grafik `sonuclar_lstm/` klasörüne yazılır.
