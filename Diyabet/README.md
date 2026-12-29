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

**Tablo ne anlatıyor?** Temel model, 1, 2, 4b ve 5 neredeyse aynı sonucu verir (F1 ≈ 0.80). Belirgin bozulan iki deney vardır: ölçekleme kaldırılınca (3) hastaların çoğu kaçırılır, tek nöronlu softmax'ta (4a) herkese "hasta" denir.

| Sütun | Anlamı |
|---|---|
| Accuracy | Tüm tahminlerin kaçı doğru |
| Precision | "Hasta" denilenlerin kaçı gerçekten hasta |
| Recall | Gerçek hastaların kaçı bulundu |
| Specificity | Sağlıklıların kaçına "sağlıklı" denildi |
| F1 | Precision ile Recall'un dengesi |
| AUC | Hastaları sağlıklılardan ayırma gücü (0.5 = yazı-tura, 1 = kusursuz) |
| TN / TP | Doğru bilinen sağlıklı / hasta sayısı |
| FP / FN | Sağlıklıya "hasta" denilen / kaçırılan hasta sayısı |

### Grafik 1: Metriklerin karşılaştırılması

![Metrikler](sonuclar/metrik_karsilastirma.png)

Beş grup birbirinin aynısı gibidir, yani o değişiklikler sonucu etkilememiştir. **3 numarada** turuncu çubuk (Recall) yarıya iner: model hastaları kaçırmaktadır. **4a'da** yalnızca Recall 1'dir, diğerleri çöker: herkese "hasta" diyen model bütün hastaları bulur ama işe yaramaz.

### Grafik 2: Karmaşıklık matrisleri
![Karmaşıklık matrisleri](sonuclar/karmasiklik_matrisleri.png)

Satırlar gerçeği, sütunlar tahmini gösterir. Sol üst ve sağ alt doğru tahminlerdir. **En önemli kutu sol alttır: kaçırılan hastalar.** Temel modelde 571 kişidir (%33.6), ölçekleme kalkınca 1147'ye (%67.5) çıkar. 4a'da sol sütun tamamen boştur, çünkü model kimseye "yok" dememiştir. 5-Fold'un sayıları büyüktür, çünkü 20.000 değil 100.000 kişinin tamamı test edilmiştir.

### Grafik 3: Temel modelin eğitimi
![Temel modelin eğitimi](sonuclar/temel_model_egitimi.png)

Kayıp düşer, doğruluk artar ve son epoch'larda ikisi de yataylaşır. **Ezberleme yoktur:** olsaydı eğitim kaybı düşerken doğrulama kaybı yükselirdi. Doğrulamanın başta eğitimden iyi görünmesi normaldir; Dropout yalnızca eğitimde nöron kapatır, ayrıca eğitim değeri epoch boyunca alınan ortalamadır. 9. epoch'taki küçük oynama önemsizdir.

## Sonuçlar neden böyle?

**Neredeyse bütün modeller neden F1 ≈ 0.80'de kalıyor?** Sınır modelde değil, veridedir. Veride diyabeti olmayan hiç kimsenin HbA1c değeri 6.6'yı, kan şekeri 200'ü geçmez. Yalnızca "HbA1c > 6.6 **veya** şeker > 200 ise diyabet" kuralı bile hastaların %66.9'unu **hiç hata yapmadan** bulur (precision = 1.00, F1 ≈ 0.80). Modeller büyük ölçüde bu kuralı öğrenmiştir. Kalan üçte bir hastanın değerleri sağlıklılarla iç içedir; model onlarda 0.5 olasılığa ulaşamaz.

**Accuracy %97, bu çok iyi değil mi?** Yanıltıcıdır. Verinin %91.5'i sağlıklıdır; herkese "sağlıklı" diyen model de %91.5 alır. Bu yüzden Recall, F1 ve AUC'ye bakılır. Temel model 1700 hastanın 571'ini kaçırmıştır.

**Hangi hata daha önemli?** Hastaya "sağlıklı" demek (FN), sağlıklıya ek test istemekten (FP) daha tehlikelidir. Recall'u artırmak için karar eşiği 0.5'in altına çekilebilir veya hasta sınıfına daha büyük ağırlık (`class_weight`) verilebilir; karşılığında precision düşer.

### Neden bu fonksiyonlar?

| Yer | Seçilen | Neden? | Bu ödevde denendi mi? |
|---|---|---|---|
| Gizli katmanlar | ReLU | Hesabı kolaydır; pozitif tarafta türevi 1 olduğu için gradyan katmanlar boyunca küçülmez | Hayır, temel modelden geldi |
| Çıkış | Sigmoid | Sonucu 0–1 arasına sıkıştırır, diyabet olasılığı olarak okunur; iki sınıf için tek nöron yeter | Evet, softmax ile (4a, 4b) |
| Kayıp | Binary crossentropy | Emin olup yanılan tahmini ağır cezalandırır, sigmoid ile gradyanı güçlü kalır | Evet, MSE ile (5) |
| Optimizer | Adam | Her ağırlığın adımını kendisi ayarlar, varsayılan ayarla iyi çalışır | Hayır, temel modelden geldi |

**En iyi çıkış fonksiyonu sigmoid mi?** Sigmoid ile 2 nöronlu softmax eşittir (F1 0.7956 ve 0.7938). Sigmoid daha sade olduğu için tercih edilir. Üç veya daha çok sınıf olsaydı softmax gerekirdi.

**Gizli katmanlarda neden sigmoid değil?** Sigmoid'in türevi en fazla 0.25'tir; katmanlar geçildikçe çarpılıp küçülür ve ilk katmanlar yavaş öğrenir (*kaybolan gradyan*).

**[Meta-Parametre](../Meta-Parametre) ödevinde Tanh en iyiydi, burada neden ReLU?** Orada 2 nöronla S şeklinde, yumuşak bir eğri öğreniliyordu ve Tanh'ın şekli buna uyuyordu. Burada çok nöronlu bir sınıflandırma ağı var, ReLU yaygın ilk seçimdir. Tanh burada denenmedi, yani "ReLU daha iyi" sonucu bu ödevden çıkmaz.

### 1. `drop_first=False` neden sonucu değiştirmedi?
Silinen sütun zaten diğerlerinden hesaplanabilir, yani yeni bilgi eklenmez. Bu fazlalık doğrusal regresyonda katsayıları belirsizleştirir, sinir ağında ise sorun çıkarmaz.

### 2. 5-Fold neden daha yüksek sonuç vermedi?
Amacı sonucu yükseltmek değil, **güvenilir ölçmektir**. Katların F1 değeri 0.779 ile 0.810 arasındadır. Yani modeller arasında 0.01'den küçük farklar şansla açıklanabilir: temel model, 1, 4b ve 5 numaralı deneyler arasında "şu daha iyi" denemez.

### 3. Ölçekleme kalkınca neden çöktü?
Kan şekeri 80–300, hipertansiyon 0–1 aralığındadır. Ölçekleme olmayınca büyük sayılar gradyana hâkim olur ve eğitim zorlaşır. Model yalnızca en belirgin hastalara "var" demiş, Recall 0.66'dan 0.33'e düşmüştür.

**Precision 1.00 olduğuna göre bu model daha mı iyi?** Hayır. Hiç yanlış alarm vermemesinin nedeni çok az kişiye "hasta" demesidir; 1700 hastanın 1147'sini kaçırır.

**AUC neden hâlâ 0.96?** AUC eşikten bağımsızdır, hastaları sağlıklılardan daha yüksek puanlayıp puanlamadığına bakar. Sıralama iyidir, fakat olasılıklar 0.5'in altında kalmıştır.

### 4. Softmax tek nöronda neden bozuldu, iki nöronda neden düzeldi?
Softmax çıkışları toplamı 1 olacak şekilde paylaştırır. Tek nöronda `e^z / e^z = 1` olur: model herkese %100 hasta der. Accuracy bu yüzden tam olarak hasta oranına (0.085), AUC yazı-turaya (0.50) eşittir. Çıkış sabit olduğundan gradyan da 0'dır, model hiç öğrenemez. İki nöronlu softmax ise matematiksel olarak sigmoid ile aynı işi yapar; sonuç da aynıdır.

### 5. MSE neden kötü sonuç vermedi?
Sigmoid + MSE'de model çok emin ama yanlışken gradyan küçülür, bu yüzden sınıflandırmada BCE tercih edilir. Burada veri bol ve Adam adımı kendisi ölçeklediği için bu zayıflık sonuca yansımamıştır (F1 0.7945 ve 0.7956). BCE yine de doğru varsayılan seçimdir.

## Çalıştırma

```
pip install tensorflow scikit-learn pandas matplotlib
python diyabet_deneyleri.py
```
