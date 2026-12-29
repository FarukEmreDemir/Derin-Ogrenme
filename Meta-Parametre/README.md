# Meta Parametrelerin Ağ Performansına Etkisi

`y = 1 + sin(πp/4)` eğrisi, 20 noktayla (-2 < p ≤ 2) öğretilir. Temel ağ: 1 gizli katman, 2 nöron, 300 epoch, seed = 30.

- Rapor: [Ag_Meta_Parametreleri_Raporu.docx](Ag_Meta_Parametreleri_Raporu.docx)
- Kod: [Ag_Meta_Parametreleri.py](Ag_Meta_Parametreleri.py)
- Sonuçlar: [sonuclar.csv](sonuclar.csv), [grafikler](grafikler)
- 10 farklı seed ile kontrol: [tohum_kontrolu.py](tohum_kontrolu.py), [tohum_kontrolu.csv](tohum_kontrolu.csv)

## Tabloyu okurken

- **R² = 1** kusursuz, **R² = 0** "hep ortalamayı söylemek" kadar, **R² < 0** ondan da kötü demektir.
- Bu veriye çizilebilecek **en iyi düz çizginin R²'si 0.9848'dir.** Yani 0.98 iyi görünse de "eğriyi öğrendi" demek için 0.9848'in üstüne çıkmak gerekir.

- **Grafikler her deneyin yalnızca en iyi ayarını gösterir.** Lacivert çizgi hedef, kırmızı çizgi ağın çıkışıdır.
- Grafiklerin ekseninde ½(t − a)² yazsa da çizilen kayıp, kodda kullanılan MSE'dir (½ çarpanı yoktur).

## 1. Aktivasyon fonksiyonu (SGD, lr = 0.1)

| Aktivasyon | R² (seed 30) | R² ortancası (10 seed) |
|---|---|---|
| Lineer | 0.9848 | 0.9848 |
| Sigmoid | 0.9991 | 0.9992 |
| **Tanh** | **0.9995** | **0.9996** |
| ReLU | 0.9929 | 0.9957 |
| LeakyReLU | 0.9929 | 0.9949 |
| ELU | 0.9901 | 0.9932 |
| SiLU | 0.9760 | 0.9886 |

![Tanh](grafikler/Tablo_1_Aktivasyon_hedef_cikis_grafigi.png)

**Grafik ne anlatıyor?** Ağ yatay bir çizgiyle başlar, 25. epoch'ta S şeklini alır, 50. epoch'tan sonra hedefle neredeyse üst üstedir.

**Neden en iyi Tanh?** Hedef, sinüsün -90° ile +90° arasındaki parçasıdır: S şeklinde ve yumuşak. Tanh da S şeklindedir, bu yüzden 2 nöron bile eğriye oturur. Sonuç şans değildir: 10 seed'in hepsinde Tanh'ın R²'si en az 0.9995'tir.

**Sigmoid de S şeklinde, neden ikinci?** Aralarındaki fark çok küçüktür. Tanh'ın çıkışı -1 ile 1 arasında ve 0 merkezlidir, türevi en fazla 1'dir. Sigmoid'in türevi en fazla 0.25'tir; gradyanı küçük olduğu için aynı 300 epoch'ta biraz geride kalır.

**ReLU neden daha kötü?** ReLU düz parçalar üretir. 2 nöronla en fazla 2 kırılma noktası olur, yani eğri 3 düz parçayla taklit edilir.

**Lineer neden 0.9848'de kaldı?** Lineer aktivasyonda ağ kaç nöronlu olursa olsun düz bir çizgidir. 0.9848 tam olarak en iyi düz çizginin değeridir; bu yüzden seed değişince de değişmez.

**SiLU neden lineerden bile düşük?** 300 epoch'ta henüz düz çizgi çözümüne bile oturamamıştır. 10 seed'in ortancası 0.9886 ile çizginin üstüne çıkar, yani seed 30 onun için kötü bir başlangıçtır.

## 2. Öğrenme oranı (ReLU, SGD)

| lr | R² (seed 30) | R² ortancası (10 seed) |
|---|---|---|
| **0.1** | **0.9929** | **0.9957** |
| 0.01 | 0.4019 | 0.7263 |
| 0.001 | -0.6620 | -0.6571 |

![lr = 0.1](grafikler/Tablo_2_Ogrenme_Orani_hedef_cikis_grafigi.png)

**Grafik ne anlatıyor?** Ağ önce ortalamayı bulur (10. epoch, yatay çizgi), sonra eğimi öğrenir. Sondaki kırık ReLU'nun izidir: çıkış iki düz parçadan oluşur, yuvarlak kısımlara tam oturamaz.

**Neden en büyük oran kazandı?** Tüm veri tek grup olduğu için epoch başına tek güncelleme, toplamda yalnızca 300 adım vardır. 0.001 ile bu adımlar hedefe varmaya yetmez.

**0.001'de R² neden negatif?** Ağırlıklar 0'a yakın başladığı için ağın ilk çıkışı 0 civarındadır, hedefin ortalaması ise yaklaşık 1.05'tir. Ağ 300 adımda ortalamaya bile ulaşamamıştır. Bu ezberleme değil, **yetersiz eğitimdir**.

**O zaman lr = 10 daha mı iyi olur?** Hayır. Adım çok büyürse minimumun üstünden atlanır, kayıp salınır veya büyür. 0.1 bu üç değerin en iyisidir, her problem için en iyi değildir.

## 3. Optimizer (ReLU, lr = 0.01)

| Optimizer | R² (seed 30) | R² ortancası (10 seed) |
|---|---|---|
| SGD | 0.4019 | 0.7263 |
| **RMSProp** | **0.9923** | **0.9861** |
| Adam | 0.9705 | 0.9803 |

![RMSProp](grafikler/Tablo_3_Optimizasyon_Yontemi_hedef_cikis_grafigi.png)

**Grafik ne anlatıyor?** RMSProp yavaş ama düzenli ilerler; hedefe ancak 200. epoch civarında yaklaşır.

**SGD neden bu kadar geride?** Adımı `lr × gradyan`dır; ikisi de küçükse çok yavaş ilerler. RMSProp ve Adam adımı gradyanın büyüklüğüne göre ölçekler, küçük lr ile de yeterince ilerler.

**SGD kötü bir yöntem mi?** Hayır. Tablo 2'de lr = 0.1 ile aynı SGD 0.9929 almıştır. Sorun SGD değil, SGD için küçük kalan öğrenme oranıdır.

**[Regresyon](../Regresyon) ödevinde neden Adam kazandı?** Orada 10 nöron ve 1000 epoch vardır; Adam düzgün inmeye devam ederken RMSprop minimum çevresinde salınır.

**Adam daha hızlı değil mi, burada neden geride kaldı?** Gerçekten daha hızlıdır: 100. epoch'ta Adam'ın kaybı 0.064, RMSProp'un 0.275'tir. Ama Adam, eğrinin sol ucunu yatay bırakan bir çözüme oturmuş ve onu düzeltmesi yavaş olmuştur (5. deneyin grafiğinde görülür). Hızlı inmek, 300 epoch sonunda en iyi yerde olmak demek değildir.

## 4. Ağırlıkların başlangıç dağılımı (ReLU, Adam, lr = 0.01)

| Dağılım | R² (seed 30) | R² ortancası (10 seed) |
|---|---|---|
| Normal (std = 0.05) | 0.9705 | 0.9803 |
| **Uniform (-0.05, 0.05)** | **0.9807** | **0.9810** |

![Uniform](grafikler/Tablo_4_Baslangic_Dagilimi_hedef_cikis_grafigi.png)

**Grafik ne anlatıyor?** Orta kısım öğrenilmiştir. Sol uç yatay, sağ uç fazla yüksek kalmıştır; hata bu iki uçtan gelir.

**Uniform gerçekten daha mı iyi?** Seed 30'da evet, genelde hayır: 10 seed'in ortancaları neredeyse aynıdır (0.9803 ve 0.9810). İkisi de 0 merkezli ve çok küçük değerler ürettiği için büyük fark beklenmez.

**Bütün ağırlıklar 0 başlasa ne olur?** Aynı katmandaki nöronlar hep aynı değeri üretir ve aynı güncellemeyi alır; 2 nöron tek nöron gibi davranır. Bu yüzden rastgele başlatılır.

## 5. Gizli katman sayısı (ReLU, Adam, lr = 0.01, katman başına 2 nöron)

| Katman | R² (seed 30) | Öğrenebilen seed sayısı (R² > 0.95) |
|---|---|---|
| **1** | **0.9705** | **10 / 10** |
| 2 | 0.0000 | 8 / 10 |
| 5 | 0.0000 | 6 / 10 |
| 10 | 0.0000 | 1 / 10 |
| 20 | 0.0000 | 0 / 10 |

![1 katman](grafikler/Tablo_5_Gizli_Katman_Sayisi_hedef_cikis_grafigi.png)

**Grafik ne anlatıyor?** En iyi ayar olan 1 katman gösterilir. 50. epoch'ta neredeyse yatayken 100. epoch'ta eğimi yakalar, sonra sol ucu yavaş yavaş düzeltir. 300. epoch'ta hâlâ iyileşmektedir, daha uzun eğitimle sonuç artabilirdi.

**2, 5, 10 ve 20 katmanın sonucu neden birebir aynı (MSE = 0.4975)?** Dördü de girişe bakmadan aynı sabit sayıyı, hedefin ortalamasını üretir. MSE'leri bu yüzden hedefin varyansına (0.4975), R²'leri 0'a eşittir.

**Neden öğrenemediler?** Katmanda yalnızca 2 ReLU nöronu var. İkisi de negatif bölgeye düşerse çıkış ve gradyan 0 olur; önceki katmanlar da güncellenemez (*dying ReLU*). Çalışan tek parça çıkış nöronunun bias'ıdır, o da ortalamayı öğrenir.

**Bunun ReLU'dan kaynaklandığı nereden belli?** 2 katmanlı ağda yalnızca aktivasyon değiştirildiğinde öğrenebilen seed sayısı ReLU'da 8/10, LeakyReLU'da 10/10, Tanh'ta 10/10 olur.

**2 katman her zaman başarısız mı?** Hayır. Tablodaki 0, seed 30'a özeldir; 10 seed'in 8'inde 2 katmanlı ağ öğrenmiştir. Doğru sonuç şudur: **katman arttıkça öğrenememe riski artar**, 20 katmanda hiçbir seed öğrenememiştir.

## 6. Nöron sayısı (ReLU, Adam, lr = 0.01, 1 katman)

| Nöron | Parametre sayısı | R² (seed 30) | R² ortancası (10 seed) |
|---|---|---|---|
| 2 | 7 | 0.9705 | 0.9803 |
| 5 | 16 | 0.9951 | 0.9838 |
| **10** | 31 | **0.9969** | 0.9852 |
| 20 | 61 | 0.9857 | 0.9859 |
| 50 | 151 | 0.9863 | **0.9948** |

![10 nöron](grafikler/Tablo_6_Neuron_Sayisi_hedef_cikis_grafigi.png)

**Grafik ne anlatıyor?** 200. epoch'tan sonra sağda ikinci bir kırılma belirir ve çizgi hedefe daha iyi oturur. 2 nöronlu grafikte bu ikinci kırılma yoktur.

**Neden 10 nöron en iyi?** Seed 30 ile en iyisi 10'dur: her ReLU nöronu bir kırılma noktası ekler, eğri daha çok parçayla taklit edilir.

**20 ve 50 neden kötüleşti, ezberleme mi?** Hayır. Ezberlemede eğitim hatası **düşer**. Burada ölçülen zaten eğitim hatasıdır ve yükselmiştir; yani 300 epoch'ta iyi bir çözüme ulaşılamamıştır. 10 seed'in ortancasında 50 nöron en iyidir, "10 nöron en iyi" sonucu seed 30'a özeldir.

**Ezberleme olup olmadığını bu ödevden anlayabilir miyiz?** Hayır, ayrı test verisi yok. Ölçülen, ağın eğriye ne kadar oturabildiğidir.

## Özet

En sağlam iki sonuç **Tanh'ın bu eğriye uygunluğu** ve **SGD'nin 0.1 oranına ihtiyaç duymasıdır**; ikisi de 10 seed'de değişmez. Başlangıç dağılımı ve nöron sayısındaki sıralama ise seed'e bağlıdır.
