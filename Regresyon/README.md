# Hiperparametrelerin Ağ Performansına Etkisi

[Meta-Parametre](../Meta-Parametre) ile aynı eğri (`1 + sin(πp/4)`), daha geniş ağ ve daha uzun eğitim: 1-10-1 ağı, 81 nokta, 1000 epoch, seed = 30.
Temel ayar: ReLU, Adam, lr = 0.01, normal dağılım.

- Rapor: [Ag_Hiperparametreleri_Raporu.docx](Ag_Hiperparametreleri_Raporu.docx)
- Kod: [Ag_Hiperparametreleri.py](Ag_Hiperparametreleri.py)
- Sonuçlar ve grafikler: [cikti_odev2](cikti_odev2)
- 10 farklı seed ile kontrol: [tohum_kontrolu.py](tohum_kontrolu.py), [tohum_kontrolu.csv](tohum_kontrolu.csv)

RMSE hedefle çıkış arasındaki tipik farktır, küçük olan iyidir. **En iyi düz çizginin RMSE'si 0.0879'dur**; buna yakın sonuçlar "eğriyi öğrenemedi" demektir.

**Grafikler nasıl okunur?** Kırmızı kalın çizgi hedeftir. İnce çizgiler ağın çıkışıdır: mor ilk epoch'lar, sarı son epoch'lar. Kayıp grafiğinin sağındaki logaritmik eksen, 0'a çok yakın değerlerdeki farkı görmeyi sağlar.

## Neden bu fonksiyonlar?

| Yer | Seçilen | Neden? |
|---|---|---|
| Gizli katman | ReLU (temel ayar) | Yaygın ve hesabı kolay; diğer 6 aktivasyon bununla karşılaştırıldı |
| Çıkış | Lineer | Hedef 0 ile 2 arasında bir sayıdır. Sigmoid 1'i, tanh 1'i geçemez; lineer çıkış her değeri verebilir |
| Kayıp | ½·(t − a)² | Sayı tahmini (regresyon) için uygundur. ½, türev alınca gelen 2'yi götürür; en iyi noktayı değiştirmez |

## 1. Aktivasyon fonksiyonu

| Aktivasyon | RMSE (seed 30) | RMSE ortancası (10 seed) | Birinci olduğu seed |
|---|---|---|---|
| Sigmoid | 0.0182 | 0.0210 | 0 |
| Tanh | 0.0137 | 0.0122 | 3 |
| ReLU | 0.0175 | 0.0164 | 0 |
| LeakyReLU | 0.0177 | 0.0161 | 0 |
| ELU | 0.0306 | 0.0301 | 0 |
| **PReLU** | **0.0082** | **0.0101** | **7** |
| SiLU | 0.0864 | 0.0863 | 0 |

![PReLU](cikti_odev2/1_Aktivasyon_prelu/giris_cikis_tum.png)

**Grafik ne anlatıyor?** Sarı çizgiler hedefin üstündedir. İlk epoch'larda çıkış düz parçalıdır, eğitim ilerledikçe uçlar da eğriye oturur.

![PReLU kayıp](cikti_odev2/1_Aktivasyon_prelu/loss_epoch.png)

**Kayıp grafiği:** İlk 100 epoch'ta hızlı düşüş, sonra bir duraklama, 300. epoch'tan sonra ikinci bir düşüş vardır. Erken durdurulsa bu ikinci iyileşme kaçırılırdı.

**Neden en iyi PReLU?** ReLU negatif tarafı 0 yapar, LeakyReLU sabit küçük bir eğim (0.01) verir. PReLU bu eğimi **eğitim sırasında öğrenir**. Böylece her nöron kırılma noktasının iki tarafında da işe yarar ve eğri daha iyi taklit edilir.

**PReLU'nun parametresi daha fazla, bu haksız avantaj değil mi?** Kısmen öyle: 10 nöron için 10 eğim eklenir, parametre sayısı 31'den 41'e çıkar.

**Meta-Parametre ödevinde Tanh birinciydi, burada neden PReLU?** İlk ödevde PReLU denenmedi. Ayrıca orada 2, burada 10 nöron var; nöron artınca parçalı fonksiyonların kırılma noktası çoğalır ve farkı kapatırlar. Tanh burada da ikincidir ve 3 seed'de birinci olur.

![SiLU](cikti_odev2/1_Aktivasyon_silu/giris_cikis_tum.png)

**SiLU neden en kötü?** RMSE'si (0.0864) düz çizginin değerine (0.0879) çok yakındır. SiLU 0 çevresinde neredeyse doğrusaldır; ağırlıklar küçük başladığı için ağ düz çizgi çözümünde takılmıştır.

## 2. Öğrenme oranı

| lr | RMSE (seed 30) | RMSE ortancası (10 seed) | Birinci olduğu seed |
|---|---|---|---|
| 0.001 | 0.0683 | 0.0675 | 1 |
| 0.01 | 0.0175 | 0.0164 | 1 |
| **0.1** | **0.0093** | **0.0116** | **8** |

![lr = 0.1](cikti_odev2/2_OgrenmeOrani_lr_0.1/loss_epoch.png)

**Grafik ne anlatıyor?** Başta kayıp zıplar, çünkü adımlar büyüktür. Yaklaşık 150. epoch'tan sonra sakinleşir ve çok düşük bir değere iner.

![lr = 0.001](cikti_odev2/2_OgrenmeOrani_lr_0.001/giris_cikis_tum.png)

**0.001 ile karşılaştır:** Çizgiler sık ve birbirine yakındır, yani her epoch'ta çok az ilerlenir. 1000 epoch bittiğinde sağ uç hâlâ hedefe oturmamıştır.

**Neden 0.1?** Epoch başına tek güncelleme olduğu için toplam 1000 adım vardır; 0.001 ile yol yarıda kalır. Gürültüsüz ve küçük bir problem olduğu için 0.1 burada kararsızlığa yol açmamıştır.

**Adam için 0.1 büyük değil mi?** Evet, Adam'ın alışılmış değeri 0.001'dir. Daha büyük ağlarda ve küçük gruplarla eğitimde 0.1 çoğu zaman ıraksar. Buradaki sonuç genellenmemelidir.

## 3. Optimizer (lr = 0.01)

| Optimizer | RMSE (seed 30) | RMSE ortancası (10 seed) | Birinci olduğu seed |
|---|---|---|---|
| SGD | 0.0574 | 0.0637 | 0 |
| **Adam** | **0.0175** | **0.0164** | **9** |
| RMSprop | 0.0433 | 0.0446 | 1 |

![RMSprop](cikti_odev2/3_Optimizer_rmsprop/loss_epoch.png)

**Grafik ne anlatıyor?** RMSprop'un kaybı 0.001 civarında testere dişi gibi salınır, daha aşağı inemez. Adam'da ([grafik](cikti_odev2/3_Optimizer_adam/loss_epoch.png)) eğri düzgünce inmeye devam eder.

**Neden Adam?** Adımı gradyanın büyüklüğüne göre ayarlar **ve** önceki gradyanların yönünü hatırlar (momentum). RMSprop'ta momentum yoktur; minimum çevresinde salınır.

**Salınım tabloda nereden görülür?** RMSprop'un en düşük kaybı 0.000847, son kaybı 0.000938'dir; yani en iyi noktayı bulup uzaklaşmıştır. Adam'da ikisi de 0.000154'tür.

## 4. Başlangıç dağılımı

| Dağılım | RMSE (seed 30) | RMSE ortancası (10 seed) | Birinci olduğu seed |
|---|---|---|---|
| **Normal (std = 0.2)** | **0.0175** | **0.0164** | **7** |
| Uniform (-0.2, 0.2) | 0.0723 | 0.0723 | 3 |

![Uniform](cikti_odev2/4_BaslangicDagilimi_uniform/giris_cikis_tum.png)

**Grafik ne anlatıyor?** Kötü sonuç veren uniform gösterilir. Sol uç oturmuş, sağda çizgi düz devam edip hedefin üstüne çıkmıştır: ağ sağ tarafta bükülmeyi öğrenememiştir.

**Neden Normal?** İkisi aynı genişlikte değildir: uniform(-0.2, 0.2)'nin standart sapması 0.2/√3 ≈ 0.115'tir. Normal, daha büyük ve daha çeşitli ağırlıklarla başlar. Uniform çoğu seed'de 0.0723'te takılır; bu, düz çizginin değerinden (0.0879) yalnızca biraz iyidir.

**Diğer ödevde uniform öndeydi, çelişki mi?** Hayır. Orada iki dağılım da çok küçüktü (0.05) ve ortancaları neredeyse eşitti. Karşılaştırılan şey dağılımın adı kadar **genişliğidir**.

**Normal her zaman güvenli mi?** Hayır. 10 seed'den en kötüsünde o da 0.0723'te kalmıştır.

## Özet

Her satırda tek parametre değiştirildi, "en iyiler" bir arada denenmedi. Bu yüzden PReLU + Adam + lr 0.1'in birlikte en iyi olacağı bu tablodan **söylenemez**, ayrıca denenmesi gerekir. Ayrı test verisi olmadığından sonuçlar genelleme değil, eğriye uyum ölçer.
