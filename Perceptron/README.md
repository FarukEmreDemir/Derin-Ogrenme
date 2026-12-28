# Perceptron ile VE (AND) Kapısı

Kütüphane kullanmadan tek nöron eğitilir: `z = w1·x1 + w2·x2 + b`, `z ≥ 0` ise çıkış 1, değilse 0.

| | w1 | w2 | bias |
|---|---|---|---|
| Başlangıç (elle seçildi) | 0.3 | -0.5 | 0.2 |
| 8. epoch sonu (hata = 0) | 0.2 | 0.1 | -0.2 |

Epoch başına toplam hata: 3 → 3 → 3 → 2 → 2 → 2 → 1 → **0**

## Sonuçlar neden böyle?

**Model gerçekten öğrendi mi?** Son ağırlıkları yerine koyunca görülür:

| x1 | x2 | z = 0.2·x1 + 0.1·x2 − 0.2 | Çıkış | Hedef |
|---|---|---|---|---|
| 0 | 0 | -0.2 | 0 | 0 |
| 0 | 1 | -0.1 | 0 | 0 |
| 1 | 0 | 0.0 (kodda çok küçük negatif) | 0 | 0 |
| 1 | 1 | 0.1 | 1 | 1 |

(1,0) satırında z tam sınırdadır. Ondalık sayılar bilgisayarda tam tutulamadığı için kodda sıfırın çok az altında kalır ve çıkış 0 olur. Model hata sıfırlanır sıfırlanmaz durduğu için sınır çizgisi bu noktaya bu kadar yakındır.

**Ağırlık ne zaman değişir?** Yalnızca hata varsa: `w = w + 0.1 · (hedef − tahmin) · x`. Tahmin doğruysa parantez 0 olur, ağırlık aynı kalır.

**Bias ne işe yarar?** Karar çizgisini kaydırır. Bias olmasaydı (0,0) girişinde z hep 0 olur, çıkış hep 1 çıkardı; oysa hedef 0.

**Döngü neden mutlaka bitiyor?** VE kapısında 1'ler ile 0'lar tek bir doğruyla ayrılabilir. Böyle verilerde perceptron kuralı sonlu adımda çözüm bulur.

**Aynı kod XOR'da çalışır mı?** Hayır. XOR tek doğruyla ayrılamaz, hata hiç 0 olmaz ve `while True` sonsuza kadar döner. Çözüm gizli katman eklemektir.
