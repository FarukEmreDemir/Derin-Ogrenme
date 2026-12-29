# Derin Öğrenme

Marmara Üniversitesi, Yapay Zeka Operatörlüğü programı **Derin Öğrenme** dersi çalışmalarım.

Her klasörün README dosyasında sonuç tablosu ve **"sonuçlar neden böyle?"** açıklamaları bulunur.

| Çalışma | Ne yapıldı? | Öne çıkan sonuç |
|---|---|---|
| [Perceptron](Perceptron) | Kütüphane kullanmadan tek nöron ile VE (AND) kapısını öğretme | 8 epoch'ta hata 0 |
| [Meta-Parametre](Meta-Parametre) | `y = 1 + sin(πp/4)` regresyonunda 6 meta parametrenin etkisi (2 nöronlu temel ağ, 300 epoch) | En iyi aktivasyon Tanh, R² = 0.9995 |
| [Regresyon](Regresyon) | Aynı regresyon problemi, 10 nöronlu ağ ve 1000 epoch ile 4 karşılaştırma | En iyi aktivasyon PReLU, RMSE = 0.0082 |
| [Diyabet](Diyabet) | 100.000 kayıtla diyabet tahmini, temel modelde 5 farklı değişiklik | F1 = 0.80, AUC = 0.98; en kritik adım ölçekleme |
| [IMDb](IMDb) | Film yorumlarında duygu analizi: katman sayısı ve Dropout etkisi | Dropout ile test doğruluğu %88.4 |
| [Karaciger](Karaciger) | Karaciğer hastalığı teşhisinde makine öğrenmesi ile sinir ağının karşılaştırılması | YSA dengeli doğruluk 0.71 |
| [RPi5-IMDB-Duygu-Analizi](RPi5-IMDB-Duygu-Analizi) | IMDB yorumlarını sınıflandıran Keras defteri, aşırı öğrenmeye karşı Dropout | Ezberleme 4. epoch yerine 6. epoch'ta başlıyor |
