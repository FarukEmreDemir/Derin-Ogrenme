"""
Tohum (seed) kontrolü: Ödevdeki 6 deney 10 farklı seed ile tekrarlanır.

Ödevde seed = 30 sabittir. Bir ayarın gerçekten iyi mi olduğunu, yoksa o seed'de şanslı bir
başlangıç mı yakaladığını görmek için aynı deneyler seed 30-39 ile çalıştırılıp R² ortancası alınır.

Çalıştırma: python tohum_kontrolu.py   (aynı klasördeki Ag_Meta_Parametreleri.py'yi kullanır)
"""
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import r2_score

from Ag_Meta_Parametreleri import create_model, get_optimizer, p, set_seed, y_target

TOHUMLAR = range(30, 40)
EPOCH = 300
TEMEL = dict(act="ReLU", lr=0.1, opt="SGD", dist="normal", num_layers=1, num_neurons=2)
ADAM = dict(TEMEL, lr=0.01, opt="Adam")

# (deney adı, sabit ayarlar, değişen parametre, denenen değerler) - ödevdeki tablolarla aynı
DENEYLER = [
    ("1 Aktivasyon", TEMEL, "act",
     ["Lineer", "Sigmoid", "Hiperbolik Tanjant", "ReLU", "LeakyReLU", "ELU", "SiLU"]),
    ("2 Öğrenme oranı", TEMEL, "lr", [0.1, 0.01, 0.001]),
    ("3 Optimizer", dict(TEMEL, lr=0.01), "opt", ["SGD", "RMSProp", "Adam"]),
    ("4 Başlangıç dağılımı", ADAM, "dist", ["normal", "uniform"]),
    ("5 Katman sayısı (ReLU)", ADAM, "num_layers", [1, 2, 5, 10, 20]),
    ("6 Nöron sayısı", ADAM, "num_neurons", [2, 5, 10, 20, 50]),
    # Ödevde yok: derin ağın neden öğrenemediğini ayırt etmek için aktivasyon değiştirilir
    ("Ek: 2 katman, aktivasyon", dict(ADAM, num_layers=2), "act",
     ["ReLU", "LeakyReLU", "Hiperbolik Tanjant"]),
]


def egit(ayar, tohum):
    """Modeli eğitir, son R² değerini döndürür. Tüm veri tek grup olduğu için 1 adım = 1 epoch."""
    tf.keras.backend.clear_session()
    set_seed(tohum)
    model = create_model(ayar["act"], ayar["num_layers"], ayar["num_neurons"], ayar["dist"], seed=tohum)
    model.compile(optimizer=get_optimizer(ayar["opt"], ayar["lr"]), loss="mean_squared_error")
    veri = tf.data.Dataset.from_tensors((p, y_target)).repeat(EPOCH)
    model.fit(veri, epochs=1, steps_per_epoch=EPOCH, verbose=0)
    return r2_score(y_target, model(p, training=False).numpy())


def main():
    satirlar = []
    for ad, sabit, parametre, degerler in DENEYLER:
        for deger in degerler:
            r2 = np.array([egit({**sabit, parametre: deger}, t) for t in TOHUMLAR])
            satirlar.append([ad, deger, *np.round([r2[0], np.median(r2), r2.min(), r2.max()], 4),
                             int((r2 > 0.95).sum())])
            print(*satirlar[-1], sep=" | ", flush=True)
    with open(Path(__file__).parent / "tohum_kontrolu.csv", "w", newline="", encoding="utf-8-sig") as f:
        yaz = csv.writer(f)
        yaz.writerow(["Deney", "Değer", "R2 (seed=30)", "R2 ortanca", "R2 en düşük", "R2 en yüksek",
                      "R2>0.95 olan seed (10 üzerinden)"])
        yaz.writerows(satirlar)


if __name__ == "__main__":
    main()
