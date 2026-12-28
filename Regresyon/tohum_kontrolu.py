"""
Tohum (seed) kontrolü: Ödevdeki 4 karşılaştırma 10 farklı seed ile tekrarlanır.

Ödevde seed = 30 sabittir. Kazanan ayarın seed'e bağlı olup olmadığını görmek için
seed 30-39 denenir ve RMSE ortancası alınır.

Çalıştırma: python tohum_kontrolu.py   (aynı klasördeki Ag_Hiperparametreleri.py'yi kullanır)
"""
import csv
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from Ag_Hiperparametreleri import EPOCHS, build_model, get_optimizer, p_egitim, t_egitim, yarim_mse

TOHUMLAR = range(30, 40)
TEMEL = dict(akt="relu", lr=0.01, opt="adam", dagilim="normal")
DENEYLER = [
    ("1 Aktivasyon", "akt", ["sigmoid", "tanh", "relu", "leaky_relu", "elu", "prelu", "silu"]),
    ("2 Öğrenme oranı", "lr", [0.001, 0.01, 0.1]),
    ("3 Optimizer", "opt", ["sgd", "adam", "rmsprop"]),
    ("4 Başlangıç dağılımı", "dagilim", ["normal", "uniform"]),
]


def egit(ayar, tohum):
    """1-10-1 ağını eğitir, son RMSE'yi döndürür. Tüm veri tek grup: 1 adım = 1 epoch."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(tohum)
    model, _ = build_model(1, [10], [ayar["akt"]], dagilim=ayar["dagilim"], seed=tohum)
    model.compile(optimizer=get_optimizer(ayar["opt"], ayar["lr"]), loss=yarim_mse)
    veri = tf.data.Dataset.from_tensors((p_egitim, t_egitim)).repeat(EPOCHS)
    model.fit(veri, epochs=1, steps_per_epoch=EPOCHS, verbose=0)
    return float(np.sqrt(np.mean((t_egitim - model(p_egitim, training=False).numpy()) ** 2)))


def main():
    satirlar = []
    for ad, parametre, degerler in DENEYLER:
        sonuc = np.array([[egit({**TEMEL, parametre: d}, t) for t in TOHUMLAR] for d in degerler])
        birinci = np.bincount(sonuc.argmin(axis=0), minlength=len(degerler))  # her seed'de kim kazandı?
        for d, r, b in zip(degerler, sonuc, birinci):
            satirlar.append([ad, d, *np.round([r[0], np.median(r), r.min(), r.max()], 5), int(b)])
            print(*satirlar[-1], sep=" | ", flush=True)
    with open(Path(__file__).parent / "tohum_kontrolu.csv", "w", newline="", encoding="utf-8-sig") as f:
        yaz = csv.writer(f)
        yaz.writerow(["Deney", "Değer", "RMSE (seed=30)", "RMSE ortanca", "RMSE en düşük", "RMSE en yüksek",
                      "Birinci olduğu seed sayısı"])
        yaz.writerows(satirlar)


if __name__ == "__main__":
    main()
