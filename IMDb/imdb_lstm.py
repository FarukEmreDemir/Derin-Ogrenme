"""
IMDb Duygu Analizi - LSTM ile ek çalışma

Rapordaki modeller kelimelerin SIRASINA bakmaz (TF-IDF). LSTM yorumu kelime kelime, sırayla okur.
Soru: Sırayı bilmek sonucu iyileştiriyor mu? Dropout ve dolgu yönü sonucu nasıl etkiliyor?

Karşılaştırılan 4 model:
  0. Dense            : sıra bilgisi yok (multi-hot vektör), referans
  1. LSTM             : Embedding(32) + LSTM(32), dolgu BAŞTA
  2. LSTM + Dropout   : 1. modele Dropout(0.5) eklenir
  3. LSTM, sonda dolgu: 1. modelin aynısı, sıfırlar yorumun SONUNA eklenir

Çalıştırma: python imdb_lstm.py   (veri seti Keras tarafından otomatik indirilir)
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from tensorflow import keras
from tensorflow.keras import layers

SEED = 30          # okul numarasının son iki hanesi
KELIME = 10000     # sözlükteki kelime sayısı
UZUNLUK = 200      # her yorumun SON 200 kelimesi alınır (karar cümlesi çoğunlukla sondadır)
EPOCHS = 6
BATCH = 128
CIKTI = Path(__file__).resolve().parent / "sonuclar_lstm"


def multi_hot(yorumlar):
    """Yorumda geçen kelimenin sütunu 1, diğerleri 0. Kelime sırası kaybolur."""
    m = np.zeros((len(yorumlar), KELIME), dtype="float32")
    for i, yorum in enumerate(yorumlar):
        m[i, yorum] = 1.0
    return m


def dolgula(yorumlar, yon):
    """Yorumları 200 kelimeye eşitler. yon='pre': sıfırlar başa, 'post': sona."""
    return keras.utils.pad_sequences(yorumlar, maxlen=UZUNLUK, padding=yon, truncating="pre")


def dense_model():
    return keras.Sequential([
        layers.Input(shape=(KELIME,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])


def lstm_model(dropout=0.0):
    model = keras.Sequential([
        layers.Input(shape=(UZUNLUK,)),
        layers.Embedding(KELIME, 32),   # her kelime -> 32 sayılık, eğitimle öğrenilen vektör
        layers.LSTM(32),                # son adımdaki 32 sayılık özet çıkışa gider
    ])
    if dropout:
        model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1, activation="sigmoid"))
    return model


def main():
    CIKTI.mkdir(exist_ok=True)
    (x_eg, y_eg), (x_te, y_te) = keras.datasets.imdb.load_data(num_words=KELIME)
    deneyler = {
        "0 Dense (sıra yok)": (dense_model, multi_hot),
        "1 LSTM": (lstm_model, lambda y: dolgula(y, "pre")),
        "2 LSTM + Dropout 0.5": (lambda: lstm_model(0.5), lambda y: dolgula(y, "pre")),
        "3 LSTM, sonda dolgu": (lstm_model, lambda y: dolgula(y, "post")),
    }

    satirlar, gecmisler = {}, {}
    for ad, (kur, hazirla) in deneyler.items():
        keras.backend.clear_session()
        keras.utils.set_random_seed(SEED)
        model = kur()
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        # Doğrulama kaybı en düşük olan epoch'un ağırlıkları saklanır; test verisi seçimde kullanılmaz
        en_iyi = keras.callbacks.EarlyStopping(monitor="val_loss", patience=EPOCHS,
                                               restore_best_weights=True)
        t0 = perf_counter()
        g = model.fit(hazirla(x_eg), y_eg, epochs=EPOCHS, batch_size=BATCH, validation_split=0.2,
                      callbacks=[en_iyi], verbose=0).history
        sure = perf_counter() - t0
        olasilik = model.predict(hazirla(x_te), batch_size=512, verbose=0).ravel()
        tahmin = (olasilik >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, tahmin).ravel()
        satirlar[ad] = {
            "Parametre": model.count_params(),
            "En iyi epoch": int(np.argmin(g["val_loss"])) + 1,
            "En iyi val_loss": min(g["val_loss"]),
            "Son val_loss": g["val_loss"][-1],
            "Test Acc": (tahmin == y_te).mean(),
            "F1": f1_score(y_te, tahmin),
            "AUC": roc_auc_score(y_te, olasilik),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "Süre (sn)": round(sure, 1),
        }
        gecmisler[ad] = g
        print(ad, satirlar[ad], flush=True)

    tablo = pd.DataFrame.from_dict(satirlar, orient="index").round(4)
    tablo.to_csv(CIKTI / "sonuclar.csv", index_label="Model", encoding="utf-8-sig")
    print(tablo.to_string())

    fig, eksenler = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, anahtar, baslik in zip(eksenler, ("val_loss", "val_accuracy"),
                                   ("Doğrulama kaybı", "Doğrulama doğruluğu")):
        for ad, g in gecmisler.items():
            ax.plot(range(1, EPOCHS + 1), g[anahtar], "o-", label=ad)
        ax.set(title=baslik, xlabel="Epoch", ylabel=baslik)
        ax.grid(alpha=0.3)
    eksenler[0].legend()
    plt.tight_layout()
    plt.savefig(CIKTI / "egitim_egrileri.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    main()
