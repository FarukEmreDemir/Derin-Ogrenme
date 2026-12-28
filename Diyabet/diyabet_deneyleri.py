"""
Diyabet Tahmini - Derin Öğrenme Ödevi

Temel modelde her seferinde TEK bir şey değiştirilir ve sonuç karşılaştırılır:
  1. One-hot kodlama : drop_first=True      -> drop_first=False
  2. Veri ayırma     : %80/%20 train_test   -> 5 katlı çapraz doğrulama
  3. Ölçekleme       : StandardScaler       -> ölçekleme yok
  4. Çıkış katmanı   : sigmoid              -> softmax (1 nöron ve 2 nöron)
  5. Kayıp fonksiyonu: binary_crossentropy  -> MSE

Çalıştırma: python diyabet_deneyleri.py   (CSV dosyası aynı klasörde olmalı)
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # grafikler ekrana değil dosyaya çizilir
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

SEED = 30          # okul numarasının son iki hanesi
EPOCHS = 10
BATCH_SIZE = 64
KLASOR = Path(__file__).resolve().parent
CIKTI = KLASOR / "sonuclar"


def veriyi_hazirla(drop_first=True):
    """CSV'yi okur, yazı içeren sütunları 0/1 sütunlarına çevirir."""
    df = pd.read_csv(KLASOR / "diabetes_prediction_dataset.csv")
    df = pd.get_dummies(df, columns=["gender", "smoking_history"], drop_first=drop_first)
    X = df.drop(columns="diabetes").to_numpy(dtype="float32")
    y = df["diabetes"].to_numpy(dtype="float32")
    return X, y


def model_kur(girdi_sayisi, cikis="sigmoid", noron=1, kayip="binary_crossentropy"):
    model = keras.Sequential([
        layers.Input(shape=(girdi_sayisi,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(noron, activation=cikis),
    ])
    model.compile(optimizer="adam", loss=kayip, metrics=["accuracy"])
    return model


def egit_ve_tahmin_et(X_egitim, y_egitim, X_test, olcekle=True, **model_ayarlari):
    """Modeli eğitir; test için diyabet olasılıklarını ve eğitim geçmişini döndürür."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)  # her deney aynı başlangıç noktasından başlar

    if olcekle:
        olcekleyici = StandardScaler().fit(X_egitim)  # yalnızca eğitim verisinden öğrenir
        X_egitim, X_test = olcekleyici.transform(X_egitim), olcekleyici.transform(X_test)

    model = model_kur(X_egitim.shape[1], **model_ayarlari)
    gecmis = model.fit(X_egitim, y_egitim, epochs=EPOCHS, batch_size=BATCH_SIZE,
                       validation_split=0.2, verbose=0)
    olasilik = model.predict(X_test, batch_size=1024, verbose=0)[:, -1]
    return olasilik, gecmis.history


def olc(y_gercek, olasilik):
    tahmin = (olasilik >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_gercek, tahmin, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_gercek, tahmin),
        "Precision": precision_score(y_gercek, tahmin, zero_division=0),
        "Recall": recall_score(y_gercek, tahmin),
        "Specificity": tn / (tn + fp),
        "F1": f1_score(y_gercek, tahmin),
        "AUC": roc_auc_score(y_gercek, olasilik),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def tek_ayrim_deneyi(drop_first=True, **ayarlar):
    X, y = veriyi_hazirla(drop_first)
    X_eg, X_te, y_eg, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    olasilik, gecmis = egit_ve_tahmin_et(X_eg, y_eg, X_te, **ayarlar)
    return olc(y_te, olasilik), gecmis


def bes_kat_deneyi():
    """Her örnek bir kez test edilir. Oranlar 5 katın ortalaması, TN/FP/FN/TP toplamıdır."""
    X, y = veriyi_hazirla()
    katlar = []
    for egitim, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        olasilik, _ = egit_ve_tahmin_et(X[egitim], y[egitim], X[test])
        katlar.append(olc(y[test], olasilik))
        print(f"   kat {len(katlar)}/5  F1={katlar[-1]['F1']:.4f}  AUC={katlar[-1]['AUC']:.4f}", flush=True)
    katlar = pd.DataFrame(katlar)
    katlar.index = [f"Kat {i}" for i in range(1, 6)]
    katlar.round(4).to_csv(CIKTI / "bes_kat_ayrintisi.csv", index_label="Kat")
    sayilar = ["TN", "FP", "FN", "TP"]
    return {**katlar.drop(columns=sayilar).mean(), **katlar[sayilar].sum()}


def grafikleri_ciz(tablo, gecmisler):
    # 1) Metriklerin karşılaştırılması
    ax = tablo[["Precision", "Recall", "F1", "AUC"]].plot.bar(figsize=(13, 5.5), width=0.8)
    ax.set(title="Her değişikliğin test sonucuna etkisi", ylabel="Skor", xlabel="", ylim=(0, 1.05))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(CIKTI / "metrik_karsilastirma.png", dpi=130)
    plt.close()

    # 2) Karmaşıklık matrisleri
    fig, eksenler = plt.subplots(2, 4, figsize=(16, 8))
    for ax in eksenler.flat[len(tablo):]:
        ax.axis("off")
    for ax, (ad, s) in zip(eksenler.flat, tablo.iterrows()):
        cm = np.array([[s.TN, s.FP], [s.FN, s.TP]])
        oran = cm / cm.sum(axis=1, keepdims=True)  # renk: satır yüzdesi (sınıflar dengesiz)
        ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(cm[i, j])}\n%{100 * oran[i, j]:.1f}", ha="center", va="center",
                        color="white" if oran[i, j] > 0.5 else "black", fontsize=12)
        ax.set_xticks([0, 1], ["Yok", "Var"])
        ax.set_yticks([0, 1], ["Yok", "Var"])
        ax.set(title=ad, xlabel="Tahmin", ylabel="Gerçek")
    plt.tight_layout()
    plt.savefig(CIKTI / "karmasiklik_matrisleri.png", dpi=130)
    plt.close()

    # 3) Temel modelin öğrenme eğrileri
    g = gecmisler["0 Temel model"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    for ax, anahtar, baslik in ((a1, "loss", "Kayıp"), (a2, "accuracy", "Doğruluk")):
        ax.plot(range(1, EPOCHS + 1), g[anahtar], "o-", label="Eğitim")
        ax.plot(range(1, EPOCHS + 1), g["val_" + anahtar], "o-", label="Doğrulama")
        ax.set(title=f"Temel model - {baslik}", xlabel="Epoch", ylabel=baslik)
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(CIKTI / "temel_model_egitimi.png", dpi=130)
    plt.close()


def main():
    CIKTI.mkdir(exist_ok=True)
    deneyler = {
        "0 Temel model": {},
        "1 drop_first=False": dict(drop_first=False),
        "2 5-Fold CV": None,
        "3 Ölçekleme yok": dict(olcekle=False),
        "4a Softmax, 1 nöron": dict(cikis="softmax"),
        # Softmax çıkışları toplamı 1 olacak şekilde paylaştırır; anlamlı olması için 2 nöron gerekir
        "4b Softmax, 2 nöron": dict(cikis="softmax", noron=2, kayip="sparse_categorical_crossentropy"),
        "5 MSE kaybı": dict(kayip="mse"),
    }
    sonuclar, gecmisler = {}, {}
    for ad, ayar in deneyler.items():
        print(">>", ad, flush=True)
        if ayar is None:
            sonuclar[ad] = bes_kat_deneyi()
        else:
            sonuclar[ad], gecmisler[ad] = tek_ayrim_deneyi(**ayar)
        print(f"   F1={sonuclar[ad]['F1']:.4f}  AUC={sonuclar[ad]['AUC']:.4f}", flush=True)

    tablo = pd.DataFrame(sonuclar).T
    tablo = tablo.astype({k: int for k in ("TN", "FP", "FN", "TP")})
    tablo.round(4).to_csv(CIKTI / "sonuclar.csv", index_label="Deney", encoding="utf-8-sig")
    grafikleri_ciz(tablo, gecmisler)
    print("\n" + tablo.round(4).to_string())


if __name__ == "__main__":
    main()
