"""UA-DETRAC etiketleriyle takip kalitesini ölçer (MOTA, IDF1).

Sözde kod:
    her test videosu (sekans) için:
        doğru cevapları (etiketleri) oku
        aynı kareleri YOLO + ByteTrack ile takip et
        her karede tahmin kutularını doğru kutularla eşleştir (IoU >= 0.5)
        "yoksay" bölgesine düşen ve hiçbir araca uymayan tahminleri at
        kaçırılan, fazladan bulunan ve numarası değişen araçları say
        MOTA ve IDF1 hesapla

Çalıştırma (proje klasöründe):  python src/evaluate.py
"""
import argparse
import zipfile
from pathlib import Path

import cv2
import motmetrics as mm
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from ultralytics import YOLO

PROJE = Path(__file__).resolve().parent.parent
ZIP_YOLU = PROJE / "data" / "raw" / "ua_detrac" / "ua_detrac_test_set.zip"

# Her koşuldan bir video: sonuçları koşula göre karşılaştırmak için
SEKANSLAR = {
    "detrac_61_MVI_39031": "gündüz, sakin",
    "detrac_74_MVI_40714": "gündüz, yoğun",
    "detrac_81_MVI_40772": "gece",
    "detrac_94_MVI_40891": "ıslak zemin, yoğun",
}

# UA-DETRAC'ta motosikletler etiketli değil. Onları da tahmin etseydik
# doğru buldukları halde "hata" sayılırlardı. Bu yüzden: car, bus, truck
SINIFLAR = [2, 5, 7]

KUTU = ["x1", "y1", "x2", "y2"]


def etiketleri_oku(arsiv, sekans):
    """Doğru cevapları okur; araçları ve yoksayılacak bölgeleri ayrı döndürür."""
    with arsiv.open(f"{sekans}/annotations.csv") as dosya:
        t = pd.read_csv(dosya)
    t = t.rename(columns={"xmin": "x1", "ymin": "y1", "xmax": "x2", "ymax": "y2",
                          "target_id": "kimlik"})
    t["kare"] = t["filename"].str.extract(r"(\d+)", expand=False).astype(int)
    yoksay = t["class"] == "ignored"
    sutunlar = ["kare", "kimlik"] + KUTU
    return t.loc[~yoksay, sutunlar], t.loc[yoksay, ["kare"] + KUTU]


def sekansi_takip_et(arsiv, sekans, model_yolu, cihaz):
    """Resimleri zip'ten sırayla okuyup projedeki ayarlarla takip eder."""
    model = YOLO(str(model_yolu))   # her sekansta yeni model: takip hafızası sıfırlanır
    resimler = sorted(n for n in arsiv.namelist()
                      if n.startswith(sekans + "/") and n.endswith(".jpg"))
    satirlar = []
    for ad in tqdm(resimler, desc=sekans):
        kare = cv2.imdecode(np.frombuffer(arsiv.read(ad), np.uint8), cv2.IMREAD_COLOR)
        sonuc = model.track(kare, persist=True, tracker="bytetrack.yaml",
                            classes=SINIFLAR, conf=0.10, agnostic_nms=True,
                            device=cihaz, verbose=False)[0]
        if sonuc.boxes.id is None:
            continue
        kare_no = int(Path(ad).stem.replace("img", ""))
        for kimlik, kutu in zip(sonuc.boxes.id.int().tolist(), sonuc.boxes.xyxy.tolist()):
            satirlar.append([kare_no, kimlik, *kutu])
    return pd.DataFrame(satirlar, columns=["kare", "kimlik"] + KUTU)


def yoksay_bolgesinde(kutular, bolgeler):
    """Alanının yarısından fazlası bir yoksay bölgesinde olan kutuları işaretler.

    Bu bölgelerdeki araçlar (çok uzak, çok küçük) etiketlenmemiş; orada
    bulunan araca doğru ya da yanlış diyemeyiz.
    """
    if len(kutular) == 0 or len(bolgeler) == 0:
        return np.zeros(len(kutular), dtype=bool)
    k, b = kutular[:, None, :], bolgeler[None, :, :]
    en = np.clip(np.minimum(k[..., 2], b[..., 2]) - np.maximum(k[..., 0], b[..., 0]), 0, None)
    boy = np.clip(np.minimum(k[..., 3], b[..., 3]) - np.maximum(k[..., 1], b[..., 1]), 0, None)
    alan = (kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1])
    return ((en * boy).max(axis=1) / np.maximum(alan, 1e-9)) > 0.5


def iou_uzakligi(dogru, tahmin):
    """1 - IoU. IoU 0.5'in altındaysa NaN: bu iki kutu eşleştirilemez."""
    if len(dogru) == 0 or len(tahmin) == 0:
        return np.empty((len(dogru), len(tahmin)))
    d, t = dogru[:, None, :], tahmin[None, :, :]
    en = np.clip(np.minimum(d[..., 2], t[..., 2]) - np.maximum(d[..., 0], t[..., 0]), 0, None)
    boy = np.clip(np.minimum(d[..., 3], t[..., 3]) - np.maximum(d[..., 1], t[..., 1]), 0, None)
    kesisim = en * boy
    alan_d = (d[..., 2] - d[..., 0]) * (d[..., 3] - d[..., 1])
    alan_t = (t[..., 2] - t[..., 0]) * (t[..., 3] - t[..., 1])
    iou = kesisim / (alan_d + alan_t - kesisim)
    return np.where(iou >= 0.5, 1 - iou, np.nan)


def karsilastir(dogrular, yoksay, tahminler):
    """Kare kare eşleştirme yapıp motmetrics'in hesap defterini doldurur."""
    defter = mm.MOTAccumulator(auto_id=True)
    for kare_no in sorted(dogrular["kare"].unique()):
        d = dogrular[dogrular["kare"] == kare_no]
        t = tahminler[tahminler["kare"] == kare_no]
        bolge = yoksay.loc[yoksay["kare"] == kare_no, KUTU].to_numpy(float)
        kutular = t[KUTU].to_numpy(float)
        uzaklik = iou_uzakligi(d[KUTU].to_numpy(float), kutular)

        # Yoksay bölgesindeki tahmini sadece hiçbir etiketli araca uymuyorsa at.
        # Hepsini atsaydık, doğru bulunan etiketli araçlar "kaçırıldı" sayılırdı.
        eslesebilir = (~np.isnan(uzaklik)).any(axis=0)
        kalan = eslesebilir | ~yoksay_bolgesinde(kutular, bolge)
        defter.update(d["kimlik"].tolist(), t.loc[kalan, "kimlik"].tolist(),
                      uzaklik[:, kalan])
    return defter


def boya_gore_recall(defter, dogrular):
    """Araçları kutu yüksekliğine göre gruplar; her grupta kaçı bulundu?"""
    olay = defter.mot_events
    olay = olay[olay["Type"].isin(["MATCH", "SWITCH", "MISS"])].reset_index()
    kareler = sorted(dogrular["kare"].unique())
    olay["kare"] = olay["FrameId"].map(dict(enumerate(kareler)))
    d = dogrular.assign(boy=dogrular["y2"] - dogrular["y1"])
    t = olay.merge(d[["kare", "kimlik", "boy"]], left_on=["kare", "OId"],
                   right_on=["kare", "kimlik"])
    t["bulundu"] = t["Type"] != "MISS"
    t["boy_grubu"] = pd.cut(t["boy"], [0, 25, 40, 60, 10_000],
                            labels=["<25 px", "25-40 px", "40-60 px", ">60 px"])
    return t[["boy", "boy_grubu", "bulundu"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", nargs="+", default=[str(ZIP_YOLU)])
    p.add_argument("--model", default=str(PROJE / "notebooks" / "yolo11n.pt"))
    p.add_argument("--cihaz", default="mps", help="Mac: mps, diğer: cpu")
    p.add_argument("--kayitli", action="store_true",
                   help="YOLO'yu tekrar çalıştırma, outputs/ içindeki takibi kullan")
    a = p.parse_args()

    defterler, adlar, boylar = [], [], []
    for zip_yolu in a.zip:
        with zipfile.ZipFile(zip_yolu) as arsiv:
            icerik = set(arsiv.namelist())
            for sekans in SEKANSLAR:
                if f"{sekans}/annotations.csv" not in icerik:
                    continue
                dogrular, yoksay = etiketleri_oku(arsiv, sekans)
                csv_yolu = PROJE / "outputs" / f"{sekans}_takip.csv"
                if a.kayitli and csv_yolu.exists():
                    tahminler = pd.read_csv(csv_yolu)
                else:
                    tahminler = sekansi_takip_et(arsiv, sekans, a.model, a.cihaz)
                    tahminler.to_csv(csv_yolu, index=False)
                defterler.append(karsilastir(dogrular, yoksay, tahminler))
                adlar.append(sekans)
                boylar.append(boya_gore_recall(defterler[-1], dogrular))

    ozet = mm.metrics.create().compute_many(
        defterler, names=adlar, generate_overall=True,
        metrics=["num_frames", "num_unique_objects", "mota", "idf1", "precision",
                 "recall", "num_switches", "num_misses", "num_false_positives"])
    ozet.insert(0, "kosul", [SEKANSLAR.get(s, "hepsi") for s in ozet.index])
    ozet = ozet.rename_axis("sekans").reset_index().round(3)
    ozet.to_csv(PROJE / "reports" / "takip_metrikleri.csv", index=False)
    print(ozet.to_string(index=False))

    boy = (pd.concat(boylar).groupby("boy_grubu", observed=False)["bulundu"]
           .agg(arac_kutusu="count", recall="mean").round(3).reset_index())
    boy.to_csv(PROJE / "reports" / "boya_gore_recall.csv", index=False)
    print("\nAraç boyuna göre bulunma oranı:")
    print(boy.to_string(index=False))


if __name__ == "__main__":
    main()
