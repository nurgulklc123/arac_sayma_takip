from pathlib import Path

import cv2
import pandas as pd
from tqdm.auto import tqdm
from ultralytics import YOLO

ARAC_SINIFLARI = [2, 3, 5, 7]   # car, motorcycle, bus, truck


def takip_et(video_yolu, csv_yolu, baslangic_kare=0, kare_sayisi=None,
             model_adi="yolo11n.pt", cihaz="mps"):
    """Videodaki araçları takip eder ve sonuçları CSV dosyasına kaydeder.

    Her satır, bir karedeki bir aracı temsil eder:
    kare, saniye, kimlik, sinif, guven, x1, y1, x2, y2
    """
    model = YOLO(model_adi)

    video = cv2.VideoCapture(str(video_yolu))
    if not video.isOpened():
        raise FileNotFoundError(f"Video açılamadı: {video_yolu}")

    fps = video.get(cv2.CAP_PROP_FPS)
    toplam_kare = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    if kare_sayisi is None:
        kare_sayisi = toplam_kare - baslangic_kare

    video.set(cv2.CAP_PROP_POS_FRAMES, baslangic_kare)

    satirlar = []

    for i in tqdm(range(kare_sayisi), desc="Takip"):
        basarili, kare = video.read()
        if not basarili:
            break

        sonuc = model.track(kare, persist=True, tracker="bytetrack.yaml",
                            classes=ARAC_SINIFLARI, conf=0.10, agnostic_nms=True,
                            device=cihaz, verbose=False)[0]

        if sonuc.boxes.id is None:
            continue

        kare_no = baslangic_kare + i
        kutular = sonuc.boxes.xyxy.tolist()
        kimlikler = sonuc.boxes.id.int().tolist()
        siniflar = sonuc.boxes.cls.int().tolist()
        guvenler = sonuc.boxes.conf.tolist()

        for (x1, y1, x2, y2), kimlik, sinif, guven in zip(kutular, kimlikler, siniflar, guvenler):
            satirlar.append({
                "kare": kare_no,
                "saniye": round(kare_no / fps, 2),
                "kimlik": kimlik,
                "sinif": model.names[sinif],
                "guven": round(guven, 3),
                "x1": round(x1), "y1": round(y1),
                "x2": round(x2), "y2": round(y2),
            })

    video.release()

    tablo = pd.DataFrame(satirlar)
    Path(csv_yolu).parent.mkdir(parents=True, exist_ok=True)
    tablo.to_csv(csv_yolu, index=False)
    return tablo