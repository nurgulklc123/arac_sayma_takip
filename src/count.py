import numpy as np
import pandas as pd


def gecisleri_bul(takip, cizgi_y):
    """Takip tablosunda yatay sayma çizgisini geçen araçları bulur.

    Her araç sadece ilk geçişinde sayılır.
    Aşağı doğru geçen araç (kameraya yaklaşan) "gelen",
    yukarı doğru geçen araç (kameradan uzaklaşan) "giden" olarak etiketlenir.
    Aracın türü, bütün izi boyunca en sık görülen sınıftır.
    """
    t = takip.copy()
    t["merkez_x"] = (t["x1"] + t["x2"]) / 2
    t["merkez_y"] = (t["y1"] + t["y2"]) / 2
    t = t.sort_values(["kimlik", "kare"]).reset_index(drop=True)

    t["alt_tarafta"] = t["merkez_y"] >= cizgi_y
    t["onceki_alt_tarafta"] = t.groupby("kimlik")["alt_tarafta"].shift(1)

    gecis = t[
        t["onceki_alt_tarafta"].notna()
        & (t["alt_tarafta"] != t["onceki_alt_tarafta"])
    ].copy()
    gecis["yon"] = np.where(gecis["alt_tarafta"], "gelen", "giden")
    gecis = gecis.drop_duplicates(subset="kimlik", keep="first")

    iz_sinifi = (t.groupby("kimlik")["sinif"]
                 .agg(lambda s: s.mode()[0])
                 .rename("iz_sinifi"))
    gecis = gecis.merge(iz_sinifi, on="kimlik")

    sutunlar = ["kimlik", "kare", "saniye", "yon", "merkez_x", "iz_sinifi"]
    return gecis[sutunlar].reset_index(drop=True)