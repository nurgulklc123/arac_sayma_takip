import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

AGIR_VASITA = ["truck", "bus"]


def rapor_tablosu(gecisler, video_suresi_sn, aralik_dk=5):
    """Geçişleri sabit uzunlukta zaman aralıklarına bölüp her aralığı sayar.

    Son aralık videonun sonunda biter, bu yüzden daha kısa olabilir.
    Aralıkları adil karşılaştırmak için 'dakikada_arac' sütunu kullanılır.
    """
    aralik_sn = aralik_dk * 60
    g = gecisler.copy()
    g["aralik_no"] = (g["saniye"] // aralik_sn).astype(int)
    g["agir"] = g["iz_sinifi"].isin(AGIR_VASITA)

    aralik_sayisi = int(np.ceil(video_suresi_sn / aralik_sn))
    satirlar = []
    for a in range(aralik_sayisi):
        bas = a * aralik_sn
        bit = min((a + 1) * aralik_sn, video_suresi_sn)
        sure_dk = (bit - bas) / 60
        parca = g[g["aralik_no"] == a]

        satirlar.append({
            "aralik": f"{bas / 60:g}–{round(bit / 60, 1):g} dk",
            "sure_dk": round(sure_dk, 2),
            "toplam": len(parca),
            "gelen": int((parca["yon"] == "gelen").sum()),
            "giden": int((parca["yon"] == "giden").sum()),
            "agir_vasita": int(parca["agir"].sum()),
            "dakikada_arac": round(len(parca) / sure_dk, 1),
        })
    return pd.DataFrame(satirlar)


def rapor_ozeti(gecisler, tablo, video_suresi_sn):
    """Rapor için temel sayıları bir sözlük olarak döndürür."""
    toplam = len(gecisler)
    sure_dk = video_suresi_sn / 60
    agir = int(gecisler["iz_sinifi"].isin(AGIR_VASITA).sum())
    yogun = tablo.loc[tablo["dakikada_arac"].idxmax()]

    return {
        "Toplam araç": toplam,
        "Video süresi (dk)": round(sure_dk, 1),
        "Dakikada ortalama araç": round(toplam / sure_dk, 1),
        "Saatlik tahmini araç": int(round(toplam / sure_dk * 60)),
        "Gelen (%)": round((gecisler["yon"] == "gelen").mean() * 100, 1),
        "Giden (%)": round((gecisler["yon"] == "giden").mean() * 100, 1),
        "Ağır vasıta (kamyon + otobüs)": agir,
        "Ağır vasıta oranı (%)": round(agir / toplam * 100, 1),
        "En yoğun aralık": yogun["aralik"],
        "En yoğun aralıkta dakikada araç": yogun["dakikada_arac"],
    }


def rapor_grafigi(tablo, kayit_yolu=None):
    """Her aralık için gelen ve giden araçları (dakikada) yan yana çubuklarla çizer."""
    x = np.arange(len(tablo))
    genislik = 0.4

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - genislik / 2, tablo["gelen"] / tablo["sure_dk"], genislik, label="Gelen")
    ax.bar(x + genislik / 2, tablo["giden"] / tablo["sure_dk"], genislik, label="Giden")
    ax.set_xticks(x)
    ax.set_xticklabels(tablo["aralik"])
    ax.set_xlabel("Zaman aralığı")
    ax.set_ylabel("Dakikada araç")
    ax.set_title("5 dakikalık aralıklarla trafik yoğunluğu")
    ax.legend()
    fig.tight_layout()

    if kayit_yolu is not None:
        fig.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
    return fig