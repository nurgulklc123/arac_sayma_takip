"""Araç sayma ve takip - Streamlit arayüzü.

Sözde kod:
    kullanıcı video yükler
    ilk kareyi göster, kullanıcı sayma çizgisinin yerini seçsin
    "Say" düğmesine basınca: takip et -> çizgi geçişlerini bul -> videoya çiz
    sayıları, videoyu ve CSV indirme düğmesini göster

Çalıştırma (proje klasöründe):  streamlit run app/app.py
"""
import sys
import tempfile
from pathlib import Path

import cv2
import streamlit as st
import torch

PROJE = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJE))

from src.count import gecisleri_bul  # noqa: E402
from src.draw import sayimi_ciz  # noqa: E402
from src.report import AGIR_VASITA  # noqa: E402
from src.track import takip_et  # noqa: E402

YEREL_MODEL = PROJE / "notebooks" / "yolo11n.pt"
MODEL = str(YEREL_MODEL) if YEREL_MODEL.exists() else "yolo11n.pt"   # yoksa kendisi indirir


def cihaz_sec():
    if torch.backends.mps.is_available():
        return "mps"      # Mac'in grafik işlemcisi
    return "cuda" if torch.cuda.is_available() else "cpu"


st.set_page_config(page_title="Araç Sayma ve Takip", layout="wide")
st.title("Araç Sayma ve Takip")
st.caption("YOLO11n ile tespit, ByteTrack ile takip, sanal çizgi ile sayım.")

yuklenen = st.file_uploader("Trafik videosu yükle", type=["mp4", "mov", "avi"])
if yuklenen is None:
    st.info("Başlamak için sabit kamerayla çekilmiş bir trafik videosu yükle.")
    st.stop()

# OpenCV dosya yolu ister; yüklenen videoyu geçici bir klasöre yazıyoruz
if st.session_state.get("dosya_id") != yuklenen.file_id:
    klasor = Path(tempfile.mkdtemp())
    video_yolu = klasor / f"video{Path(yuklenen.name).suffix.lower()}"
    video_yolu.write_bytes(yuklenen.getbuffer())
    st.session_state.update(dosya_id=yuklenen.file_id, video_yolu=video_yolu, sonuc=None)
video_yolu = st.session_state["video_yolu"]

video = cv2.VideoCapture(str(video_yolu))
fps = video.get(cv2.CAP_PROP_FPS)
toplam_kare = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
basarili, ilk_kare = video.read()
video.release()
if not basarili or fps <= 0:
    st.error("Video okunamadı. Başka bir dosya dene.")
    st.stop()

yukseklik, genislik = ilk_kare.shape[:2]
sure = max(1, int(toplam_kare / fps))

with st.sidebar:
    st.header("Ayarlar")
    cizgi_y = st.slider("Sayma çizgisinin yeri (y)", 0, yukseklik, int(yukseklik * 0.625),
                        help="Çizgiyi araçların net ve birbirinden ayrı göründüğü yere koy.")
    islenecek = st.number_input("Kaç saniyesi işlensin?", 1, sure, min(20, sure))

onizleme = ilk_kare.copy()
cv2.line(onizleme, (0, cizgi_y), (genislik, cizgi_y), (0, 0, 255), 3)
st.image(cv2.cvtColor(onizleme, cv2.COLOR_BGR2RGB), caption="Sayma çizgisi önizlemesi")

if st.button("Say", type="primary"):
    kare_sayisi = min(int(islenecek * fps), toplam_kare)
    cikis = video_yolu.parent / "sayilmis.mp4"
    with st.spinner("Araçlar takip ediliyor..."):
        takip = takip_et(video_yolu, video_yolu.parent / "takip.csv",
                         kare_sayisi=kare_sayisi, model_adi=MODEL, cihaz=cihaz_sec())
    if takip.empty:
        st.session_state["sonuc"] = None
        st.warning("Bu bölümde araç bulunamadı.")
    else:
        gecisler = gecisleri_bul(takip, cizgi_y)
        with st.spinner("Video hazırlanıyor..."):
            kod = sayimi_ciz(video_yolu, cikis, takip, gecisler, cizgi_y,
                             kare_sayisi=kare_sayisi)
        st.session_state["sonuc"] = (gecisler, cikis.read_bytes(), kod, cizgi_y)

if st.session_state.get("sonuc"):
    gecisler, video_verisi, kod, sayilan_y = st.session_state["sonuc"]
    st.subheader(f"Sonuç (çizgi y = {sayilan_y})")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Toplam araç", len(gecisler))
    s2.metric("Gelen", int((gecisler["yon"] == "gelen").sum()))
    s3.metric("Giden", int((gecisler["yon"] == "giden").sum()))
    s4.metric("Ağır vasıta", int(gecisler["iz_sinifi"].isin(AGIR_VASITA).sum()))

    if kod == "avc1":
        st.video(video_verisi)
    else:
        st.info("Bu bilgisayarda video tarayıcıda oynatılamıyor; indirip izleyebilirsin.")
    st.download_button("Sayılmış videoyu indir", video_verisi, "sayilmis.mp4", "video/mp4")
    st.download_button("Sayım tablosunu indir (CSV)",
                       gecisler.to_csv(index=False).encode("utf-8-sig"),
                       "sayim.csv", "text/csv")
    st.dataframe(gecisler, hide_index=True)
    st.caption("Sınırlılık: Uzun kamyonlar ve dorseler bazen parça parça algılanıp "
               "birden fazla kez sayılabilir.")
