"""Takip ve sayım sonuçlarını videonun üstüne çizer.

Sözde kod:
    her kare için:
        o karede çizgiyi yeni geçen araç varsa sayacı artır
        çizgiyi çiz, araç kutularını ve numaralarını çiz
        sayaçları köşeye yaz ve kareyi yeni videoya ekle
"""
import cv2

BEYAZ, YESIL, KIRMIZI, SIYAH = (255, 255, 255), (0, 200, 0), (0, 0, 255), (0, 0, 0)
YAZI = cv2.FONT_HERSHEY_SIMPLEX


def yazi_yaz(kare, metin, konum, boyut=0.8):
    """Siyah kutu üstüne beyaz yazı: her arka planda okunur."""
    (en, boy), alt = cv2.getTextSize(metin, YAZI, boyut, 2)
    x, y = konum
    cv2.rectangle(kare, (x - 6, y - boy - 6), (x + en + 6, y + alt + 2), SIYAH, -1)
    cv2.putText(kare, metin, konum, YAZI, boyut, BEYAZ, 2)


def video_yazici(yol, fps, boyut):
    """Tarayıcıda oynayan H.264'ü dener; olmazsa mp4v ile yazar."""
    for kod in ("avc1", "mp4v"):
        yazici = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*kod), fps, boyut)
        if yazici.isOpened():
            return yazici, kod
    raise RuntimeError(f"Video yazılamadı: {yol}")


def sayimi_ciz(video_yolu, cikis_yolu, takip, gecisler, cizgi_y,
               baslangic_kare=0, kare_sayisi=None):
    """Sayılmış videoyu kaydeder. Beyaz kutu: sayılmadı, yeşil kutu: sayıldı."""
    video = cv2.VideoCapture(str(video_yolu))
    fps = video.get(cv2.CAP_PROP_FPS)
    boyut = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
             int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if kare_sayisi is None:
        kare_sayisi = int(video.get(cv2.CAP_PROP_FRAME_COUNT)) - baslangic_kare
    video.set(cv2.CAP_PROP_POS_FRAMES, baslangic_kare)

    yazici, kod = video_yazici(cikis_yolu, fps, boyut)
    kareye_gore = dict(list(takip.groupby("kare")))
    gecis_karesi = dict(zip(gecisler["kimlik"], gecisler["kare"]))
    gecenler = gecisler.groupby("kare")["yon"].apply(list).to_dict()
    sayac = {"gelen": 0, "giden": 0}

    for kare_no in range(baslangic_kare, baslangic_kare + kare_sayisi):
        basarili, kare = video.read()
        if not basarili:
            break
        for yon in gecenler.get(kare_no, []):
            sayac[yon] += 1

        cv2.line(kare, (0, cizgi_y), (boyut[0], cizgi_y), KIRMIZI, 2)
        if kare_no in kareye_gore:
            for r in kareye_gore[kare_no].itertuples():
                sayildi = kare_no >= gecis_karesi.get(r.kimlik, float("inf"))
                renk = YESIL if sayildi else BEYAZ
                cv2.rectangle(kare, (r.x1, r.y1), (r.x2, r.y2), renk, 2)
                cv2.putText(kare, f"#{r.kimlik}", (r.x1, r.y1 - 4), YAZI, 0.5, renk, 2)
        yazi_yaz(kare, f"GIDEN: {sayac['giden']}", (20, 45))
        yazi_yaz(kare, f"GELEN: {sayac['gelen']}", (20, 85))
        yazici.write(kare)

    video.release()
    yazici.release()
    return kod
