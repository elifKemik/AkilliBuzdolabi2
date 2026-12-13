"""
Akıllı Buzdolabı - Flet masaüstü / telefon arayüzü ("Buz kapağı" teması)
=========================================================================
Görünüm Flet ile, bütün işler arayuz.py'de: tarama, takip modu, tazelik, raf ömrü, bildirim,
tarif ve saklama verileri oradan gelir (arayuz.py içindeki Flask uygulaması test_client ile çağrılır).
Bu dosyada hiçbir hesap yapılmaz.

  - Sayfa beyaz emaye bir buzdolabı kapağı gibi, üstte bildirim zili (okunmamış sayısı)
  - Koyu "dijital ekran": sistem saati, ürün sayısı, uyarı sayısı, +1 gün / Bugüne dön
  - Sekmeler: Dolabım · Tarifler · Saklama · Bildirimler
  - Tazelik kararı seçimi (model / model + Ollama / sadece Ollama) ve Takip modu

Aynı klasörde olması gerekenler: arayuz.py ve onun istediği dosyalar (best_v7.pt, iki .onnx model,
birlestir_hepsi.py, raf_omru.py). İsteğe bağlı: test_paket/test/images/ -> örnek fotoğraflar

Kurulum : pip install flet==1.1.4
Çalıştır: python arayuz_flet.py                     -> bilgisayarda pencere
          flet run --ios arayuz_flet.py             -> iPhone (Flet uygulamasıyla karekod okut)
          flet run --android arayuz_flet.py         -> Android
"""

import os, sys, io, base64, asyncio
from concurrent.futures import ThreadPoolExecutor

import cv2
import flet as ft

KLASOR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KLASOR)
os.chdir(KLASOR)

# ---------------------------------------------------------------------------
# Arka plan: arayuz.py tek iş parçacığında
# ---------------------------------------------------------------------------
_IS = ThreadPoolExecutor(max_workers=1, thread_name_prefix='buzdolabi')
_ARKA = {}


def _yukle():
    import arayuz as A                      # modeller burada yüklenir (birkaç saniye)
    _ARKA['A'] = A
    _ARKA['c'] = A.app.test_client()


def _istek(yol, yontem='GET', json=None, form=None):
    c = _ARKA['c']
    if yontem == 'GET':
        r = c.get(yol)
    elif form is not None:
        r = c.post(yol, data=form, content_type='multipart/form-data')
    else:
        r = c.post(yol, json=json if json is not None else {})
    v = r.get_json(silent=True) or {}
    if r.status_code >= 400:
        raise RuntimeError(v.get('hata', f'Hata ({r.status_code})'))
    return v


def _kucuk_resim(yol, genislik=96):
    g = cv2.imread(yol)
    if g is None:
        return None
    h, w = g.shape[:2]
    g = cv2.resize(g, (genislik, int(h * genislik / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode('.jpg', g, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


async def arka(fn, *a, **k):
    return await asyncio.wrap_future(_IS.submit(fn, *a, **k))


async def istek(yol, yontem='GET', json=None, form=None):
    return await arka(_istek, yol, yontem, json, form)




# ---------------------------------------------------------------------------
# "Buz kapağı" teması (arayuz13_flet3): renkler
# ---------------------------------------------------------------------------
ZEMIN = '#D3DEE4'          # dolabın durduğu duvar
KAPAK = '#FCFEFF'          # beyaz emaye kapak
KAPAK_KENAR = '#BFCCD4'
MUREKKEP = '#15303C'       # yazı
SOLUK = '#4D6876'
EKRAN = '#13232B'          # dijital ekran
EKRAN_YAZI = '#9ED4F2'
EKRAN_SOLUK = '#7FA7BA'
MAVI = '#1F6FA3'
MAGNET = '#F2C744'
KIRMIZI = '#D4402E'
BEYAZ = '#FFFFFF'
SEKME_ZEMIN = '#E6EEF2'
MONO = 'Consolas'          # Windows'ta var; yoksa Flet varsayılan yazı tipine düşer

# (anahtar, başlık, açıklama, başlık rengi, raf rengi, raf kenarı, çubuk rengi, gün yazısı rengi, koşul)
RAFLAR = [
    ('hemen', 'Hemen tüket', '1 gün veya daha az', '#A3301F', '#F6E9E6', '#E4C3BC', KIRMIZI, '#8A4A40',
     lambda u: u['kalan'] <= 1),
    ('hafta', 'Bu hafta', '2 – 7 gün', '#7A5A0E', '#F7F0DD', '#E3D2A4', '#D99A1E', '#7A5D17',
     lambda u: 1 < u['kalan'] <= 7),
    ('rahat', 'Uzun süre dayanır', '7 günden fazla', '#2B6340', '#E7F2EB', '#BCD8C6', '#3D8456', '#2F6644',
     lambda u: u['kalan'] > 7),
]
SIMGE = {'eklendi': '＋', 'cikarildi': '−', 'tazelik': '↻', 'iyilesme_bekliyor': '?', 'tazelik_yok_sayildi': '＝'}


def gun_yazi(k):
    if k <= 0:
        return '0 gün'
    if k < 1:
        return f'{round(k * 24)} saat'
    return f'{int(k)} gün'


def etiket(u):
    """(yazı, yazı rengi, zemin rengi) ya da None"""
    if u['tazelik_kod'] == 'curuk':
        return ('Çürük, at', BEYAZ, '#C23A27')
    if u['tazelik_kod'] == 'belirsiz':
        return ('Emin değilim', '#5F4A12', '#F6E7B8')
    if u['kalan'] <= 0:
        return ('Süresi doldu', BEYAZ, '#C23A27')
    if u['tazelik_kod'] == 'orta':
        return ('Orta taze', '#5F4A12', '#F6E7B8')
    if u['tazelik_kod'] == 'taze':
        return ('Taze', '#1E4A30', '#E3F1E8')
    return None


def yazi(deger, boy=14, kalin=False, renk=MUREKKEP, **k):
    agirlik = ft.FontWeight.W_800 if kalin == 2 else ft.FontWeight.W_700 if kalin else None
    return ft.Text(deger, size=boy, weight=agirlik, color=renk, **k)


def hap(metin, renk, zemin, boy=11, kenar=None):
    return ft.Container(content=yazi(metin, boy, kalin=True, renk=renk), bgcolor=zemin, border_radius=6,
                        padding=ft.Padding.symmetric(horizontal=7, vertical=1),
                        border=ft.Border.all(1, kenar) if kenar else None)


def bos_kutu(emoji, metin):
    return ft.Container(content=ft.Column([yazi(emoji, 40), yazi(metin, 14, renk=SOLUK, text_align=ft.TextAlign.CENTER)],
                                          horizontal_alignment=ft.CrossAxisAlignment.CENTER),
                        padding=24, alignment=ft.Alignment.CENTER)


def ekran_kutusu(icerik, dolgu=12):
    """Buzdolabı kapağındaki koyu dijital ekran."""
    return ft.Container(content=icerik, bgcolor=EKRAN, border_radius=16, padding=dolgu,
                        border=ft.Border.all(1, '#0A161C'))


def magnet(ikon, on_click=None, boyut=46):
    """Sarı buzdolabı magneti gibi duran yuvarlak düğme."""
    return ft.Container(content=ft.Icon(ikon, color='#3A2A05', size=22), width=boyut, height=boyut,
                        border_radius=boyut, bgcolor=MAGNET, alignment=ft.Alignment.CENTER,
                        rotate=ft.Rotate(angle=-0.14), on_click=on_click, ink=True,
                        shadow=ft.BoxShadow(blur_radius=0, offset=ft.Offset(0, 3), color='#C99A16'))


# ---------------------------------------------------------------------------
# Uygulama
# ---------------------------------------------------------------------------
async def main(page: ft.Page):
    page.title = 'Akıllı Buzdolabı'
    page.bgcolor = ZEMIN
    page.padding = ft.Padding.symmetric(horizontal=12, vertical=10)
    page.theme_mode = ft.ThemeMode.LIGHT
    page.scroll = ft.ScrollMode.AUTO

    durum_yuk = yazi('Modeller yükleniyor, birkaç saniye sürebilir...', 16, renk=SOLUK)
    page.add(ft.SafeArea(content=durum_yuk))
    await arka(_yukle)
    page.controls.clear()

    secici = ft.FilePicker()
    S = {'sayfa': 'buzdolabi', 'okunmamis': 0, 'gosterilen': set(), 'onceki_idler': set(), 'mesgul': False}

    # --- üst kısım: logo, başlık, magnet zil -----------------------------------
    rozet = ft.Container(content=yazi('', 12, kalin=2, renk=BEYAZ), bgcolor=KIRMIZI, border_radius=11,
                         height=22, padding=ft.Padding.symmetric(horizontal=6), alignment=ft.Alignment.CENTER,
                         border=ft.Border.all(2, KAPAK), right=0, top=0, visible=False)
    zil = ft.Stack([ft.Container(content=magnet(ft.Icons.NOTIFICATIONS, lambda e: page.run_task(sayfa_ac, 'bildirim')),
                                 padding=ft.Padding.only(top=6, right=6)), rozet], width=56, height=56)
    logo = ft.Container(content=ft.Icon(ft.Icons.KITCHEN, color=EKRAN_YAZI, size=24), width=40, height=40,
                        bgcolor=MUREKKEP, border_radius=12, alignment=ft.Alignment.CENTER)
    ust = ft.Row([ft.Row([logo, ft.Column([yazi('Buzdolabım', 26, kalin=2),
                                           yazi('Akıllı envanter ve tazelik', 12, renk=SOLUK)], spacing=0)], spacing=10),
                  zil], alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                 vertical_alignment=ft.CrossAxisAlignment.CENTER)

    # --- dijital ekran: saat, ürün ve uyarı sayısı, zaman düğmeleri -----------
    tarih = yazi('-', 17, kalin=True, renk=EKRAN_YAZI, font_family=MONO)
    fark = yazi('', 12, renk=EKRAN_SOLUK)
    urun_sayi = yazi('0', 22, kalin=True, renk=EKRAN_YAZI, font_family=MONO)
    uyari_sayi = yazi('0', 22, kalin=True, renk='#FF8C78', font_family=MONO)
    ileri_btn = ft.Button('+1 gün', style=ft.ButtonStyle(bgcolor='#24404D', color=EKRAN_YAZI,
                                                        shape=ft.RoundedRectangleBorder(radius=10)))
    bugun_btn = ft.TextButton('Bugüne dön', visible=False, style=ft.ButtonStyle(color=EKRAN_YAZI))
    ekran = ekran_kutusu(ft.Row([
        ft.Column([yazi('SİSTEM SAATİ', 11, renk=EKRAN_SOLUK, font_family=MONO), ft.Row([tarih, fark], spacing=6, wrap=True)],
                  spacing=1),
        ft.Row([ft.Column([urun_sayi, yazi('ürün', 11, renk=EKRAN_SOLUK)], spacing=0, horizontal_alignment=ft.CrossAxisAlignment.CENTER),
                ft.Column([uyari_sayi, yazi('uyarı', 11, renk='#E9A397')], spacing=0, horizontal_alignment=ft.CrossAxisAlignment.CENTER),
                ileri_btn, bugun_btn], spacing=14, wrap=True, vertical_alignment=ft.CrossAxisAlignment.CENTER),
    ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN, wrap=True, run_spacing=8,
       vertical_alignment=ft.CrossAxisAlignment.CENTER))

    # --- sekmeler (tek parça, aktif olan beyaz) -------------------------------
    sekme_btn = {}

    def sekme(ad, metin):
        b = ft.Container(content=yazi(metin, 12.5, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS, no_wrap=True),
                         height=36, border_radius=11, alignment=ft.Alignment.CENTER,
                         padding=ft.Padding.symmetric(horizontal=2), expand=True, ink=True,
                         on_click=lambda e: page.run_task(sayfa_ac, ad))
        sekme_btn[ad] = b
        return b

    sekmeler = ft.Container(content=ft.Row([sekme('buzdolabi', 'Dolabım'), sekme('tarif', 'Tarifler'),
                                            sekme('saklama', 'Saklama'), sekme('bildirim', 'Bildirimler')], spacing=4),
                            bgcolor=SEKME_ZEMIN, border_radius=14, padding=4)

    # --- Dolabım: tarama paneli -----------------------------------------------
    durum = yazi('', 13)
    durum_kutu = ft.Container(content=ft.Row([ft.Icon(ft.Icons.CHECK_CIRCLE, color='#2B6340', size=22), durum], spacing=8),
                              bgcolor='#E8F3EC', border_radius=12, padding=ft.Padding.symmetric(horizontal=10, vertical=8),
                              visible=False)
    sonuc_resim = ft.Image(src=b'', fit=ft.BoxFit.CONTAIN, border_radius=12)
    resim_cerceve = ft.Container(content=sonuc_resim, border=ft.Border.all(4, EKRAN), border_radius=16,
                                 bgcolor=EKRAN, visible=False)
    bulunan = ft.Row(wrap=True, spacing=6, run_spacing=6)
    takip = ft.Checkbox(label='Takip modu', value=False, active_color=MAVI)
    kaynak = ft.Dropdown(label='Tazelik kararı', value='yerel', dense=True, text_size=13, border_radius=12,
                         options=[ft.DropdownOption(key='yerel', text='Eğittiğimiz model'),
                                  ft.DropdownOption(key='birlikte', text='Model + yapay zekâ kontrolü'),
                                  ft.DropdownOption(key='ollama', text='Sadece yapay zekâ (Ollama)')])
    sec_btn = ft.Button('Fotoğraf seç', icon=ft.Icons.PHOTO_CAMERA,
                        style=ft.ButtonStyle(bgcolor=MAVI, color=BEYAZ, shape=ft.RoundedRectangleBorder(radius=14),
                                             padding=ft.Padding.symmetric(horizontal=18, vertical=16)))
    kucukler = ft.Row(wrap=True, spacing=8)
    ornek_kutu = ft.Column([yazi('Ya da örnek bir buzdolabı fotoğrafı dene:', 12, renk=SOLUK), kucukler], visible=False, spacing=6)

    tarama = ft.Container(content=ft.Column([
        ft.Row([yazi('Buzdolabını tara', 18, kalin=True), sec_btn], alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
               wrap=True, vertical_alignment=ft.CrossAxisAlignment.CENTER),
        kaynak,
        ft.Column([takip, yazi('Fotoğraflar aynı dolabın farklı saatleri sayılır; girenler ve çıkanlar ayrı görünür.',
                               12, renk=SOLUK)], spacing=0),
        ornek_kutu, durum_kutu, resim_cerceve, bulunan,
    ], spacing=12), bgcolor='#F2F6F8', border_radius=20, padding=16, col={'xs': 12, 'md': 5, 'lg': 4})

    # --- Dolabım: cam raflar ---------------------------------------------------
    raflar = ft.Column(spacing=14)
    hareketler = ft.Column(spacing=10, visible=False)
    bosalt_btn = ft.TextButton('Listeyi temizle', style=ft.ButtonStyle(color=SOLUK))
    sag = ft.Column([raflar, hareketler,
                     yazi('Kalan günler, ürünün dolaba girdiği andan itibaren yaklaşık saklama sürelerine göre hesaplanır. '
                          'Model emin değilse "Emin değilim" yazar, o ürünü gözle kontrol et.', 12, renk=SOLUK),
                     bosalt_btn], spacing=14, col={'xs': 12, 'md': 7, 'lg': 8})
    sayfa_buzdolabi = ft.ResponsiveRow([tarama, sag], spacing=18, run_spacing=18,
                                       vertical_alignment=ft.CrossAxisAlignment.START)

    # --- Tarifler ve Saklama ---------------------------------------------------
    yemek_sayac = ft.Container(visible=False)
    atilacak = ft.Column()
    yemekler = ft.ResponsiveRow(spacing=12, run_spacing=12)
    sayfa_tarif = ft.Column([
        ft.Column([yazi('Ne pişirsem?', 22, kalin=2), yazi('Dolabındakilerle yapabileceklerin. Tüketilmesi yaklaşanları kullananlar önce gelir.', 13, renk=SOLUK)], spacing=2),
        yemek_sayac, atilacak, yemekler,
        yazi('Tuz, yağ, baharat ve su evde var sayılır. Çürük görünen ürünler tariflere katılmaz.', 12, renk=SOLUK),
    ], spacing=12, visible=False)

    sema = ft.ResponsiveRow(spacing=10, run_spacing=10)
    saklama_icerde = ft.ResponsiveRow(spacing=10, run_spacing=10)
    saklama_diger = ft.ResponsiveRow(spacing=10, run_spacing=10)
    genel = ft.Column(spacing=4)
    rehber_tum = ft.ExpansionTile(title=yazi('Tüm ürünler için saklama rehberi', 14, kalin=True), controls=[saklama_diger])
    icerde_baslik = yazi('Önce bunlara dikkat et', 15, kalin=True, visible=False)
    sayfa_saklama = ft.Column([
        ft.Column([yazi('Nasıl saklamalı?', 22, kalin=2), yazi('Dolabındakiler nereye konmalı', 13, renk=SOLUK)], spacing=2),
        sema, icerde_baslik, saklama_icerde,
        ekran_kutusu(genel), rehber_tum,
        yazi('Süreler yaklaşık değerlerdir. Ürünün üzerindeki son kullanma tarihi ve saklama koşulları her zaman önceliklidir.', 12, renk=SOLUK),
    ], spacing=12, visible=False)

    # --- Bildirimler -----------------------------------------------------------
    bildirim_liste = ft.Column(spacing=10)
    sayfa_bildirim = ft.Column([
        ft.Column([yazi('Bildirimler', 22, kalin=2), yazi('Hemen tüketilmesi gerekenler', 13, renk=SOLUK)], spacing=2),
        ekran_kutusu(ft.Row([ft.Container(content=ft.Icon(ft.Icons.NOTIFICATIONS, color='#3A2A05', size=20), width=38, height=38,
                                          border_radius=38, bgcolor=MAGNET, alignment=ft.Alignment.CENTER, rotate=ft.Rotate(angle=-0.14)),
                             yazi('Bir ürün "Hemen tüket" rafına düşünce (1 gün veya daha az kaldığında ya da çürük göründüğünde) burada haber veririz.',
                                  13, renk='#D6ECF7', expand=True)], spacing=12)),
        bildirim_liste,
        yazi('Bildirimler bu sayfa açılınca okundu sayılır.', 12, renk=SOLUK),
    ], spacing=12, visible=False)

    SAYFALAR = {'buzdolabi': sayfa_buzdolabi, 'tarif': sayfa_tarif, 'saklama': sayfa_saklama, 'bildirim': sayfa_bildirim}

    # --- buzdolabı kapağı + krom kulp -----------------------------------------
    kapak_ici = ft.Column([ust, ekran, sekmeler, sayfa_buzdolabi, sayfa_tarif, sayfa_saklama, sayfa_bildirim], spacing=14,
                          horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
    kapak = ft.Container(content=kapak_ici, bgcolor=KAPAK, border_radius=30, border=ft.Border.all(1, KAPAK_KENAR),
                         padding=ft.Padding.only(left=16, top=18, right=34, bottom=18),
                         shadow=[ft.BoxShadow(blur_radius=0, offset=ft.Offset(0, 6), color='#B5C3CB'),
                                 ft.BoxShadow(blur_radius=24, offset=ft.Offset(0, 14), color='#2E46551F')])
    kulp = ft.Container(width=16, height=200, right=8, top=260, border_radius=9, bgcolor='#B9C6CE',
                        border=ft.Border.all(1, '#98A8B2'), padding=ft.Padding.only(left=2, top=6, bottom=6),
                        shadow=ft.BoxShadow(blur_radius=6, offset=ft.Offset(-2, 3), color='#28465533'),
                        content=ft.Container(width=4, bgcolor='#EEF3F6', border_radius=2))

    # ---------------------------------------------------------------------------
    # Çizim
    # ---------------------------------------------------------------------------
    def sekme_stil():
        for ad, b in sekme_btn.items():
            aktif = ad == S['sayfa']
            b.bgcolor = BEYAZ if aktif else None
            b.shadow = ft.BoxShadow(blur_radius=3, offset=ft.Offset(0, 1), color='#15303C2E') if aktif else None
            b.content.weight = ft.FontWeight.W_700 if aktif else ft.FontWeight.W_500
            b.content.color = MUREKKEP if aktif else '#3E5967'
        n = S['okunmamis']
        rozet.visible = bool(n)
        rozet.content.value = '99+' if n > 99 else str(n)
        page.title = f'({n}) Akıllı Buzdolabı' if n else 'Akıllı Buzdolabı'

    def urun_karti(x, raf):
        _, _, _, _, _, kenar, cubuk, gun_renk, _ = raf
        et = etiket(x)
        yeni = bool(S['onceki_idler']) and x['id'] not in S['onceki_idler']
        return ft.Container(
            content=ft.Column([
                ft.Row([yazi(x['emoji'], 24), yazi(x['ad'], 14, kalin=True, expand=True, max_lines=1,
                                                   overflow=ft.TextOverflow.ELLIPSIS)], spacing=6),
                ft.ProgressBar(value=max(0.0, min(1.0, x['oran'])), color=cubuk, bgcolor='#EEF2F4', bar_height=5, border_radius=3),
                ft.Row([yazi(gun_yazi(x['kalan']) + ' kaldı', 12, renk=gun_renk)] +
                       ([hap(et[0], et[1], et[2])] if et else []), spacing=6, wrap=True, run_spacing=4),
            ], spacing=6),
            bgcolor=BEYAZ, border_radius=12, padding=ft.Padding.symmetric(horizontal=10, vertical=9),
            border=ft.Border.all(2, MAVI) if yeni else None,
            shadow=ft.BoxShadow(blur_radius=0, offset=ft.Offset(0, 2), color=kenar),
            col={'xs': 6, 'sm': 4, 'lg': 3})

    def hareket_satir(h, kisa):
        alt = [yazi(f"{SIMGE.get(h['olay'], '')} {h['ad'] if kisa else h['metin']}", 14)]
        if h['aciklama']:
            alt.append(yazi(h['aciklama'], 12, renk=SOLUK))
        return ft.Container(content=ft.Row([yazi(h['emoji'], 20), ft.Column(alt, spacing=0, expand=True),
                                            yazi(h['saat'], 11, renk=SOLUK)]),
                            padding=ft.Padding.symmetric(horizontal=12, vertical=8), bgcolor=BEYAZ,
                            border=ft.Border.all(1, '#DCE5EA'), border_radius=12)

    def hareket_bolum(baslik, l, bos, kisa):
        return ft.Column([yazi(f'{baslik}  {len(l)}', 15, kalin=True)] +
                         ([hareket_satir(h, kisa) for h in l] if l else [yazi(bos, 12, renk=SOLUK)]), spacing=6)

    def ciz(v):
        S['okunmamis'] = v.get('bildirim_okunmamis', 0)
        if S['sayfa'] == 'bildirim' and S['okunmamis']:
            page.run_task(bildirim_yukle)
        else:
            yeni_uyari(v.get('yeni_bildirimler', []))
        sekme_stil()
        tarih.value = v['simdi']
        f = []
        if v['gun_farki']:
            f.append(f"{v['gun_farki']} gün")
        if v['saat_farki']:
            f.append(f"{v['saat_farki']} saat")
        fark.value = '(+' + ' '.join(f) + ')' if f else ''
        bugun_btn.visible = bool(f)

        u = v['urunler']
        urun_sayi.value = str(len(u))
        uyari_sayi.value = str(len([x for x in u if x['kalan'] <= 1]))
        raflar.controls.clear()
        if not u:
            raflar.controls.append(ft.Container(content=bos_kutu('🧊', 'Buzdolabı boş görünüyor. İlk taramayı yapınca ürünler burada raf raf listelenir.'),
                                                bgcolor='#F2F6F8', border_radius=16))
            S['onceki_idler'] = set()
        else:
            for raf in RAFLAR:
                ad, baslik, aciklama, b_renk, bg, kenar, _, gun_renk, kosul = raf
                grup = [x for x in u if kosul(x)]
                ici = ([urun_karti(x, raf) for x in grup] or
                       [ft.Container(content=yazi('Bu rafta ürün yok.', 13, renk=SOLUK), col={'xs': 12})])
                raflar.controls.append(ft.Container(
                    content=ft.Column([ft.Row([yazi(baslik, 15, kalin=True, renk=b_renk), yazi(aciklama, 12, renk=gun_renk),
                                               yazi(f'{len(grup)} ürün' if grup else '', 12, renk=gun_renk)], spacing=8,
                                              vertical_alignment=ft.CrossAxisAlignment.CENTER),
                                       ft.ResponsiveRow(ici, spacing=8, run_spacing=8)], spacing=8),
                    bgcolor=bg, padding=ft.Padding.only(left=10, top=10, right=10, bottom=12),
                    border_radius=ft.BorderRadius.only(top_left=14, top_right=14, bottom_left=6, bottom_right=6),
                    border=ft.Border.only(bottom=ft.BorderSide(6, kenar))))
            S['onceki_idler'] = {x['id'] for x in u}

        liste = v.get('hareketler', [])
        hareketler.visible = bool(takip.value and liste)
        hareketler.controls.clear()
        if hareketler.visible:
            son = [h for h in liste if h['son']]
            gir = [h for h in son if h['olay'] == 'eklendi']
            cik = [h for h in son if h['olay'] == 'cikarildi']
            tz = [h for h in son if h['olay'] not in ('eklendi', 'cikarildi')]
            hareketler.controls.append(ft.ResponsiveRow([
                ft.Container(hareket_bolum('Bu fotoğrafta girenler', gir, 'Önceki fotoğrafa göre yeni ürün yok.', True), col={'xs': 12, 'lg': 6}),
                ft.Container(hareket_bolum('Bu fotoğrafta çıkanlar', cik, 'Önceki fotoğrafa göre eksilen ürün yok.', True), col={'xs': 12, 'lg': 6})]))
            if tz:
                hareketler.controls.append(hareket_bolum('Tazelik değişimleri', tz, '', False))
            hareketler.controls.append(ft.ExpansionTile(title=yazi(f'Tüm geçmiş ({len(liste)} hareket)', 14, kalin=True),
                                                        controls=[hareket_satir(h, False) for h in liste]))
        page.update()

    def yeni_uyari(yeniler):
        for b in yeniler:
            if b['no'] in S['gosterilen']:
                continue
            S['gosterilen'].add(b['no'])
            page.show_dialog(ft.SnackBar(
                content=ft.Row([ft.Container(content=ft.Icon(ft.Icons.NOTIFICATIONS, color='#3A2A05', size=18), width=34, height=34,
                                             border_radius=34, bgcolor=MAGNET, alignment=ft.Alignment.CENTER),
                                yazi(b['emoji'], 22),
                                ft.Column([yazi(b['ad'], 14, kalin=True, renk=EKRAN_YAZI),
                                           yazi(b['mesaj'], 12, renk='#D6ECF7')], spacing=0)], spacing=10),
                bgcolor=EKRAN, duration=4000, behavior=ft.SnackBarBehavior.FLOATING, width=380,
                action='Gör', on_action=lambda e: page.run_task(sayfa_ac, 'bildirim')))
            break                     # aynı anda bir uyarı; kalanlar rozette ve bildirim sayfasında

    # ---------------------------------------------------------------------------
    # İşlemler (arayuz13_flet2 ile aynı akış)
    # ---------------------------------------------------------------------------
    def mesgul(evet):
        S['mesgul'] = evet
        for b in [sec_btn, ileri_btn, bugun_btn, bosalt_btn] + [k for k in kucukler.controls]:
            b.disabled = evet
        takip.disabled = evet
        kaynak.disabled = evet
        page.update()

    async def tara(form):
        if S['mesgul']:
            return
        mesgul(True)
        durum_kutu.visible = True
        durum.value, durum.color = 'Fotoğraf inceleniyor, ürünler ve tazelikleri kontrol ediliyor...', SOLUK
        page.update()
        try:
            if takip.value:
                form['takip'] = '1'
            form['kaynak'] = kaynak.value or 'yerel'
            v = await istek('/api/tara', 'POST', form=form)
            tz = len([t for t in v['tespitler'] if t['tazelik']])
            durum.value = (f"{len(v['tespitler'])} ürün bulundu" + (f' · {tz} tanesinin tazeliği kontrol edildi' if tz else '')
                           if v['tespitler'] else 'Bu fotoğrafta tanınan bir ürün bulunamadı.') \
                          + (' · ' + v['uyari'] if v.get('uyari') else '')
            durum.color = '#1E4A30'
            sonuc_resim.src = base64.b64decode(v['gorsel'].split(',', 1)[1])
            resim_cerceve.visible = True
            renk = {'taze': ('#1E4A30', '#E3F1E8', '#A9D1B7'), 'orta': ('#5F4A12', '#F6E7B8', '#E3D2A4'),
                    'curuk': (BEYAZ, '#C23A27', '#C23A27'), 'belirsiz': ('#5F4A12', '#F6E7B8', '#E3D2A4')}
            bulunan.controls = []
            for t in v['tespitler']:
                r, z, k = renk.get(t['tazelik_kod'], (MUREKKEP, BEYAZ, '#CBD7DE'))
                bulunan.controls.append(ft.Container(
                    content=yazi(f"{t['emoji']} {t['ad']}" + (f" · {t['tazelik'].lower()}" if t['tazelik'] else ''), 12, renk=r),
                    padding=ft.Padding.symmetric(horizontal=10, vertical=4), border_radius=999,
                    border=ft.Border.all(1, k), bgcolor=z))
            ciz(v)
        except Exception as e:
            durum.value, durum.color = str(e), '#A3301F'
        finally:
            mesgul(False)

    async def foto_sec(e):
        # with_data=True: telefondan seçilen fotoğrafın içeriği gönderilir (yolu telefonda kalır)
        dosyalar = await secici.pick_files(dialog_title='Buzdolabı fotoğrafı seç',
                                           file_type=ft.FilePickerFileType.IMAGE, with_data=True)
        if not dosyalar:
            return
        d = dosyalar[0]
        veri = d.bytes
        if not veri and d.path and os.path.exists(d.path):
            with open(d.path, 'rb') as f:
                veri = f.read()
        if not veri:
            durum_kutu.visible = True
            durum.value, durum.color = 'Fotoğraf okunamadı, başka bir fotoğraf dene.', '#A3301F'
            page.update(); return
        ad = d.name or os.path.basename(d.path or 'telefon.jpg')
        await tara({'foto': (io.BytesIO(veri), ad)})

    async def ornek_tara(ad):
        await tara({'ornek': ad})

    def tarama_temizle():
        resim_cerceve.visible = False; bulunan.controls.clear(); durum.value = ''; durum_kutu.visible = False

    async def zaman(govde):
        ciz(await istek('/api/zaman', 'POST', json=govde))
        if S['sayfa'] in ('tarif', 'saklama'):
            await oneri_yukle()

    async def takip_degisti(e):
        ciz(await istek('/api/bosalt', 'POST'))          # mod değişince temiz başla (web ile aynı)
        tarama_temizle()
        page.update()

    async def bosalt(e):
        async def evet(_):
            page.pop_dialog()
            tarama_temizle()
            ciz(await istek('/api/bosalt', 'POST'))
        page.show_dialog(ft.AlertDialog(title=yazi('Liste silinsin mi?', 18), content=yazi('Buzdolabı listesi ve bildirimler tamamen silinir.', 14),
                                        actions=[ft.TextButton('Vazgeç', on_click=lambda _: page.pop_dialog()),
                                                 ft.Button('Sil', on_click=evet, style=ft.ButtonStyle(bgcolor=KIRMIZI, color=BEYAZ))]))

    # --- Tarifler ---------------------------------------------------------------
    def malzeme(m, var, istege):
        if var:
            return ft.Container(content=yazi(m + (' (isteğe bağlı)' if istege else ''), 12, kalin=not istege, renk='#1E4A30'),
                                bgcolor='#E3F1E8' if not istege else None, border_radius=999,
                                border=ft.Border.all(1, '#9CCBAE') if istege else None,
                                padding=ft.Padding.symmetric(horizontal=9, vertical=3))
        return ft.Container(content=yazi(m + (' (isteğe bağlı)' if istege else ' (eksik)'), 12,
                                         renk=SOLUK if istege else '#A3301F'),
                            border_radius=999, border=ft.Border.all(1, '#CBD7DE' if istege else '#E9B9AF'),
                            padding=ft.Padding.symmetric(horizontal=9, vertical=3))

    def yemek_karti(y):
        rozet_y = hap('Hazır' if y['hazir'] else '1 malzeme eksik', '#1E4A30' if y['hazir'] else '#7A5A0E',
                      '#E3F1E8' if y['hazir'] else '#F6E7B8', boy=11)
        ic = [ft.Row([ft.Container(content=yazi(y['emoji'], 26), width=44, height=44, border_radius=12,
                                   bgcolor='#EEF4F7', alignment=ft.Alignment.CENTER),
                      ft.Column([yazi(y['ad'], 16, kalin=True), yazi(f"Yaklaşık {y['sure']} dakika", 12, renk=SOLUK)],
                                spacing=0, expand=True), rozet_y], vertical_alignment=ft.CrossAxisAlignment.CENTER)]
        if y['acil']:
            ic.append(ft.Container(content=yazi('Tüketilmesi yaklaşanı kullanır: ' + ', '.join(y['acil']), 12, kalin=True, renk='#A3301F'),
                                   bgcolor='#FBEDEA', border_radius=8, padding=ft.Padding.symmetric(horizontal=8, vertical=4)))
        ic.append(ft.Row([malzeme(m, True, False) for m in y['var']] + [malzeme(m, False, False) for m in y['eksik']] +
                         [malzeme(m, True, True) for m in y['istege_var']] + [malzeme(m, False, True) for m in y['istege_yok']],
                         wrap=True, spacing=6, run_spacing=6))
        ic.append(ft.ExpansionTile(title=yazi('Yapılışı', 13, kalin=True),
                                   controls=[ft.Container(content=ft.Column([yazi(f'{i}. {a}', 13) for i, a in enumerate(y['adimlar'], 1)],
                                                                            spacing=4),
                                                          bgcolor='#F4F8FA', border_radius=12, padding=10)]))
        return ft.Container(content=ft.Column(ic, spacing=8), bgcolor=BEYAZ, border_radius=18, padding=12,
                            border=ft.Border.all(1.5, '#9CCBAE' if y['hazir'] else '#D5E0E6'),
                            shadow=ft.BoxShadow(blur_radius=0, offset=ft.Offset(0, 3), color='#D6E8DC' if y['hazir'] else '#E6EEF2'),
                            col={'xs': 12, 'md': 6, 'xl': 4})

    # --- Saklama ----------------------------------------------------------------
    BOLGE = [('İÇ RAFLAR', '#4D6876', '#F2F7FA'), ('EN ALT RAF', '#8A3A2C', '#FBEDEA'),
             ('SEBZELİK', '#2B6340', '#E8F3EC'), ('DIŞARIDA', '#7A5A0E', '#FBF6E8')]

    def bolge(yer):
        y = yer.lower()
        if 'sebzelik' in y:
            return 'SEBZELİK'
        if 'en alt' in y:
            return 'EN ALT RAF'
        if y.startswith('buzdolabı'):
            return 'İÇ RAFLAR'
        return 'DIŞARIDA'

    def saklama_karti(r):
        ust_satir = [yazi(r['emoji'], 22), yazi(r['ad'], 15, kalin=True, expand=True)]
        if r['icerde']:
            ust_satir.append(yazi('Çürük / süresi dolmuş' if r['atilmali'] else gun_yazi(r['kalan']) + ' kaldı', 12, kalin=True,
                                  renk='#A3301F' if r['atilmali'] or r['kalan'] <= 2 else '#7A5D17'))
        return ft.Container(content=ft.Column([
            ft.Row(ust_satir, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            yazi(f"{r['yer']} · {r['sure']}", 12, renk=SOLUK),
            yazi(r['ipucu'], 13)], spacing=4),
            bgcolor=BEYAZ, border_radius=16, padding=12,
            border=ft.Border.all(1, '#E4C3BC' if r['atilmali'] else '#DCE5EA'),
            col={'xs': 12, 'md': 6, 'xl': 4})

    async def oneri_yukle():
        v = await istek('/api/oneriler')
        # tarifler
        atilacak.controls = ([ft.Container(content=yazi('Çürük görünen veya süresi dolan ürünler önerilere dahil edilmedi: '
                                                        + ', '.join(v['atilacak']) + '.', 13, renk='#A3301F'),
                                           bgcolor='#FBEDEA', border_radius=12, padding=10, border=ft.Border.all(1, '#E9B9AF'))]
                             if v['atilacak'] else [])
        if not v['urun_sayisi']:
            yemekler.controls = [ft.Container(content=bos_kutu('🍽️', 'Henüz dolapta ürün yok. Önce Dolabım sayfasından bir fotoğraf tara.'), col={'xs': 12})]
            yemek_sayac.visible = False
        elif not v['yemekler']:
            yemekler.controls = [ft.Container(content=bos_kutu('🤔', 'Dolaptaki ürünlerle eşleşen bir tarif bulunamadı.'), col={'xs': 12})]
            yemek_sayac.visible = False
        else:
            yemekler.controls = [yemek_karti(y) for y in v['yemekler']]
            hazir = len([y for y in v['yemekler'] if y['hazir']])
            eksik = len(v['yemekler']) - hazir
            yemek_sayac.content = hap(f'{hazir} tarif hazır' + (f' · {eksik} tanesinde 1 malzeme eksik' if eksik else ' · eksik malzeme yok'),
                                      '#2B6340', '#E8F3EC', boy=13)
            yemek_sayac.visible = True
        # saklama: şema + kartlar
        icerde = [r for r in v['rehber'] if r['icerde']]
        diger = [r for r in v['rehber'] if not r['icerde']]
        gruplar = {}
        for r in icerde:
            gruplar.setdefault(bolge(r['yer']), []).append(r['ad'])
        sema.controls = [ft.Container(content=ft.Column([yazi(ad, 11, kalin=True, renk=renk), yazi(', '.join(gruplar[ad]), 13, kalin=True)], spacing=2),
                                      bgcolor=zemin, border_radius=14, padding=10,
                                      border=ft.Border.all(2, EKRAN) if ad != 'DIŞARIDA' else ft.Border.all(2, '#C2A35A'),
                                      col={'xs': 6, 'md': 3})
                         for ad, renk, zemin in BOLGE if gruplar.get(ad)]
        if not icerde:
            sema.controls = [ft.Container(content=bos_kutu('🧊', 'Dolapta ürün yok. Tarama yapınca nereye konacakları burada görünür.'), col={'xs': 12})]
        icerde_baslik.visible = bool(icerde)
        saklama_icerde.controls = [saklama_karti(r) for r in icerde]
        saklama_diger.controls = [saklama_karti(r) for r in diger]
        genel.controls = [ft.Row([ft.Icon(ft.Icons.AC_UNIT, color=EKRAN_YAZI, size=16), yazi(g, 13, renk='#D6ECF7', expand=True)], spacing=8)
                          for g in v['genel']]
        rehber_tum.title = yazi(('Diğer ürünler için saklama rehberi' if icerde else 'Tüm ürünler için saklama rehberi')
                                + f' ({len(diger)})', 14, kalin=True)
        page.update()

    # --- Bildirimler --------------------------------------------------------------
    def bildirim_karti(b):
        curuk = b['neden'] == 'curuk'
        yeni = not b['okundu']
        mesaj = b['mesaj'] + ('' if b['dolapta'] else ' (artık dolapta değil)')
        return ft.Container(
            content=ft.Row([yazi(b['emoji'], 28),
                            ft.Column([yazi(f"{b['ad']} {'bozulmuş görünüyor' if curuk else 'hemen tüketilmeli'}", 15, kalin=True),
                                       yazi(mesaj, 13, renk='#A3301F' if curuk else SOLUK),
                                       yazi(b['zaman'], 11, renk='#6B7F88')], spacing=2, expand=True)],
                           vertical_alignment=ft.CrossAxisAlignment.START),
            padding=12, border_radius=16, opacity=1 if b['dolapta'] else 0.6,
            bgcolor='#FCEFEC' if yeni else BEYAZ, border=ft.Border.all(1, '#E9B9AF' if yeni else '#DCE5EA'))

    async def bildirim_yukle():
        v = await istek('/api/bildirimler')
        liste = v['bildirimler']
        yeniler = [b for b in liste if not b['okundu']]
        eskiler = [b for b in liste if b['okundu']]
        ic = []
        if yeniler:
            ic.append(ft.Row([yazi('Yeni', 15, kalin=True), hap(str(len(yeniler)), BEYAZ, KIRMIZI, boy=12)], spacing=8))
            ic += [bildirim_karti(b) for b in yeniler]
        if eskiler:
            ic.append(yazi('Önceki', 15, kalin=True, renk=SOLUK))
            ic += [bildirim_karti(b) for b in eskiler]
        bildirim_liste.controls = ic or [bos_kutu('🔔', 'Henüz bildirim yok. Bir ürün hemen tüketilmesi gereken duruma gelince burada görünür.')]
        if v['okunmamis']:
            await istek('/api/bildirimler/okundu', 'POST')
        S['okunmamis'] = 0
        sekme_stil()
        page.update()

    async def sayfa_ac(ad):
        S['sayfa'] = ad
        for k, c in SAYFALAR.items():
            c.visible = k == ad
        sekme_stil()
        page.update()
        if ad in ('tarif', 'saklama'):
            await oneri_yukle()
        elif ad == 'bildirim':
            await bildirim_yukle()

    # --- olaylar ----------------------------------------------------------------
    sec_btn.on_click = foto_sec
    ileri_btn.on_click = lambda e: page.run_task(zaman, {'gun': 1})
    bugun_btn.on_click = lambda e: page.run_task(zaman, {'sifirla': True})
    takip.on_change = takip_degisti
    bosalt_btn.on_click = bosalt

    # SafeArea: telefonda saat / çentik / ev çubuğu arayüzün üstüne binmesin
    page.add(ft.SafeArea(content=ft.Stack([kapak, kulp])))

    v = await istek('/api/durum')                     # arayuz13 gibi: liste boş başlar
    ornekler = v.get('ornekler', [])
    if ornekler:
        ORN = _ARKA['A'].ORNEKLER
        resimler = await arka(lambda: [(o, _kucuk_resim(os.path.join(ORN, o))) for o in ornekler])
        for o, r in resimler:
            if r:
                kucukler.controls.append(ft.Container(content=ft.Image(src=r, width=54, height=54, fit=ft.BoxFit.COVER, border_radius=10),
                                                      tooltip=o, border_radius=10, ink=True, border=ft.Border.all(2, EKRAN),
                                                      on_click=lambda e, ad=o: page.run_task(ornek_tara, ad)))
        ornek_kutu.visible = True
    ciz(v)
    await sayfa_ac('buzdolabi')


if __name__ == '__main__':
    ft.run(main)
