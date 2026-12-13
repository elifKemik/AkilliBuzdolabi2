"""
Akıllı Buzdolabı - 1. + 2. + 3. aşamanın birleşimi
===================================================
Fotoğraf -> YOLO (nesne tespiti) -> kırpım -> tazelik (v3 DINOv2 + Elif EfficientNet) -> SQLite (kalan gün)

Gerekli dosyalar (aynı klasörde):
    best_v7.pt                          <- YOLO v7 (26 sınıf)
    tazelik_v3_dinov2.onnx              <- tazelik modeli v3 (DINOv2)
    tazelik_elif_efficientnet_b0.onnx   <- tazelik modeli (Elif, EfficientNet-B0)

Tazelik kararı (iki modelin birlikte kullanımı, bkz. yerel_tazelik):
    domates             : v3 karar verir; Elif çürük görürse çürüğe yükseltilir
    muz, salatalık,
    patlıcan            : Elif karar verir; v3 ile birlikte çürük görülürse çürüğe yükseltilir
    çilek, biber, limon : sadece v3          elma: sadece Elif
Hiçbir model başka bir modelin kararını "daha taze" yönüne çeviremez.
    raf_omru.py                    <- 3. aşama (veritabanı)

Kurulum:  pip install ultralytics onnxruntime
Kullanım: python birlestir_hepsi.py foto1.jpg foto2.jpg ...
"""

import sys, os, json, time, base64, urllib.request, urllib.error
import numpy as np
import cv2
import onnxruntime as ort
from ultralytics import YOLO
from raf_omru import veritabani_olustur, tarama_isle, envanter_raporu, TAZELIK

YOLO_YOLU    = 'best_v7.pt'
# Ana (karar veren) model ürüne göre seçilir. Seçim iki etiketli kırpım kümesindeki ölçüme göre yapıldı
# (176 taze, 33 bozuk; Ayşen'in ve arkadaşının kümeleri birlikte).
V3, ELIF = 'tazelik_v3_dinov2.onnx', 'tazelik_elif_efficientnet_b0.onnx'
TAZELIK_MODELLERI = {
    'tomato': V3, 'stawberry': V3, 'capsicum': V3, 'lemon': V3,
    'banana': ELIF, 'cucumber': ELIF, 'brinjal': ELIF, 'apple': ELIF,
    'diger': ELIF,                       # yedek; yukarıda olmayan ürünler yerel modele gönderilmez
}
# İkinci görüş: ana model taze/orta/belirsiz dese bile, ikinci model(ler) çürük görürse karar çürüğe yükseltilir.
#   domates            : Elif'in çürük olasılığı >= 0.60, ya da kareye tamamlanmış kırpımda >= 0.65
#   muz/salatalık/patl.: (Elif çürük + v3 çürük) / 2 >= 0.60       (arkadaşın v4 yöntemi)
DOMATES_ELIF_ESIK      = 0.60
DOMATES_ELIF_KARE_ESIK = 0.65
ELIF_V3_ORT_ESIK       = 0.60
ELIF_URUNLERI          = {'banana', 'cucumber', 'brinjal'}   # arkadaşın yöntemiyle karar verilenler
ELIF_CURUK_ESIK        = 0.65    # bu ürünlerde Elif "çürük" der ama daha az eminse sonuç belirsiz
# Eğittiğimiz modellerin taze ürünlere sık sık yanlış "çürük" dediği ürünler. Bunlara sadece
# "yapay zekâ kontrolü" ya da "sadece yapay zekâ" modunda Ollama bakar; "Eğittiğimiz model" modunda etiket verilmez.
SADECE_YAPAY_ZEKA = {'carrot', 'potato', 'mushroom', 'cabbage', 'blue berry', 'sweet potato'}
YOLO_GUVEN   = 0.40          # bunun altındaki tespitler yok sayılır
MIN_KIRPIM   = 32            # bundan küçük kırpımlarda tazelik tahmini güvenilmez
# Tazelik kararını kim versin?
#   'yerel'    : eğittiğimiz ONNX modeller (internetsiz, hızlı)
#   'ollama'   : sadece Ollama'daki görsel dil modeli (ürün başına birkaç saniye)
#   'birlikte' : yerel model karar verir. Yerel model "orta" ya da "çürük" dediyse Ollama'ya sorulmaz.
#                "taze" dediyse ya da emin değilse Ollama'ya sorulur; Ollama "çürük" derse sonuç çürük olur.
# Arayüzdeki seçim bunu ezer. Ollama'ya ulaşılamazsa otomatik olarak yerel modele dönülür.
TAZELIK_KAYNAGI = os.environ.get('TAZELIK_KAYNAGI', 'yerel')
OLLAMA_URL      = os.environ.get('OLLAMA_URL', 'http://localhost:11434')
OLLAMA_MODEL    = os.environ.get('OLLAMA_MODEL', 'qwen3-vl:2b-instruct-q4_K_M')   # 4 GB ekran kartına tam sığar; eski: 'qwen2.5vl:3b'
OLLAMA_SURE     = 120          # saniye; ilk istekte model belleğe yüklendiği için uzun tutuldu
OLLAMA_CURUK_ESIK = 0.60       # 'birlikte' modunda Ollama'nın "çürük" kararının dikkate alınması için en az güven
OLLAMA_BOYUT    = 384          # kırpımın en uzun kenarı bu boyuta küçültülür (büyük görüntü = çok daha yavaş)
OLLAMA_SECENEK  = {'temperature': 0, 'num_ctx': 2048, 'num_predict': 256}  # küçük bellek; JSON yarıda kesilmesin
TAZELIK_ESIK = 0.60          # v3 bundan az eminse tazelik söylenmez
CURUK_ESIK   = 0.80          # v3'ün "çürük" demesi için daha emin olmalı

# Tazelik modelinin çıktı sırası (checkpoint'teki 'siniflar' alanı)
TAZELIK_SINIFLARI = ['taze', 'orta', 'curuk']

# ÖN İŞLEME - arkadaşınızın eğitim kodundakiyle AYNI olmalı.
# Varsayım: 224x224'e yeniden boyutlandırma + ImageNet ortalama/std (timm varsayılanı).
# Eğitimde farklı bir şey kullandıysa (ör. 256'ya boyutlandırıp ortadan 224 kırpma)
# sadece bu fonksiyonu değiştirin.
ORTALAMA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD      = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def on_isle(kirpim_bgr):
    rgb = cv2.cvtColor(kirpim_bgr, cv2.COLOR_BGR2RGB)
    # Küçültürken INTER_AREA, büyütürken INTER_LINEAR. Buzdolabı kırpımları çoğu zaman 224'ten küçük;
    # INTER_AREA ile büyütmek görüntüyü pikselli yapıyor ve modeli şaşırtıyordu.
    yontem = cv2.INTER_AREA if min(rgb.shape[:2]) >= 224 else cv2.INTER_LINEAR
    rgb = cv2.resize(rgb, (224, 224), interpolation=yontem)
    x = (rgb.astype(np.float32) / 255.0 - ORTALAMA) / STD
    return x.transpose(2, 0, 1)[None]          # (1, 3, 224, 224)


def on_isle_gerdirme(kirpim_bgr):
    """Arkadaşın yöntemi: kırpım her zaman INTER_AREA ile 224x224'e gerilir.
    Elif'in modeli ve eşikleri bu ön işlemeyle ölçüldüğü için onun ürünlerinde aynen korunuyor."""
    rgb = cv2.resize(cv2.cvtColor(kirpim_bgr, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
    return ((rgb.astype(np.float32) / 255.0 - ORTALAMA) / STD).transpose(2, 0, 1)[None]


DOLGU_BGR = tuple(int(round(v * 255)) for v in ORTALAMA[::-1])   # ortalama renk (104, 116, 124)

def on_isle_kare(kirpim_bgr):
    """Kırpımı oranını bozmadan ortalama renkle kareye tamamlar, sonra gerdirir (domates için)."""
    h, w = kirpim_bgr.shape[:2]; m = max(h, w)
    ust, sol = (m - h) // 2, (m - w) // 2
    kare = cv2.copyMakeBorder(kirpim_bgr, ust, m - h - ust, sol, m - w - sol, cv2.BORDER_CONSTANT, value=DOLGU_BGR)
    return on_isle_gerdirme(kare)


def _olas(oturum, x):
    logit = oturum.run(None, {oturum.get_inputs()[0].name: x})[0][0]
    p = np.exp(logit - logit.max()); return p / p.sum()


def yerel_tazelik(oturumlar, kirpim_bgr, urun):
    """Eğittiğimiz modellerle tazelik kararı. ('taze' | 'orta' | 'curuk' | None, güven) döndürür.
    None = model yeterince emin değil (belirsiz)."""
    v3 = next(o for u, o in oturumlar.items() if TAZELIK_MODELLERI.get(u) == V3)
    elif_ = next(o for u, o in oturumlar.items() if TAZELIK_MODELLERI.get(u) == ELIF)

    if urun in ELIF_URUNLERI:
        # Arkadaşın yöntemi: Elif karar verir; v3 ile birlikte çürüğe yükseltebilir
        p = _olas(elif_, on_isle_gerdirme(kirpim_bgr)); i = int(p.argmax())
        karar, guven = TAZELIK_SINIFLARI[i], float(p[i])
        if karar == 'curuk' and guven < ELIF_CURUK_ESIK:
            karar = None
        if karar != 'curuk':
            p_ort = (p[2] + _olas(v3, on_isle_gerdirme(kirpim_bgr))[2]) / 2
            if p_ort >= ELIF_V3_ORT_ESIK:
                return 'curuk', float(p_ort)
        return karar, guven

    # Diğerleri: ürünün ana modeli + bizim eşikler
    p = tazelik_olasilik(oturumlar, kirpim_bgr, urun); i = int(p.argmax())
    karar, guven = TAZELIK_SINIFLARI[i], float(p[i])
    esik = CURUK_ESIK if karar == 'curuk' else TAZELIK_ESIK
    if guven < esik:
        karar = None
    if urun == 'tomato' and karar != 'curuk':
        # Domates: Elif'in iki bakışından biri çürük görürse çürüğe yükselt
        pe = _olas(elif_, on_isle(kirpim_bgr))[2]
        pk = _olas(elif_, on_isle_kare(kirpim_bgr))[2]
        if pe >= DOMATES_ELIF_ESIK or pk >= DOMATES_ELIF_KARE_ESIK:
            return 'curuk', float(max(pe, pk))
    return karar, guven


def tazelik_oturumlari():
    """TAZELIK_MODELLERI'ndeki modelleri yükler. Aynı dosya iki ürüne atanmışsa bir kez yüklenir."""
    yuklu = {}
    return {urun: yuklu.setdefault(yol, ort.InferenceSession(yol, providers=['CPUExecutionProvider']))
            for urun, yol in TAZELIK_MODELLERI.items()}


def tazelik_olasilik(oturumlar, kirpim_bgr, urun):
    """Ürüne göre modeli seçer, [p_taze, p_orta, p_curuk] döndürür.
    Tek girişli modeller (v1, v3, Elif): sadece görüntü.
    İki girişli model (v4): görüntü + ürün numarası (ürün sırası modelin içinde yazılı)."""
    model = oturumlar.get(urun, oturumlar['diger'])
    girisler = model.get_inputs()
    x = on_isle(kirpim_bgr)
    if len(girisler) == 2:
        sira = model.get_modelmeta().custom_metadata_map.get('urunler', '').split(',')
        u = {'brinjal': 'eggplant'}.get(urun, urun)          # YOLO'da patlıcan = brinjal
        no = sira.index(u) if u in sira else len(sira)        # listede yoksa 'diğer' katmanı
        giris = {'goruntu': x, 'urun': np.array([no], dtype=np.int64)}
    else:
        giris = {girisler[0].name: x}
    logit = model.run(None, giris)[0][0]
    olas = np.exp(logit - logit.max())
    return olas / olas.sum()


URUN_EN   = {'brinjal': 'eggplant', 'stawberry': 'strawberry', 'capsicum': 'bell pepper', 'blue berry': 'blueberries'}
OLLAMA_TR = {'fresh': 'taze', 'medium': 'orta', 'rotten': 'curuk'}
OLLAMA_SEMA = {
    'type': 'object',
    'properties': {
        'freshness':  {'type': 'string', 'enum': ['fresh', 'medium', 'rotten']},
        'confidence': {'type': 'number'},
        'reason':     {'type': 'string'},
    },
    'required': ['freshness', 'confidence', 'reason'],
}


def _json_cikar(metin):
    """Metnin içindeki ilk {...} JSON nesnesini bulur. Model JSON'un etrafına yazı eklese de çalışır."""
    if not metin:
        return None
    try:
        return json.loads(metin)
    except ValueError:
        pass
    bas = metin.find('{')
    while bas != -1:
        derinlik = 0
        for i in range(bas, len(metin)):
            derinlik += {'{': 1, '}': -1}.get(metin[i], 0)
            if derinlik == 0:
                try:
                    d = json.loads(metin[bas:i + 1])
                    if isinstance(d, dict) and 'freshness' in d:
                        return d
                except ValueError:
                    pass
                break
        bas = metin.find('{', bas + 1)
    return None


def _ollama_gonder(govde):
    istek = urllib.request.Request(f'{OLLAMA_URL}/api/generate', data=json.dumps(govde).encode(),
                                   headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(istek, timeout=OLLAMA_SURE) as yanit:
        return json.loads(yanit.read())


def ollama_tazelik(kirpim_bgr, urun):
    """Kırpımı Ollama'daki görsel dil modeline sorar. (tazelik, güven, neden) döndürür.
    Ulaşılamazsa ya da cevap bozuksa hata fırlatır; çağıran taraf yerel modele döner."""
    h, w = kirpim_bgr.shape[:2]
    if max(h, w) > OLLAMA_BOYUT:
        k = OLLAMA_BOYUT / max(h, w)
        kirpim_bgr = cv2.resize(kirpim_bgr, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode('.jpg', kirpim_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    istem = (f"This is a cropped photo of a {URUN_EN.get(urun, urun)} taken inside a home refrigerator. "
             "Judge only its freshness from what you can see.\n"
             "fresh: looks good to eat, firm, normal color.\n"
             "medium: starting to age: wrinkles, soft-looking spots, some brown or dark patches, still edible.\n"
             "rotten: mold, decay, leaking, large dark or mushy areas; should be thrown away.\n"
             "Give confidence between 0 and 1 and a reason of at most 8 words. Answer in JSON.")
    govde = {'model': OLLAMA_MODEL, 'prompt': istem, 'images': [base64.b64encode(jpg.tobytes()).decode()],
             'format': OLLAMA_SEMA, 'stream': False, 'options': OLLAMA_SECENEK, 'keep_alive': '15m',
             'think': False}            # "düşünen" modellerde (ör. qwen3-vl) uzun iç akıl yürütmeyi kapatır
    bas = time.time()
    try:
        yanit = _ollama_gonder(govde)
    except urllib.error.HTTPError:      # model 'think' ayarını tanımıyorsa onsuz tekrar dene
        govde.pop('think'); yanit = _ollama_gonder(govde)
    cevap = _json_cikar(yanit.get('response', '')) or _json_cikar(yanit.get('thinking', ''))
    if cevap is None:
        raise ValueError(f"Ollama cevabı okunamadı. response={yanit.get('response', '')[:200]!r} "
                         f"thinking={yanit.get('thinking', '')[:200]!r} done_reason={yanit.get('done_reason')!r}")
    print(f'      (Ollama {time.time() - bas:.1f} sn, görüntü {kirpim_bgr.shape[1]}x{kirpim_bgr.shape[0]})')
    guven = float(cevap['confidence'])
    if guven > 1: guven /= 100                     # bazen yüzde olarak veriyor
    return OLLAMA_TR[cevap['freshness']], max(0.0, min(1.0, guven)), cevap.get('reason', '')


class Sistem:
    def __init__(self, db_yolu='buzdolabi.db'):
        self.yolo = YOLO(YOLO_YOLU)
        self.tazelik = tazelik_oturumlari()
        self.db = veritabani_olustur(db_yolu)
        self.uyari = None              # son taramada yerel modele dönüldüyse nedeni
        self.kaynak_dustu = False      # bu taramada Ollama'ya ulaşılamadıysa True
        print('YOLO sınıf sayısı:', len(self.yolo.names))

    def tazelik_tahmin(self, kirpim_bgr, urun='diger'):
        """Sadece eğittiğimiz modellerle karar: ('taze'|'orta'|'curuk'|'belirsiz', güven)."""
        karar, guven = yerel_tazelik(self.tazelik, kirpim_bgr, urun)
        return (karar or 'belirsiz'), guven

    @staticmethod
    def tazelige_bakilir(urun, kaynak='yerel'):
        """Bu ürünün tazeliğine bu modda bakılır mı?"""
        yerel_var = urun in TAZELIK_MODELLERI and urun != 'diger'
        return yerel_var or (urun in SADECE_YAPAY_ZEKA and kaynak != 'yerel')

    def tazelik_karari(self, kirpim_bgr, urun, kaynak='yerel'):
        """Tek bir kırpım için tazelik kararı. (karar, güven, neden) döndürür.
        karar: 'taze' / 'orta' / 'curuk' / 'belirsiz' (bakıldı ama emin değil) / None (bu üründe bakılmıyor)
        kaynak: 'yerel' | 'birlikte' | 'ollama'. Ollama'ya ulaşılamazsa yerel modele dönülür ve
        self.uyari doldurulur; aynı taramanın kalanı da yerel modelle yapılır (self.kaynak_dustu)."""
        if self.kaynak_dustu:
            kaynak = 'yerel'
        if not self.tazelige_bakilir(urun, kaynak) or min(kirpim_bgr.shape[:2]) < MIN_KIRPIM:
            return None, None, ''
        yerel_var = urun in TAZELIK_MODELLERI and urun != 'diger'
        tz, guven, neden = None, None, ''
        if kaynak == 'ollama' or not yerel_var:                      # kararı Ollama verir
            try:
                tz, guven, neden = ollama_tazelik(kirpim_bgr, urun)
                if guven < (CURUK_ESIK if tz == 'curuk' else TAZELIK_ESIK):
                    print(f'   {urun:12s} yapay zekâ emin değil ({tz} {guven:.2f})')
                    tz = 'belirsiz'
                return tz, guven, neden
            except Exception as e:
                self._ollama_hatasi(e)
                if not yerel_var:
                    return None, None, ''
        tz, guven = yerel_tazelik(self.tazelik, kirpim_bgr, urun)    # kararı eğittiğimiz modeller verir
        if tz is None:
            tz = 'belirsiz'
        # Birlikte: yerel model orta/çürük dediyse karar onun. Taze ya da emin değilse Ollama'ya da sor.
        if kaynak == 'birlikte' and not self.kaynak_dustu and tz in ('taze', 'belirsiz'):
            try:
                o_tz, o_guven, o_neden = ollama_tazelik(kirpim_bgr, urun)
                print(f'   {urun:12s} yapay zekâ kontrolü: {o_tz} ({o_guven:.2f}) [{o_neden}]')
                if o_tz == 'curuk' and o_guven >= OLLAMA_CURUK_ESIK:
                    tz, guven, neden = 'curuk', o_guven, 'Yapay zekâ: ' + o_neden
            except Exception as e:
                self._ollama_hatasi(e)
        return tz, guven, neden

    def tarama_basla(self):
        """Her fotoğraftan önce çağrılır: uyarıyı ve 'Ollama'ya ulaşılamadı' durumunu sıfırlar."""
        self.uyari, self.kaynak_dustu = None, False

    def _ollama_hatasi(self, e):
        neden = 'ulaşılamadı' if isinstance(e, (urllib.error.URLError, TimeoutError, ConnectionError)) else 'cevabı okunamadı'
        self.uyari = f'Ollama {neden} ({type(e).__name__}), eğittiğimiz model kullanıldı.'
        self.kaynak_dustu = True
        print('   [!]', self.uyari, '|', e)

    def tara(self, foto_yolu, simdi=None, kaynak=None):
        kaynak = kaynak or TAZELIK_KAYNAGI
        self.tarama_basla()
        sonuc = self.yolo(foto_yolu, conf=YOLO_GUVEN, verbose=False)[0]
        goruntu = sonuc.orig_img                   # ORİJİNAL çözünürlük (640'a sıkıştırılmış değil)
        H, W = goruntu.shape[:2]
        tespitler = []
        for kutu in sonuc.boxes:
            ad = sonuc.names[int(kutu.cls)]        # numara değil İSİM -> v7'de güvenli
            x1, y1, x2, y2 = map(float, kutu.xyxy[0])
            kirpim = goruntu[max(0, int(y1)):min(H, int(y2)), max(0, int(x1)):min(W, int(x2))]
            tz, tz_guven, neden = self.tazelik_karari(kirpim, ad, kaynak)
            tespitler.append({'sinif': ad, 'kutu': (x1, y1, x2, y2), 'tazelik': tz, 'neden': neden})
            ek = (f'  -> {tz} ({tz_guven:.2f})' if tz and tz_guven is not None else (f'  -> {tz}' if tz else '')) \
                 + (f'  [{neden}]' if neden else '')
            print(f'   {ad:12s} güven {float(kutu.conf):.2f}{ek}')
        tarama_isle(self.db, tespitler, simdi)
        return tespitler


if __name__ == '__main__':
    fotolar = sys.argv[1:]
    if not fotolar:
        print('Kullanım: python birlestir_hepsi.py foto1.jpg [foto2.jpg ...]'); sys.exit()
    s = Sistem()
    for f in fotolar:
        print(f'\n{os.path.basename(f)}')
        s.tara(f)
    print(f"\n{'id':>3} {'ürün':12} {'tazelik':8} {'giriş':17} {'kalan':>6}  uyarı")
    for r in envanter_raporu(s.db):
        print(f'{r[0]:>3} {r[1]:12} {r[2]:8} {r[3]:17} {r[4]:>6}  {r[5]}')