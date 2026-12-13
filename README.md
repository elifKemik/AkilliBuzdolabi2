# Akıllı Buzdolabı Envanter ve Gıda Tazelik Takip Sistemi

Pamukkale Üniversitesi, Disiplinlerarası Mühendislik Projesi.

Buzdolabının içinden çekilen bir fotoğraftaki ürünleri bulan, meyve ve sebzelerin tazeliğini değerlendiren ve her ürünün kaç gün daha dayanacağını hesaplayan sistem.

```
Fotoğraf → 1. Nesne tespiti (YOLO26s)
        → 2. Tazelik sınıflandırma (DINOv2 v3 + EfficientNet-B0): taze / orta / çürük
        → 3. Raf ömrü (SQLite): kalan gün hesabı
        → Web arayüzü
```

---

## Kurulum

### 1. Gerekenler

Bilgisayarında bunların kurulu olması gerekiyor:

| Program | Nereden | Kontrol komutu |
|---|---|---|
| **Python 3.10 veya üzeri** | [python.org/downloads](https://www.python.org/downloads/) | `python --version` |
| **Git** | [git-scm.com](https://git-scm.com/) | `git --version` |

Python'u Windows'a kurarken ilk ekrandaki **"Add Python to PATH"** kutusunu işaretle. İşaretlemezsen `python` komutu çalışmaz.

GPU (ekran kartı) gerekmiyor. Sistem işlemciyle çalışıyor.

### 2. Repoyu indir

```
git clone https://github.com/KULLANICI/Akilli_Buzdolabi.git
cd Akilli_Buzdolabi
```

Git kullanmak istemezsen GitHub sayfasındaki yeşil **Code** düğmesinden **Download ZIP** ile indirip klasöre açabilirsin.

### 3. Sanal ortam oluştur

Proje kütüphanelerinin bilgisayardaki diğer Python projelerine karışmaması için:

**Windows (PowerShell):**
```
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```
python3 -m venv .venv
source .venv/bin/activate
```

Satırın başında `(.venv)` görünüyorsa sanal ortam açık demektir.

PowerShell "running scripts is disabled" hatası verirse bir kez şunu çalıştır, sonra `activate` komutunu tekrarla:
```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 4. Kütüphaneleri yükle

```
pip install -r requirements.txt
```

Bu komut şu kütüphaneleri yükler:

| Kütüphane | Ne için |
|---|---|
| `ultralytics` | YOLO nesne tespit modeli (PyTorch'u da birlikte kurar) |
| `onnxruntime` | Tazelik modelini çalıştırmak |
| `opencv-python` | Fotoğraf okuma, kırpma, kutu çizme |
| `numpy` | Sayısal işlemler |
| `flask` | Web arayüzü |

İlk kurulum internet hızına göre birkaç dakika sürebilir, çünkü PyTorch büyük bir kütüphane. Bu sadece bir kez yapılır.

### 5. Model dosyaları

İki model repoda hazır geliyor, ayrıca indirmen gerekmiyor:

| Dosya | Boyut | Görevi |
|---|---|---|
| `best_v7.pt` | 20 MB | Nesne tespiti (YOLO) |
| `tazelik_v3_dinov2.onnx` | 87 MB | Tazelik modeli v3 (DINOv2) |
| `tazelik_elif_efficientnet_b0.onnx` | 16 MB | Tazelik modeli (EfficientNet-B0) |

---

## Çalıştırma

Sanal ortam açıkken, proje klasöründe:

### Web arayüzü

```
python arayuz.py
```

Modeller birkaç saniyede yüklenir ve tarayıcı **http://127.0.0.1:5000** adresinde kendiliğinden açılır. Buzdolabı fotoğrafını sürükleyip bırakman ya da "Fotoğraf seç" ile yüklemen yeterli.

- **Tazelik kararı:** Eğittiğimiz modeller / modeller + yapay zekâ kontrolü / sadece yapay zekâ (Ollama). Ollama açık değilse modeller kullanılır ve ekranda uyarı çıkar.
- **Takip modu:** Fotoğrafları aynı dolabın farklı saatleri olarak işler. Liste silinmez, son fotoğrafa göre giren ve çıkan ürünler ayrı listelerde görünür. Kayıtlı bir ürün bu fotoğrafta düşük güvenle eski yerinde görüldüyse geri alınır; çürüyüp rengi değişen ürünü YOLO aynı yerde başka bir şey sandıysa (çürük salatalık → muz) eski adıyla düzeltilir.
- **Emin değilim:** Model kararsızsa ürün "gözle kontrol et" olarak gösterilir, kalan süre temkinli (orta taze süresiyle) hesaplanır.
- **Bildirimler:** Süresi dolmak üzere olan ya da çürük görünen ürünler için bildirim gelir, okunmamış sayısı zilde görünür.
- **1 gün ileri al / Bugüne dön:** Sunum için sistem saatini ileri alır. Ürünlerin kalan süreye göre raftan rafa kaydığı görülür.
- **Öneriler:** Saklama koşulları ve dolaptaki ürünlerle yemek önerileri. Çürük ya da süresi dolmuş ürünler önerilere katılmaz.

PowerShell penceresini açık tut, kapatırsan arayüz de kapanır. Durdurmak için `Ctrl + C`.

### Masaüstü uygulaması (Flet, isteğe bağlı)

```
pip install flet==1.1.4
python arayuz_flet.py
```

Aynı sistem ayrı bir pencerede açılır (bütün işi yine `arayuz.py` yapar). `flet run --android arayuz_flet.py` ile telefonda da açılabilir.

### Komut satırından

```
python birlestir_hepsi.py foto1.jpg foto2.jpg      # 1 + 2 + 3. aşama
python birlestir_1_2.py foto1.jpg                  # sadece tespit + tazelik
python veritabani_goster.py                        # veritabanındaki tabloları gösterir
python raf_omru.py                                 # modelsiz, örnek senaryo ile 3. aşama
```

`birlestir_1_2.py` sonuçları `sonuc/` klasörüne kaydeder: işaretli fotoğraflar, tazelik kırpımları ve `tespitler.csv`.

### Yapay zekâ ile tazelik (Ollama, isteğe bağlı)

Tazelik kararını eğittiğimiz model yerine bilgisayarda çalışan bir görsel dil modeline de verdirebilirsin. İnternet gerekmez.

```
ollama pull qwen3-vl:2b-instruct-q4_K_M
```

Arayüzde **Tazelik kararı → Eğittiğimiz model + yapay zekâ kontrolü** seçeneğini seç. Eğittiğimiz modeller bir ürüne "taze" der ya da emin olamazsa ona bir de yapay zekâ bakar; yapay zekâ çürük görürse sonuç çürük olur. Model her ürüne ayrı bakar ve kararının nedenini de söyler (ürün etiketinin üstüne gelince görünür). Ollama kapalıysa ya da cevap vermezse sistem otomatik olarak eğittiğimiz modele döner. Farklı bir model için `birlestir_hepsi.py` içindeki `OLLAMA_MODEL` satırını değiştir.

### Otomatik tarama

Buzdolabını belirli aralıklarla kendiliğinden tarar. Her taramada neyin eklendiğini, çıkarıldığını ya da tazeliğinin değiştiğini saatiyle `olaylar` tablosuna yazar.

```
python otomatik_tarama.py --kamera 0 --aralik 60        # kameradan saatte bir tarama
python otomatik_tarama.py --deneme deneme_fotolari/      # sunum için deneme modu
```

**Deneme modu**, klasördeki fotoğrafları ada göre sıralar ve her birini bir öncekinden bir saat sonra çekilmiş gibi işler. Böylece saatlerce beklemeden senaryo birkaç saniyede gösterilir. Fotoğrafları `01.jpg`, `02.jpg` ... diye adlandırın ve hepsini aynı açıdan çekin.

| Seçenek | Ne yapar |
|---|---|
| `--aralik 60` | İki tarama arası dakika |
| `--kayip 3` | Kaç taramada görülmeyen ürün "çıkarıldı" sayılır. Az fotoğrafla denerken `--kayip 1` verin |
| `--devam` | Deneme modunda önceki envanteri silmeden devam eder |
| `--bekle 1.5` | Deneme modunda fotoğraflar arası saniye |

Kamera modunda kamera sabit olmalı ve dolabın içi aydınlık olmalı. Çok karanlık karelerde (kapak kapalı) tarama atlanır. Çekilen kareler `otomatik_kareler/` klasörüne kaydedilir.

Aynı takibi web arayüzünde de görebilirsin. Arayüzdeki **Takip modu** kutucuğunu işaretleyince liste her fotoğrafta silinmez, her yeni fotoğraf bir saat sonrası gibi işlenir. Arayüzde fotoğrafta görülmeyen ürün hemen çıkarılmış sayılır (`arayuz.py` içindeki `TAKIP_KAYIP`).

### Deneme fotoğrafları

Test veri seti lisans ve boyut nedeniyle repoda yok. Kendi buzdolabı fotoğraflarınla deneyebilirsin. Fotoğraf `.jpg` veya `.png` olmalı (iPhone'un `.heic` formatı çalışmaz).

Test setin varsa proje klasörüne `test_paket/test/images/` yapısıyla koy. Arayüz oradaki buzdolabı fotoğraflarını "Örnek fotoğraflar" olarak gösterir.

---

## Aşamalar

**1. Nesne tespiti.** YOLO26s, buzdolabı görüntüleriyle eğitildi, 26 sınıf. Test setinde (çekim oturumuna göre bölünmüş, sızıntısız) mAP@0,5 = 0,803, precision 0,856, recall 0,755.

**2. Tazelik.** Meyve ve sebze kırpımlarını taze, orta taze veya çürük olarak sınıflandırır. Kırpımlar orijinal çözünürlükteki fotoğraftan alınır. İki model birlikte kullanılır:

| Ürün | Karar veren model | İkinci görüş (sadece "çürük"e yükseltebilir) |
|---|---|---|
| Domates | v3 (DINOv2) | Elif'in modeli, düz ve kareye tamamlanmış kırpımla |
| Muz, salatalık, patlıcan | Elif'in modeli (EfficientNet-B0) | v3 ile ortalama çürük olasılığı |
| Çilek, biber, limon | v3 | – |
| Elma | Elif'in modeli | – |

Hiçbir model diğerinin kararını "daha taze" yönüne çeviremez. Model yeterince emin değilse tazelik gösterilmez. Havuç, patates, mantar, lahana, yaban mersini ve tatlı patateste eğittiğimiz modeller güvenilir olmadığından bunlara sadece yapay zekâ (Ollama) bakar.

Bu düzen iki etiketli kırpım kümesinde (176 taze, 33 bozuk) ölçülerek seçildi: taze ürünlerin 145'ine "taze" diyor, yanlış "çürük" alarmı 1, bozuk ürünlerin 25'ini yakalıyor, 6'sını kaçırıyor. Eşikler aynı kümeye bakılarak seçildiği için yeni fotoğraflarla tekrar doğrulanmalı.

**3. Raf ömrü.** Tek bir SQLite veritabanında (`buzdolabi.db`) üç tablo:
- `urun_raf_omru`: her ürünün buzdolabında yaklaşık kaç gün dayandığı
- `envanter`: buzdolabındaki her ürün, giriş zamanı, son görülme zamanı ve tazelik durumu
- `olaylar`: her taramada olan değişiklikler (eklendi, çıkarıldı, tazelik değişti) ve saatleri

Kalan gün = saklama süresi − geçen süre. Tazelik durumu değişince sayaç yeniden başlar. Ardışık taramalarda aynı ürün, sınıf ve kutu örtüşmesiyle (IoU ≥ 0,3) eşleştirilir. Art arda 3 taramada görülmeyen ürün çıkarılmış sayılır.

Tazelik kötüleşince hemen yazılır. İyileşme (ör. orta → taze) ise tek fotoğraftaki model hatası olabileceği için iki taramada üst üste görülünce kabul edilir ve "eskisi çıktı, yenisi girdi" diye kaydedilir. Çürük ürünün yerinde taze ürün görülürse bu aynı taramada yapılır. Çıkarılan ürün geri gelirse yeniden eklenir.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `arayuz.py` | Web arayüzü (Flask): takip, bildirimler, öneriler |
| `arayuz_flet.py` | Masaüstü / telefon arayüzü (Flet), `arayuz.py`'yi kullanır |
| `tazelik_testi.py` | Etiketli kırpımlarda tazelik kararını ölçer |
| `tazelik_kirpimlari/` | Etiketli tazelik kırpımları (117 adet, `etiketler.csv`) |
| `birlestir_hepsi.py` | 1 + 2 + 3. aşama birlikte, komut satırından |
| `birlestir_1_2.py` | Sadece 1 + 2. aşama, işaretli fotoğraf ve CSV üretir |
| `raf_omru.py` | 3. aşama: veritabanı, eşleştirme ve kalan gün hesabı |
| `otomatik_tarama.py` | Belirli aralıklarla otomatik tarama, kamera ve deneme modu |
| `veritabani_goster.py` | Veritabanındaki tabloları ekrana yazdırır |
| `best_v7.pt` | YOLO modeli |
| `tazelik_v3_dinov2.onnx` | Tazelik modeli, domates (87 MB) |
| `tazelik_elif_efficientnet_b0.onnx` | Tazelik modeli, muz / salatalık / patlıcan |
| `requirements.txt` | Yüklenecek kütüphanelerin listesi |

Çalışırken oluşan `buzdolabi.db`, `sonuc/`, `yuklenenler/` ve `otomatik_kareler/` repoya gönderilmez (`.gitignore`). Veritabanını sıfırlamak için `buzdolabi.db` dosyasını silmek yeterli.

## Bilinen sınırlamalar

- Tazelik modelleri buzdolabı dışında çekilmiş fotoğraflarla eğitildi. Bozuk ürün örneği az (33) ve bir kısmı dijital olarak düzenlenmiş fotoğraflar.
- Tespit modeli (YOLO) çürük ürünleri çoğu zaman bulamıyor. Bulunamayan ürünün tazeliğine de bakılamaz.
- "Orta taze" sınıfı en zayıf sınıf.
- Yeri değiştirilen ürün yeni ürün olarak kaydedilir (takip modundaki konum hafızası sabit kamera varsayar).
- Tespit modelinin hataları envantere de yansır.
- Raf ömrü değerleri yaklaşıktır.

## Ekip

Elif Serra Kemik, Dilanur Bal, Ayşen Çiftçi