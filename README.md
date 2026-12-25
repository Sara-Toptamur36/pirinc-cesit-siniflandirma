# VM42 — Pirinç Tanelerinden Çeşit Sınıflandırması

YVM301 Veri Madenciliği · 2026–2027 Güz · Sara Toptamur (240291029)

Görüntülerden çıkarılmış 7 morfolojik ölçümle iki Türk pirinç çeşidini (**Cammeo** / **Osmancik**)
ayıran ikili sınıflandırma çalışması. Baseline'lar (DummyClassifier, tek özellik eşik kuralı),
kNN ve RandomForest aynı sızıntısız deney düzeninde karşılaştırılır. Referans olarak
LogisticRegression da eklenmiştir.

**Belgeler:** [Final raporu (PDF)](reports/YVM301_240291029_VM42_FINAL.pdf) ·
[Sunum (PPTX)](reports/YVM301_240291029_VM42_SUNUM.pptx) ·
[Vize önerisi (PDF)](reports/YVM301_240291029_VM42_VIZE.pdf) ·
[Notebook](notebooks/VM42_rice.ipynb)

**Öne çıkan sonuçlar**

- İki çeşit ≈ %91,5 doğrulukla ayrılıyor; ≥ 0,90 macro-F1 hedefi testte ve 10 farklı bölmenin tamamında karşılandı.
- Çeşidi belirleyen ölçü tane uzunluğu: tek ölçülü, açıklanabilir bir kural da aynı düzeyde sonuç veriyor.
- 10.000 fotoğrafla **beş çeşide** genişletildi: RandomForest 0,974 macro-F1, tek ölçülü kural 0,842.
- Sızıntısız düzen, 15 otomatik test ve tek komutla tekrar üretim.

![Sınıflara göre yoğunluk dağılımları](outputs/figures/E4_yogunluk_dagilimlari.png)

## Hızlı başlangıç

```bash
pip install -r requirements.txt
python -m src.main
```

Komut proje kök klasöründen çalıştırılır. Veri `data/raw/` altında yoksa UCI'den otomatik indirilir.
Tüm akış bilgisayara göre yaklaşık 1–3 dakika sürer. Sonuçlar `outputs/` klasörüne yazılır.

Otomatik testler (15 test, birkaç saniye): veri temizliği, bölme, sızıntı önlemleri, eşik kuralı ve
raporlanan skorların kayıtlı modellerden yeniden elde edilmesi.

```bash
python -m pytest -q
```

Adımlar ayrı ayrı da çalıştırılabilir (sıra önemli):

```bash
python -m src.data       # indirme, kalite kontrolü, temizleme, veri sözlüğü, SQL, train/test bölmesi
python -m src.eda        # E1–E7 grafikleri ve istatistik tabloları
python -m src.train      # yalnız eğitim kümesinde 5-katlı CV + GridSearch
python -m src.evaluate   # test değerlendirmesi, hata analizi, McNemar, özellik önemi, kalibrasyon
python -m src.sensitivity # duyarlılık: sadelik (1-SE), kNN ön işleme, eşik ölçütü, EDA kapsamı
python -m src.robustness  # ayrı çalıştırılır (≈ 2–5 dk): 10 farklı bölmede deneyin tekrarı
python -m src.extra_images # ayrı çalıştırılır (≈ 1 dk): 5 çeşitli ek deney, hazır ölçü tablosundan
```

`notebooks/VM42_rice.ipynb` aynı akışı adım adım, çıktılarıyla birlikte gösterir (sunum için).

## Ortam

| | |
|---|---|
| İşletim sistemi | Windows 11 (10.0.26300) |
| Python | 3.13.15 |
| Kütüphaneler | `requirements.txt` (sürümleri sabitlenmiş) |
| Seed | `RANDOM_STATE = 42` (`src/config.py`) |

## Veri

- **Rice (Cammeo and Osmancik)**, UCI ML Repository: https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik
- DOI: https://doi.org/10.24432/C5MW4Z
- Lisans: **CC BY 4.0**. Ham veri, lisans izin verdiği için `data/raw/` içinde paylaşılmıştır.
- Elle indirmek için: `https://archive.ics.uci.edu/static/public/545/rice+cammeo+and+osmancik.zip`
- Boyut: 3.810 satır, 7 özellik. Sınıflar: Osmancik 2.180 (%57,2), Cammeo 1.630 (%42,8).
- Ayrıntılar: [`data/VERI_SOZLUGU.md`](data/VERI_SOZLUGU.md)

Atıf: Cinar, I., & Koklu, M. (2019). Classification of rice varieties using artificial intelligence
methods. *IJISAE, 7*(3), 188–194. https://doi.org/10.18201/ijisae.2019355381

## Deney tasarımı

| Karar | Ayar |
|---|---|
| Bölme | %80 eğitim (3.048) / %20 test (762), stratified, seed 42. İndeksler `data/processed/split_indices.csv` dosyasında |
| Doğrulama | Eğitim kümesinde 5-katlı `StratifiedKFold(shuffle=True, random_state=42)` |
| Model seçimi | `GridSearchCV`, `refit="f1_macro"`. Özellik seti de (ham 7 / ham 7 + türetilmiş 4) CV skoruyla seçilir |
| Sızıntı önlemi | `Pipeline([StandardScaler, model])`: ölçekleyici her katta yalnız eğitim kısmına fit edilir. Eşik kuralının eşiği de yalnız eğitim verisinden öğrenilir. Test kümesi model seçiminde kullanılmaz; yalnız `evaluate.py` ve sonradan eklenen `sensitivity.py` ile `robustness.py` içinde değerlendirilir |
| Metrikler | macro-F1, Balanced Accuracy (ana); sınıf bazında Precision/Recall, Accuracy, ROC-AUC (pozitif sınıf = Cammeo) |
| İstatistik | Test macro-F1 için bootstrap %95 güven aralığı (1000 örnek), modeller arası kesin McNemar testi |

Hiperparametre ızgaraları `src/models.py` dosyasında tanımlıdır.

## Sonuçlar (test kümesi, n = 762)

| Model | Özellik seti | CV macro-F1 | Test macro-F1 [%95 GA] | Test BA | Test ROC-AUC |
|---|---|---|---|---|---|
| Dummy (most_frequent) | ham7 | 0.364 | 0.364 | 0.500 | 0.500 |
| Dummy (stratified) | ham7 | 0.489 | 0.506 | 0.506 | 0.506 |
| Eşik kuralı (Major_Axis_Length > 190.8 → Cammeo) | ham7 | 0.929 | 0.914 [0.893, 0.936] | 0.915 | 0.974 |
| kNN (k=101, öklid, uniform) | ham7+türetilmiş | 0.932 | 0.913 [0.892, 0.933] | 0.911 | 0.975 |
| RandomForest (200 ağaç, max_depth=5) | ham7+türetilmiş | 0.930 | 0.914 [0.893, 0.933] | 0.912 | 0.973 |
| LogisticRegression (C=0.1) | ham7+türetilmiş | 0.935 | 0.915 [0.894, 0.935] | 0.913 | 0.976 |

![Karışıklık matrisleri](outputs/figures/M1_karisiklik_matrisleri.png)

Bu sonuçlardan çıkan başlıca bulgular:

- Dummy dışındaki tüm modeller, Dummy baseline'lardan belirgin biçimde yüksek skor aldı. RandomForest ile
  çoğunluk sınıfı baseline'ı (most_frequent) karşılaştırmasında McNemar p = 1,423 × 10⁻⁵⁷.
- kNN, RandomForest, LogisticRegression ve tek özellikli eşik kuralı arasında
  istatistiksel olarak anlamlı fark saptanmadı (McNemar p = 1.0). Bu, modellerin eşdeğer olduğunu
  kanıtlamaz; 762 tanelik testte bir fark gösterilemediği anlamına gelir. Bilginin çoğu tanenin uzunluğunda,
  yani Major_Axis_Length özelliğinde toplanıyor.
- Modellerin 63–65 test hatasından 47'si dört modelde ortak; bunların 43'ü iki çeşidin
  boyutlarının örtüştüğü bölgede (büyük eksen 180–200 piksel). Bu deney düzeninde testte yaklaşık
  %91–92 doğruluk elde edildi; bu değer, 7 özellikle ulaşılabilecek kesin bir üst sınır değildir.
- ROC-AUC da aynı düzeyde (0.973–0.976; eşik kuralı 0.974). Eşik kuralının AUC değeri sürekli skordan
  (eşiğe uzaklık) hesaplanır. İki çeşitte sade kural yeterli.
- Nokta tahminleri ≥ 0.90 hipotez ölçütünü karşılıyor; macro-F1 güven aralıklarının alt sınırı ise ≈ 0.89.
- 10 farklı bölmede (her seferinde ayarlar yeniden seçilerek) ortalama macro-F1: eşik kuralı 0.928, kNN 0.928,
  RandomForest 0.928, LogisticRegression 0.933 (`outputs/tables/bolme_duyarliligi.csv`).
- Türetilmiş şekil özellikleri CV skorunu en fazla +0.001 artırıyor; bu fark pratikte önemsiz. 1-SE kuralı
  uygulansaydı ham 7 özellik seçilirdi; sonuçlar yakın kalıyor (`outputs/tables/duyarlilik_sadelik.csv`).

## Ek deney: 5 çeşit, tane fotoğrafları, grup bazlı bölme

Vizedeki plana ek olarak yapıldı; ana sonuçları değiştirmez. Plan modeller çalıştırılmadan önce yazıldı: [`docs/EK_DENEY_PLANI.md`](docs/EK_DENEY_PLANI.md).

- **Veri:** [Rice Image Dataset](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset) (CC0; Koklu, Cinar ve Taspinar, 2021).
  Seçilen 10.000 fotoğrafın ölçüleri `data/processed/ek_fotograf_olculeri.csv` dosyasındadır. Fotoğraflar (≈ 230 MB) depoda yoktur;
  `python -m src.extra_images --extract` indirir ve ölçüleri yeniden çıkarır.
- **Bölme:** Art arda 500 dosya numarası bir grup sayıldı (gerçek çekim kimliği değil, vekil); gruplar bölünmedi.

| Model (test macro-F1, n = 1.965) | 7 ölçü | 7 ölçü + renk |
|---|---|---|
| Tek ölçülü kural | 0.842 | 0.842 |
| kNN | 0.969 | 0.989 |
| RandomForest | 0.974 | 0.987 |

- **Tasarım bilgisi (plan dışı keşif):** Taneleri ≈ 1,35 kat büyük gösteren bir çekim eğitimden çıkarılınca kNN ve RF 374 Jasmine tanesinin
  hiçbirini tanıyamadı; ölçekten bağımsız oranlara bakan RF ise 347'sini (%93) tanıdı. Yeni bir çekim düzeninde
  oranlar tercih edilmelidir.

![Tipik ve yanlış sınıflanan taneler](outputs/figures/X1_hatali_taneler.png)

## Kapsam ve sınırlılıklar

- **Aynı fiziksel örnekten çoklu kayıt:** Veride tane/örnek kimliği yok, bu yüzden grup bazlı
  bölme (GroupKFold) ana veride yapılamadı; ek deneyde uygulandı. Birebir tekrarlı ve çelişkili etiketli kayıt bulunmadı. Ancak
  aynı tanenin farklı ölçümleri birebir aynı satır oluşturmayabileceği için bu kontrol riski
  yalnızca azaltır, ortadan kaldırmaz.
- **Kapsam:** Ana veride iki çeşit ve tek bir görüntüleme düzeni var. Farklı kamera, ışık
  ya da çeşitlerde sonuçlar genellenmeyebilir.
- **Özellikler:** Ana veride yalnız morfolojik özellikler var; renk ve doku özellikleri yok.
  Hataların çoğu, iki çeşidin boyutlarının örtüştüğü bölgede toplanıyor.
- **EDA:** Tüm keşifsel analiz (grafikler, betimsel istatistik, uzunluk SQL sorgusu) yalnız eğitim
  kümesinde yapıldı; test kümesi bu aşamada görülmedi. Aykırı değer tablosu veri kalitesi kontrolü
  olarak tüm veride hesaplandı (hiçbir satır silinmedi).
- **Ek referans model:** LogisticRegression vize önerisinde yoktu. Literatürde bu veride en
  iyi sonucu verdiği için yalnızca referans olarak eklendi. Hipotez, vizedeki modellerle
  (kNN, RandomForest) değerlendirilmiştir.

## Klasör yapısı

```
data/raw/            ham ARFF (UCI)            data/processed/  temiz CSV + bölme indeksleri
data/rice.db         SQLite (SQL sorguları)    sql/queries.sql  SQL sorguları
src/config.py        tüm ayarlar ve seed       src/data.py      edinme, temizlik, SQL, bölme
src/features.py      türetilmiş özellikler     src/eda.py       EDA grafikleri ve testleri
src/models.py        modeller + ızgaralar      src/train.py     CV + GridSearch (yalnız eğitim)
src/evaluate.py      test + hata analizi       src/sensitivity.py  duyarlılık analizleri
src/robustness.py    farklı bölmelerde tekrar  src/main.py      tüm akış
src/extra_images.py  5 çeşitli ek deney        docs/            ek deney planı
outputs/figures/     E1–E7 (EDA), M1–M6 (model) grafikleri
outputs/tables/      kalite, SQL, CV, test, hata, McNemar, ablasyon, kalibrasyon, duyarlılık tabloları
outputs/models/      seçilen modeller (.joblib)
outputs/calistirma_logu.txt   son çalıştırmanın çıktısı
tests/               otomatik testler (pytest)
notebooks/           adım adım akış ve çıktıları
reports/                      vize ve final PDF'leri, sunum (.pptx)
```

## Beyan

Bu projede Anthropic'in Claude modeli kodlama ve yazım asistanı olarak kullanılmıştır. Kodun büyük
bölümünü asistan yazmış; plan, kaynak taraması, analizler ile rapor ve sunum metinleri de onun
desteğiyle hazırlanmıştır. Proje konusu ders kapsamında atanmıştır. Proje planını ben onayladım,
çalışmayı geri bildirimlerimle yönlendirdim ve kodu kendi bilgisayarımda çalıştırdım. Raporlanan
sayılar bu kodun gerçek veri üzerindeki çıktılarıdır. Çalışmanın tüm içeriğinin sorumluluğu bana
aittir. Başka bir öğrencinin kodu veya raporu kullanılmamıştır.
