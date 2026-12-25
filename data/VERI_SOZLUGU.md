# Veri Sözlüğü — Rice (Cammeo and Osmancik)

| Bilgi | Değer |
|---|---|
| Kaynak | UCI Machine Learning Repository, veri kümesi #545 |
| Bağlantı | https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik |
| DOI | 10.24432/C5MW4Z |
| Yazarlar | Ilkay Cinar, Murat Koklu (Selçuk Üniversitesi) |
| UCI'ye bağış tarihi | 05.10.2019 |
| İndirme tarihi | 17.11.2026 |
| Lisans | CC BY 4.0 (atıf vererek paylaşım ve değiştirme serbest) |
| Dosya | `raw/Rice_Cammeo_Osmancik.arff` |
| Boyut | 3.810 satır × 8 sütun (7 özellik + hedef) |
| Gözlem birimi | 1 satır = 1 pirinç tanesinin görüntüsünden çıkarılan ölçümler |
| Toplama yöntemi | Türkiye'de yetiştirilen iki sertifikalı çeşidin taneleri bilgisayarlı görü sistemiyle fotoğraflanmış, görüntü işlemeyle 7 morfolojik özellik çıkarılmıştır |
| Kişisel veri | Yok |
| Örnek kimliği | Yok (aynı fiziksel örnekten türeyen kayıtları gruplamak mümkün değil) |

## Değişkenler

| Değişken | Tip | Birim | Açıklama | Aralık |
|---|---|---|---|---|
| Area | tam sayı | piksel | Tane sınırları içindeki piksel sayısı | 7551 – 18913 |
| Perimeter | ondalık | piksel | Tane sınırının çevre uzunluğu | 359.10 – 548.45 |
| Major_Axis_Length | ondalık | piksel | Taneye çizilebilen en uzun eksen | 145.26 – 239.01 |
| Minor_Axis_Length | ondalık | piksel | En kısa (dik) eksen | 59.53 – 107.54 |
| Eccentricity | ondalık | oran | Aynı momentli elipsin basıklığı (0 = daire, 1 = çizgi) | 0.777 – 0.948 |
| Convex_Area | tam sayı | piksel | Taneyi saran en küçük dışbükey kabuğun piksel sayısı | 7723 – 19099 |
| Extent | ondalık | oran | Tane alanı / sınırlayıcı kutu alanı | 0.497 – 0.861 |
| **Class** | kategorik | — | **Hedef:** Cammeo (1.630, %42,8) / Osmancik (2.180, %57,2) | — |

## Türetilmiş özellikler (`src/features.py`)

Satır içinde hesaplanır; veriden istatistik öğrenmez, bu yüzden veri sızıntısı yaratmaz.

| Özellik | Formül | Anlamı |
|---|---|---|
| Aspect_Ratio | Major / Minor | Uzunluk / en oranı |
| Roundness | 4π·Area / Perimeter² | Yuvarlaklık (1 = daire) |
| Solidity | Area / Convex_Area | Dışbükeylik; girinti veya kırık göstergesi |
| Compactness | √(4·Area/π) / Major | Kompaktlık |

## Kalite kontrolü (`outputs/tables/data_quality.csv`)

Eksik değer 0, birebir tekrar 0, çelişkili etiket 0, fiziksel olarak geçersiz kayıt 0.
IQR yöntemiyle aykırı değerler: Minor_Axis 65, Eccentricity 21, Area 4, Convex_Area 3.
Bunlar **silinmedi**, çünkü geçersiz değiller; gerçek iri veya kırık taneleri temsil edebilirler.

## Ek deney tablosu (`processed/ek_fotograf_olculeri.csv`)

Kaynak: Rice Image Dataset (Koklu, Cinar ve Taspinar, 2021), CC0, https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset
· indirme 25.12.2026 · 10.000 satır (5 çeşit × 2.000), eksik değer yok.

| Değişken | Açıklama |
|---|---|
| file | Fotoğrafın arşivdeki adı |
| Class | **Hedef:** Arborio, Basmati, Ipsala, Jasmine, Karacadag |
| group | Çeşit + art arda 500 dosya numarası bloğu (çekim için yaklaşık vekil) |
| 7 ölçü | Yukarıdaki tanımlar; `skimage.regionprops` ile piksel olarak yeniden çıkarıldı |
| R/G/B_mean, R/G/B_std | Tane piksellerinde renk kanalının ortalaması ve standart sapması (0–255) |
