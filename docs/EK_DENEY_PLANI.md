# Ek deney planı: 5 çeşit ve tane fotoğrafları

Bu plan, ek deneydeki hiçbir model çalıştırılmadan önce yazıldı. Ana deney (Cammeo / Osmancık) değişmez.
Plan yazılmadan önce yalnız şunlara bakıldı: dosya sayıları, birebir aynı dosyalar, çeşit başına 150 örneğin
ortalama boyutları ve dosya numarasına göre alan/parlaklık benzerliği. Hiçbir model skoru görülmedi.

**Veri:** Rice Image Dataset (Koklu, Cinar ve Taspinar, 2021), 5 çeşit × 15.000 fotoğraf, 250 × 250 piksel, CC0.

**Sorular**
1. Tek ölçüye bakan kural, 5 çeşitte de kNN ve RandomForest kadar iyi mi?
2. Komşu fotoğrafları birlikte tutan grup bazlı bölme, rastgele bölmeye göre skoru düşürüyor mu?
3. Renk eklemek ne kazandırıyor?
4. Yanlış bilinen taneler nasıl görünüyor?

**Kurallar**
- Birebir aynı dosyaların (MD5) yalnız ilki tutulur; sonra çeşit başına 2.000 fotoğraf seçilir (seed 42).
- Ölçüler: ana verideki 7 ölçü, fotoğraftan Otsu eşiği ve `skimage.regionprops` ile çıkarılır.
  Renk: tane piksellerinde R, G, B ortalaması ve standart sapması (6 özellik).
- Grup: aynı çeşitte art arda 500 dosya numarası (çeşit başına 30 grup). Gerçek çekim kimliği değildir, vekildir.
- Bölme: her çeşitte rastgele 6 grup (%20) test, 24 grup eğitim. Ayar: eğitimde 5-katlı `StratifiedGroupKFold`.
- Modeller: Dummy; tek ölçülü kural (tek özellikli, en çok 5 yapraklı karar ağacı); kNN; RandomForest.
  **Hepsi aynı ölçütle, macro-F1 ile ayarlanır.**
- Ana karşılaştırma: 7 ölçüyle, grup bazlı testte RandomForest ve kNN eksi tek ölçülü kural (macro-F1 farkı).
  %95 güven aralığı, test gruplarını yeniden örnekleyerek (1.000 bootstrap) hesaplanır.
- Renkli (13 özellik) sonuçlar ayrı satırda verilir; en iyi görünen sonuç seçilmez.
- Soru 2 için aynı işlem rastgele tabakalı %80/%20 bölmeyle de yapılır.
- Hata görselleri: 7 ölçülü RandomForest'ın en emin olduğu yanlışlar (en yüksek tahmin olasılığı) gösterilir.
- Sonuç ne çıkarsa çıksın raporlanır.
