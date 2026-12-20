-- sinif_ozeti
SELECT Class,
       COUNT(*)                          AS n,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM rice), 2) AS yuzde,
       ROUND(AVG(Area), 1)               AS ort_alan,
       ROUND(AVG(Perimeter), 2)          AS ort_cevre,
       ROUND(AVG(Major_Axis_Length), 2)  AS ort_buyuk_eksen,
       ROUND(AVG(Minor_Axis_Length), 2)  AS ort_kucuk_eksen,
       ROUND(AVG(Major_Axis_Length / Minor_Axis_Length), 3) AS ort_en_boy_orani
FROM rice
GROUP BY Class;

-- tekrar_kontrolu
SELECT COUNT(*) AS tekrarlanan_grup_sayisi
FROM (SELECT 1
      FROM rice
      GROUP BY Area, Perimeter, Major_Axis_Length, Minor_Axis_Length,
               Eccentricity, Convex_Area, Extent
      HAVING COUNT(*) > 1);

-- gecersiz_kayit_kontrolu
SELECT COUNT(*) AS gecersiz_kayit
FROM rice
WHERE Area <= 0
   OR Minor_Axis_Length > Major_Axis_Length
   OR Area > Convex_Area
   OR Extent NOT BETWEEN 0 AND 1
   OR Eccentricity NOT BETWEEN 0 AND 1;

-- uzunluk_dilimlerine_gore_sinif
-- (keşif sorgusu: yalnız eğitim kümesi, test satırları bolme tablosuyla dışlanır)
SELECT CASE
         WHEN Major_Axis_Length < 175 THEN '1) <175'
         WHEN Major_Axis_Length < 190 THEN '2) 175-190'
         WHEN Major_Axis_Length < 205 THEN '3) 190-205'
         ELSE '4) >=205'
       END AS buyuk_eksen_dilimi,
       SUM(Class = 'Cammeo')   AS cammeo,
       SUM(Class = 'Osmancik') AS osmancik,
       ROUND(100.0 * SUM(Class = 'Cammeo') / COUNT(*), 1) AS cammeo_yuzde
FROM rice JOIN bolme USING (row)
WHERE bolme.split = 'train'
GROUP BY buyuk_eksen_dilimi
ORDER BY buyuk_eksen_dilimi;
