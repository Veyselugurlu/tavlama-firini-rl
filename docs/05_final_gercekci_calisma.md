# 05 – Final: Gerçekçi Çalışma Düzeni ve Derin RL

Vizede fırın tek bir 2 saatlik çalışmayla, partilerin sürekli geldiği bir ortamda benzetildi. Gerçek
fabrikada ise fırın günü vardiyalarla, molalarla ve iş olmayan zamanlarla geçiriyor. Final aşamasında
simülatör bu düzene göre genişletildi ve ajan olarak derin pekiştirmeli öğrenme (TD3) kullanıldı.

## 1. Araştırma: gerçek fırınlar nasıl çalışıyor?

| Bulgu | Kaynak |
|---|---|
| Isıl işlem tesislerinde fırınlar çoğunlukla sürekli açık; örnek tesiste hafta içi 3, hafta sonu 2 vardiya, yazın 2 hafta duruş | Chalmers tezi [3] |
| Partiler arasındaki uzun boş bekleme, gözden kaçan önemli bir verimsizlik; fırın kapanınca duvarlarda depolanan ısı kaçıyor, yeniden ısıtma üretimi geciktiriyor | ABD Enerji Bakanlığı kılavuzu [4] |
| 960 °C'lik bir çelik sertleştirme fırınında yüksüz denge gücü 960 °C'de yaklaşık 39 kW, 600 °C'de yaklaşık 18 kW | Benedikt vd., Bölüm 5.3 [1] |
| Aynı fırında malzemenin ısınması ortalama yaklaşık 2,5 saat | [1], Bölüm 5.3 |
| Fırın sıcaklığını boşta düşürmek (uzun süre kapalı tutmak) önemli enerji tasarrufu sağlıyor; makale bekleme sıcaklıklarını 600 °C ve 700 °C olarak karşılaştırıyor | [1], Bölüm 5.3 ve 5.3.2 |
| Boşta en az enerji için açık çevrim en iyi kontrol: önce ısıtıcı kapalı, doğru anda tam güç | [1], Teorem 5.1 |
| Firmalar fırınları hafta başında ısıtıp hafta sonunda kapatıyor; makale bunu savurgan buluyor | [1], Bölüm 1 |
| 7,5 saati aşan günlük çalışmada ara dinlenmesi 1 saat, çalışma süresinin ortalarında verilir | İş Kanunu md. 68 [5] |

Benedikt vd. makalesindeki sayılar makalenin HTML metninden birebir okundu (Bölüm 5.3). Diğer kaynaklar
genel çerçeve için kullanıldı; simülatöre sayı olarak yalnızca mola süresi ve "boşta düşürme" fikri girdi.

## 2. Simülatöre giren değişiklikler (`configs/env_final.yaml`)

| Gerçek hayat | Simülatör |
|---|---|
| Vardiya | Bir bölüm = 8 saatlik vardiya; kontrol adımı 30 s (960 adım). Ölü zaman 30 s, güç değişim hızı vize ile aynı |
| Yemek molası | Vardiyanın 3,5–4,5. saatlerinde başlayan 1 saatlik mola: yeni parti gelmez |
| İş yok | Vardiyaların yarısında 30–120 dakikalık bir boşluk: yeni parti gelmez |
| Hafta sonu sonrası | Vardiyaların %15'i soğuk fırınla (60–250 °C) başlar, üretim 150. dakikada başlar |
| Üretim planı önceden bilinir | Gözleme eklenen değerler: bölgelerin mutlak sıcaklığı, bölge gerekli mi, üretime kalan süre, üretim bitimine kalan süre |

**"Bölge gerekli" tanımı:** Üretim sürüyorsa bütün bölgeler; sürmüyorsa içinde ya da önünde parti olan
bölgeler (molada bant çalışmaya devam eder, içerideki partiler fırından çıkana kadar işlenir).

**Ödül:** Vize ödülüyle aynı terimler. Tek fark, sıcaklık sapması cezasının yalnızca gerekli bölgelerde
işlemesi. Yani fırın boştayken soğuyabilir, ama üretim yeniden başladığında hedefte olmalıdır. Enerji her
zaman cezalanır (w₂ = 1).

**Yeni ölçütler:** üretim yokken harcanan enerji (`energy_idle_kwh`), üretim yeniden başladıktan sonraki
ilk 10 dakikada ortalama |hata| (`ready_err`). Sıcaklık ölçütleri (RMSE, en büyük düşüş) yalnızca gerekli
anlarda hesaplanır; vize ortamında her an gerekli olduğundan vize sonuçları değişmez.

## 3. Karşılaştırılan yöntemler

1. **PID (sabit hedef):** fırını hep hedefte tutar; sanayide yaygın uygulama.
2. **PID + mola kuralı:** bölge gerekli değilken ısıtıcıyı kapatır; üretime kalan süre, tam güçte
   ısınma süresi tahmini + pay süresine inince yeniden ısıtır ([1]'deki en iyi kontrolün kural hali).
   Pay süresi doğrulama vardiyalarında seçildi (60 dk).
3. **Q-tablosu (vize yöntemi):** vizedeki 10 × 10 state; vardiya planını görmez.
4. **TD3 (final):** gözlemin tamamını görür, sürekli güç verir.

## Kaynaklar

1. M. Benedikt vd., "A scheduling and control approach for an industrial furnace to minimize idle energy
   consumption", arXiv:1910.07501. https://arxiv.org/html/1910.07501v1
2. "On Idle Energy Consumption Minimization in Production: Industrial Example and Mathematical Model",
   arXiv:2005.06270. https://arxiv.org/abs/2005.06270
3. Energy Efficiency Opportunities within the Heat Treatment Industry, Chalmers Üniversitesi tezi.
   https://odr.chalmers.se/server/api/core/bitstreams/c1ed1fb6-f8f1-49a8-84af-666959d388e0/content
4. U.S. DOE, Improving Process Heating System Performance: A Sourcebook for Industry, 3. baskı.
   https://www.energy.gov/sites/prod/files/2016/04/f30/Improving%20Process%20Heating%20System%20Performance%20A%20Sourcebook%20for%20Industry%20Third%20Edition_0.pdf
5. 4857 sayılı İş Kanunu, madde 68 (ara dinlenmesi). https://www.alomaliye.com/2021/02/04/ara-dinlenmesi-sureleri/
