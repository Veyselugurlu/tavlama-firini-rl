# Çok Bölgeli Tavlama Fırınında Pekiştirmeli Öğrenme ile Sıcaklık ve Enerji Kontrolü

Bu proje, pekiştirmeli öğrenme dersi kapsamında iki aşamada yaptığım bir çalışmadır. Üç bölgeli bir tavlama fırınına
bant üzerinde soğuk metal partileri giriyor ve her parti girdiğinde bulunduğu bölgenin sıcaklığı düşüyor. Fırını
yöneten ajan, ısıtıcıların gücünü sabit bir kuralla değil, deneme yanılmayla ve aldığı cezalardan öğrenerek ayarlıyor.

- **Vize:** Dersin o aşamadaki şartı gereği sinir ağı kullanmadan **tablolu Q-Learning** uyguladım ve sanayide yaygın
  kullanılan klasik **PID** kontrolcüyle karşılaştırdım. Ajan fırını yönetmeyi öğrendi ama PID'i geçemedi.
- **Final:** Simülasyonu gerçek bir fabrika gününe yaklaştırdım (vardiya, yemek molası, iş olmayan boşluklar, soğuk
  başlangıç) ve **derin pekiştirmeli öğrenme (TD3)** kullandım. Dört yöntemi aynı vardiyalarda karşılaştırdım ve ödül
  fonksiyonunu üç turda yeniden tasarladım. [Final bölümüne git](#final-gerçekçi-vardiya-ve-derin-rl-td3)

**Kısaca, konuyu hiç bilmeyenler için:** Bir fabrikada metal parçaları uzun bir fırının içinden geçiyor ve fırının her
bölümünün belirli bir sıcaklıkta kalması gerekiyor. İçeri soğuk metal girince fırın soğuyor. Bilgisayarda bu fırının
bir benzetimini yaptım ve ısıtıcıları ne kadar açacağına karar veren bir program (ajan) yazdım. Programa doğru cevap
öğretilmiyor: binlerce kez deniyor, sıcaklık hedeften uzaklaştığında ceza alıyor ve hangi durumda ne yapacağını kendisi
öğreniyor.

![Fırın animasyonu](results/figures/firin_animasyon.gif)

Aynı senaryoda üstte PID, altta vizede eğittiğim Q-tablosu fırını yönetiyor. Koyu bloklar metal partileri; bir bölüm
maviye döndüğünde soğumuş, kırmızıya döndüğünde fazla ısınmış demek. Turuncu çubuk ısıtıcının ne kadar açık olduğunu
gösteriyor.

## Çalıştırma

```bash
pip install -r requirements.txt && pip install -e .
python -m pytest -q                                     # 24 test
```

**Vize sonuçları:** `python scripts/compare_e3.py --runs results/models/q_son_seed0 results/models/q_son_seed1 results/models/q_son_seed2 --tag e3`
komutu, depodaki eğitilmiş tablolarla PID karşılaştırmasını yaklaşık 1 dakikada yeniden üretir.

**Final sonuçları:** Depodaki eğitilmiş modellerle test değerlendirmesi ve grafikler:

```bash
E="--env-config configs/env_final.yaml --scenarios configs/final_test_scenarios.json"
python -m furnace_rl.evaluate --policy pid --pid-config configs/pid_final.yaml $E --out results/eval/final_pid
python -m furnace_rl.evaluate --policy rl --model results/models/td3r2_seed1 $E --out results/eval/final_td3r2_s1
python scripts/make_final_figures.py
```

TD3'ü yeniden eğitmek için `scripts/run_final_td3.sh` (1. tur), `run_final_td3_r2.sh` ve `run_final_td3_r3.sh`
kullanılır; bir tur (3 seed paralel) dizüstü bilgisayar işlemcisinde yaklaşık 5,5 saat sürüyor.

## Problem Tanımı

**Tavlama**, metali belirli bir sıcaklığa ısıtıp bir süre orada tutarak dayanıklı ve kolay işlenebilir hale getirme
işlemidir. Fırın üç bölgeden oluşuyor, partiler soldan girip sağa ilerliyor:

```
              B1 ön ısıtma        B2 ısıtma           B3 tutma
           +-----------------+-----------------+-----------------+
 parti --> |  hedef 750 °C   |  hedef 850 °C   |  hedef 850 °C   | --> çıkış
           |  en çok 250 kW  |  en çok 200 kW  |  en çok 160 kW  |
           +-----------------+-----------------+-----------------+
```

Partiler 300–1500 kg arasında, rastgele zamanlarda geliyor. Bir parti girince bulunduğu bölgeden ısı çekiyor ve
sıcaklık düşüyor (termal çöküş).

Ajanın hedefi:

- Her bölgenin sıcaklığını hedefte tutmak
- Enerji tüketimini artırmamak
- 950 °C güvenlik sınırını aşmamak

Zorluk fırının yavaşlığı: ısıtıcıya komut verildiğinde 30 saniye hiçbir şey olmuyor (ölü zaman), ısıtıcı yeni gücüne
birkaç dakikada ulaşıyor, sensör de geç ve gürültülü ölçüyor. Duşta musluğu çevirince suyun hemen ısınmaması gibi; fırın
bunun çok daha yavaşı. Öte yandan gelecek partinin bilgisi 10 dakika önceden biliniyor (önizleme) ve ajan bunu görüyor.

Gerçek fırında binlerce deneme yapılamayacağı için fırını bilgisayarda `gymnasium.Env` olarak simüle ettim
(`src/furnace_rl/envs/furnace_env.py`). Parametreleri gerçek bir fırından almadım; problem ne çok kolay ne imkânsız
olsun diye kalibre ettim.

# Vize: Tablolu Q-Learning

## Aksiyonlar

Ajanın tek işi her bölgenin ısıtıcısını ne kadar açacağına karar vermek. 6 seçeneği var:

| Aksiyon | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Isıtıcı gücü | 0 (kapalı) | 0,2 | 0,3 | 0,4 | 0,6 | 1 (tam) |

Güç seçilen seviyeye bir anda değil, adım başına en çok %10 değişerek gidiyor; gerçek bir ısıtıcı da bir anda açılıp
kapanmaz. PID de aynı sınırla çalışıyor. Ajan 30 saniyede bir karar veriyor, çünkü bir komutun etkisi ancak o kadar
sonra görülmeye başlıyor.

## State Tasarımı

State (durum), ajanın karar verirken baktığı bilgidir; araba kullanırken göstergelere bakmanız gibi. Bu projede en çok
uğraştığım konu oldu, çünkü tablolu Q-Learning'de tablonun her satırı bir durum ve ajanın her satırı yeterince sık
görüp öğrenebilmesi gerekiyor.

Simülatör her adımda 30 sayı veriyor (sıcaklıklar, değişim hızları, yükler, ısıtıcı güçleri, gelecek parti...). Hepsini
tabloya koysaydım, her birini 10 kutuya bölsem bile 10³⁰ durum olurdu; bu ne bellekte tutulabilir ne öğrenilebilir.
Bu yüzden her bölgeye küçük bir tablo verdim ve state'i iki bilgiye indirdim:

```
state = (sıcaklık_hatası_kutusu, yük_durumu)      →  10 × 10 = 100 durum
```

| Sıcaklık hatası kutusu (ölçülen − hedef) | Yük durumu |
|---|---|
| < −100 · −100…−60 · −60…−30 · −30…−15 · −15…−8 | Yük yok: sıcaklık düşüyor / sabit / yükseliyor |
| −8…−3 · **−3…3 (hedefte)** | Yük yok: küçük / büyük parti yaklaşıyor |
| 3…8 · 8…20 · > 20 °C | Hafif yük / ağır yük (sıcaklık yükseliyor mu?), yük var ve büyük parti yaklaşıyor |

Kutular hedefin yakınında dar, çünkü ince ayar orada gerekiyor. Tablo bölge başına 100 durum × 6 aksiyon = 600 sayı,
üç bölgede toplam **1800 sayı**.

### Bu tasarıma nasıl vardım

İlk denemelerde daha büyük tablolar kullandım ama ajan öğrenemedi. Tablo küçüldükçe her hücre daha sık güncellendi:

| Durum temsili | Hücre (bölge başına) | Doğrulama sapması |
|---|---|---|
| 11 hata × 5 hız × 4 yük × 4 yaklaşan yük | 9 680 | 73,5 °C |
| 14 × 5 × 3 × 3 | 6 930 | 24,8 °C |
| **10 hata × 10 yük durumu** | **600** | **13,3 °C** |
| 10 hata × 10 değişim hızı (yük yok) | 600 | 22,3 °C |
| PID (karşılaştırma) | – | 11,9 °C |

Yük bilgisi önemli: bölge, içeride soğuk parti olduğu için de (tam güç gerekir), yüksüzken ısıtıcı kısık kaldığı için de
(biraz güç yeter) soğuyabilir. Yükü görmeyen tablo ikisini ayırt edemiyor. Seçimleri yalnızca doğrulama senaryolarıyla
yaptım, test senaryolarını en sona sakladım.

### Bu tasarımın bedeli

State'te ısıtıcının o anki gerçek gücü yok; eklemek tabloyu katlıyordu. Bu yüzden ajan ısıtıcının zaten tam güçte
olduğunu bilmiyor ve parti çıkınca sıcaklık hedefin üstüne çıkabiliyor.

## Reward Fonksiyonu

Ödül, ajana yaptığının iyi mi kötü mü olduğunu söyleyen puandır. Fırında "kazandım" denecek bir an olmadığı için ödül
her 10 saniyede veriliyor ve hep sıfır ya da negatif; yani bir ceza puanı. Formül kısaca şunu söylüyor: sıcaklık
hedeften uzaklaştıkça, enerji harcandıkça ve ısıtıcı sık açılıp kapandıkça ceza artıyor.

```math
r_t = -\left( w_1 \frac{1}{N}\sum_{i} e_{i,t}^2 + w_2 \frac{E_t}{E_{\max}} + w_3 \frac{1}{N}\sum_{i} |u_{i,t} - u_{i,t-1}| \right) - c\,\mathbf{1}\left[\max_i T_{i,t} > 950\,^\circ\mathrm{C}\right]
```

| Terim | Ağırlık | Anlamı |
|---|---|---|
| Sıcaklık sapması, e = (T − hedef) / 20 °C, karesi | w₁ = 1 | 10 °C sapma 0,25, 40 °C sapma 4 ceza: büyük düşüşler sert cezalanıyor |
| Enerji | w₂ = 1 (başta 0,2) | Harcanan enerji / tam güçteki enerji |
| Güç değişimi | w₃ = 0,05 | Isıtıcının sürekli açılıp kapanmasını önlemek |
| 950 °C üstü | c = 2 | Aşımın sürdüğü her adım için |

### Reward Tasarımında Aldığım Dersler

- **Bölümün ne zaman bittiği de ödülün parçası.** Sınır aşılınca bölüm bitseydi, ödül hep negatif olduğu için erken
  bitirmek kârlı olurdu: tam güç veren basit bir kural bölümü erken bitirip −700 alırken düzgün çalışan PID −886
  alıyor. Bu yüzden sınır aşımı bölümü bitirmiyor, her adım cezalanıyor.
- **Enerji ağırlığı beklediğim gibi davranmadı.** w₂'yi büyütünce enerjinin azalmasını bekliyordum; enerji neredeyse
  değişmedi (674–687 kWh), ama sıcaklık takibi iyileşti (w₂ = 0'da 30,1, w₂ = 1'de 22,1 °C). Son ayarda w₂ = 1 kullandım.
- **Güç değişimi cezasını kaldırınca titreşim artmadı;** ajan bir seviyeyi 30 saniye tuttuğu için zaten düşüktü.

## Q-Learning Algoritması

Q-tablosunu bir kopya kağıdı gibi düşünebilirsiniz: her durumda her seçeneğin ne kadar iyi olduğunu yazan bir tablo.
Ajan bir seçeneği deneyip cezasını görünce o hücredeki sayıyı biraz düzeltiyor; binlerce denemeden sonra tablo her
durumda en iyi seçeneği gösteriyor. Düzeltme klasik Q-Learning formülüyle yapılıyor; ajan 30 saniyede bir karar
verdiği için 3 adımın ödülü toplanıyor (k = 3):

```math
Q(s,a) \leftarrow Q(s,a) + \alpha(s,a)\left[R + \gamma^{k} \max_{a'} Q(s',a') - Q(s,a)\right]
```

Ajan hep en iyi bildiğini seçseydi hiç denemediği seçenekleri öğrenemezdi; bu yüzden ε olasılıkla rastgele bir seçenek
deniyor (epsilon-greedy). Kod: `src/furnace_rl/agents/q_table.py`.

### Hiperparametreler

| Parametre | Değer | Notum |
|---|---|---|
| Öğrenme oranı (α) | 0,5 → 0,02 | Hücre ne kadar çok güncellendiyse o kadar küçük adımla düzeltiliyor |
| İndirim faktörü (γ) | 0,99 | Yaklaşık 17 dakika ilerisini hesaba katıyor |
| Keşif oranı (ε) | 0,3 → 0,02 | Daha fazla keşif (0,5) sonucu kötüleştirdi |
| Başlangıç Q değeri | −5 | Ödüller negatif; 0 olsaydı denenmemiş seçenekler en iyi görünürdü |
| Bölüm sayısı | 5000 | 3,6 milyon adım; 3 farklı seed ile tekrarlandı |

## Eğitim Süreci

Her bölüm rastgele bir parti takvimiyle 2 saatlik bir fırın çalışması. Ajan 5000 bölüm boyunca dener ve tablosunu
günceller; her 50 bölümde bir 5 doğrulama senaryosunda denenir ve en iyi tablo saklanır. Aynı eğitim 3 farklı seed
(rastgeleliğin başlangıç değeri) ile tekrarlandı ki sonucun tesadüf olmadığı görülsün.

**PID**, fabrikalarda en çok kullanılan otomatik kontrol yöntemidir. Hiçbir şey öğrenmez; sıcaklık hedeften ne kadar
uzaksa o kadar güç veren sabit bir kuraldır. Ayarlarını 90 kombinasyonu deneyerek seçtim (`src/furnace_rl/baselines/pid.py`).

## Vize Sonuçları

### Öğrenme eğrisi

![Öğrenme eğrisi](results/figures/e2_rmse.png)

Başta tablo rastgele olduğu için sapma 172 °C. Ajan ilk birkaç yüz bölümde hızla iyileşiyor (500. bölümde 32 °C) ve
eğitimin sonunda 15 °C civarına iniyor. Üç seed birbirine çok yakın, yani öğrenme kararlı; ama kesikli çizgideki PID'in
(11,9 °C) altına inmiyor.

### Q-Learning ve PID karşılaştırması

Eğitimde hiç kullanılmayan 20 test senaryosunda. **Ortalama sapma (RMSE)**, sıcaklığın hedeften ortalama kaç derece
uzak kaldığı; küçük olan iyi.

| Metrik | PID | Q-tablosu (3 seed) |
|---|---|---|
| Ortalama sapma (RMSE) | **19,2 °C** | 22,4 ± 1,0 °C |
| En büyük düşüş | **68,4 °C** | 70,9 °C |
| Aşma (hedefin üstüne çıkma) | **16,1 °C** | 27,6 °C |
| Enerji | 690 kWh | **686 kWh** |
| Isıtıcı titreşimi | 0,052 | **0,028** |
| 950 °C ihlali | 0 | 0 |

Q-tablosu PID'i geçemedi. Buna karşılık aynı enerjiyi harcıyor, ısıtıcıyı yarı yarıya daha az oynatıyor ve güvenlik
sınırını hiç aşmıyor.

### Öğrenilen politika

![Öğrenilen politika](results/figures/politika_b1.png)

Tablolu Q-Learning'in güzel yanı, öğrenilenin doğrudan okunabilmesi. Şekil, 1. bölgenin tablosunda her durumda seçilen
gücü gösteriyor. Ağır yük altında ve hedefin çok altındayken tam güç veriyor; mantıklı. Ama yüksüz ve hedefteyken gücü
**0**'a çekiyor, biraz soğuyunca **0,4**'e çıkıyor; 0,2 seviyesi varken onu seçmiyor ve sıcaklık salınıyor. Sebebi,
ajanın ısıtıcının o anki gücünü görmemesi: "hedefte ve yüksüz" durumu hem fırın sakinken hem de parti yeni çıkıp
ısıtıcı hâlâ güçlü çalışırken görülüyor. Tablo ikisini ayırt edemediği için ikisine de 0 cevabını öğrenmiş. 2. ve 3.
bölgede ise sıcaklığı sabit tutan güç (yaklaşık 0,32 ve 0,39) gerçekten iki seviyenin arasında kalıyor; PID bu ara
değerleri tam verebiliyor.

Özetle PID'i geçememesinin üç sebebi var:

1. **Kaba ızgara:** 2. ve 3. bölgede doğru güç iki seviyenin arasında kalıyor.
2. **Isıtıcının gerçek gücü tabloda yok:** Ajan ısıtıcının zaten güçlü çalıştığını bilmiyor; parti çıkınca sıcaklık
   hedefin üstüne çıkıyor.
3. **Önizleme kullanılamadı:** "Parti yaklaşıyor" durumu tabloda çok seyrek görülüyor; ajan partiyi önceden görüp
   fırını hazırlamayı öğrenemedi.

İlk iki sebep, finalde derin RL'ye geçmemin ana gerekçesi oldu.

### Diğer deneyler

| Deney | Sonuç |
|---|---|
| Sensör gürültüsü 0 → 5 °C | Q-tablosu PID'den daha çok etkileniyor (5 °C'de 26,0'a karşı 20,3 °C) |
| Tek ağır parti (1500 kg) | Q-tablosu PID'den iyi (19,2'ye karşı 21,0 °C): hemen tam güce geçiyor |
| Yavaş bant | Q-tablosu kötü: hedefte uzun süre durmak gerekince salınım baskın |
| Gelecek parti bilgisi olmadan eğitim | Sonuç değişmedi (24,0'a karşı 24,1 °C) |

# Final: Gerçekçi Vardiya ve Derin RL (TD3)

Vizede fırın, partilerin sürekli geldiği 2 saatlik bir çalışmayla benzetiliyordu. Gerçek fabrikada ise fırın günü
vardiyalarla, molalarla ve iş olmayan zamanlarla geçiyor; bu sırada harcanan enerji de önemli. Finalde iki şeyi
değiştirdim: simülasyonu gerçek bir fabrika gününe yaklaştırdım ve vizede bulduğum sorunları çözmek için derin RL
kullandım. Ayrıntılı araştırma notları: [docs/05_final_gercekci_calisma.md](docs/05_final_gercekci_calisma.md).

## Gerçek fırınlar nasıl çalışıyor?

Sayıları uydurmamak için kaynaklara baktım:

| Bulgu | Kaynak |
|---|---|
| Isıl işlem tesislerinde fırınlar çoğunlukla sürekli açık; hafta içi 3, hafta sonu 2 vardiya | Chalmers Üniversitesi tezi |
| Partiler arasındaki uzun boş bekleme, gözden kaçan önemli bir verimsizlik | ABD Enerji Bakanlığı proses ısıtma kılavuzu |
| Boştaki fırının ısıtıcısını kapatıp üretimden önce doğru anda tam güçle ısıtmak, boşta enerjiyi en aza indiriyor | Benedikt vd., arXiv:1910.07501 |
| 7,5 saati aşan çalışmada 1 saat ara dinlenmesi | 4857 sayılı İş Kanunu, madde 68 |

## Simülatöre eklenenler

| Gerçek hayat | Simülatörde |
|---|---|
| Vardiya | Bir bölüm = 8 saatlik vardiya (30 saniyelik 960 adım) |
| Yemek molası | 3,5–4,5. saatlerde başlayan 1 saatlik mola: yeni parti gelmez |
| İş yok | Vardiyaların yarısında 30–120 dakikalık boşluk |
| Hafta sonu sonrası | Vardiyaların %15'i soğuk fırınla (60–250 °C) başlar, üretim 2,5 saat sonra başlar |
| Üretim planı önceden bilinir | Ajan "üretime kaç dakika kaldı" ve "üretimin bitmesine kaç dakika kaldı" bilgisini görür |

Fırın boştayken soğuyabilir; önemli olan üretim yeniden başladığında hedefte olması. Bu yüzden sıcaklık cezası yalnızca
**gerekli** bölgelerde işliyor: üretim sürüyorsa bütün bölgeler, sürmüyorsa yalnızca içinde ya da önünde hâlâ parti
olan bölgeler. Enerji her zaman cezalanıyor.

## Neden TD3?

TD3 (Twin Delayed DDPG), sürekli aksiyonlar için geliştirilmiş bir derin RL yöntemi. İki sinir ağı var: **aktör** hangi
gücün verileceğine karar veriyor, **eleştirmen** bu kararın ne kadar iyi olduğunu tahmin ediyor. Eleştirmenin fazla
iyimser tahminler yapmasını önlemek için iki eleştirmen kullanıp küçüğünü alıyor ("twin"), aktörü daha seyrek
güncelliyor ("delayed").

Vizedeki iki sorunu doğrudan çözüyor:

- **Kaba ızgara yok:** Ajan 6 seviyeden birini değil, 0 ile 1 arasında istediği gücü veriyor.
- **Her şeyi görüyor:** Tablo için 2 bilgiye indirmek zorunda kaldığım state'in tamamını, 32 sayıyı görüyor. Isıtıcının
  gerçek gücü, gecikmedeki komut ve vardiya planı bunların içinde.

Uygulamada Stable-Baselines3 kütüphanesini kullandım (`src/furnace_rl/agents/td3.py`). Ağlar 256'şar nöronlu iki
katmandan oluşuyor; eğitim 600 000 adım, yani 625 vardiya sürüyor.

## Karşılaştırdığım dört yöntem

| | PID | PID + mola kuralı | Q-tablosu (vize) | TD3 (final) |
|---|---|---|---|---|
| Öğrenir mi | Hayır | Hayır | Evet | Evet |
| Gördüğü bilgi | Sıcaklık hatası | Hata + üretim planı | Bölge başına 2 bilgi | 32 sayının tamamı |
| Aksiyon | Sürekli | Sürekli | 6 seviye | Sürekli |
| Ayarlanan sayı | 3 | 4 | 1 800 | yaklaşık 230 000 |
| Kararı okunabilir mi | Evet | Evet | Tablodan okunuyor | Hayır |

**Mola kuralı:** Bölge gerekli değilken ısıtıcıyı kapatıyor; üretime kalan süre "tam güçte ısınma süresi + pay"a
inince yeniden ısıtıyor. Kaynaktaki makalenin önerdiği en iyi kontrolün basit bir kural hali. Payı doğrulama
vardiyalarında 60 dakika olarak seçtim.

## Ödülü üç turda geliştirdim

Ödül vizedeki terimlerle aynı. 1. turdan sonra TD3'ün hedefi çok aştığını ve mola bitince fırını geç ısıttığını
gördüm, bu yüzden iki terim ekledim:

| Tur | Hedefi aşma cezası | Üretimden önce hazır olma cezası | Öğrenme hızı |
|---|---|---|---|
| 1 | Aşağıda kalmakla aynı | Yok | 3·10⁻⁴ |
| 2 | 2 kat | Üretimden 15 dk önce başlar | 3·10⁻⁴ |
| 3 | 3 kat | Üretimden 15 dk önce başlar | 1·10⁻⁴ (dalgalanmayı azaltmak için) |

## Final Sonuçları

Eğitimde hiç kullanılmayan 20 test vardiyasında, Q-tablosu ve TD3 için 3 seed'in ortalaması:

| Yöntem | Sapma (RMSE) | En büyük düşüş | Hedefi aşma | Üretim başında sapma | Boşta enerji |
|---|---|---|---|---|---|
| PID | **18,3 °C** | 82,4 °C | **18,9 °C** | **1,3 °C** | 578 kWh |
| PID + mola kuralı | 18,4 °C | 82,4 °C | 18,9 °C | 1,5 °C | **537 kWh** |
| Q-tablosu | 20,8 ± 0,4 °C | 81,0 °C | 34,2 °C | 7,6 °C | 568 kWh |
| TD3 1. tur | 20,2 ± 0,7 °C | **71,3 °C** | 64,0 °C | 18,1 °C | 543 kWh |
| TD3 2. tur | 20,9 ± 2,5 °C | 72,2 °C | 53,3 °C | 10,4 °C | 553 kWh |
| TD3 3. tur | 20,1 ± 1,5 °C | 72,0 °C | 66,3 °C | 14,7 °C | 568 kWh |

![Final karşılaştırma](results/figures/final_karsilastirma.png)

- **Partiye en iyi TD3 tepki veriyor.** En büyük düşüş her turda 71–72 °C; PID'de 82 °C. Q-tablosunun kaba ızgara
  sorunu çözüldü.
- **İyi bir TD3 modeli PID'i geçebiliyor.** 2. turun seed 1'i 17,4 °C sapmayla PID'in (18,3 °C) altında ve 20
  vardiyanın 14'ünde daha iyi. Ama aynı ayarla eğitilen diğer seed'ler 22–23 °C'de kaldı; ortalamada PID önde.
- **TD3'ün zayıf yanları:** Hedefi PID'den çok daha fazla aşıyor ve mola bitince fırını tam hazırlayamıyor. Hazırlık
  cezası bu hatayı 18,1'den 10,4 °C'ye indirdi ama PID'in 1,3 °C'sine yaklaşamadı.
- **En kolay enerji tasarrufu basit kuraldan geldi.** Mola kuralı sıcaklığı bozmadan boşta enerjiyi %7 azalttı.
- **Güvenlik:** PID'ler ve 2. tur TD3 950 °C'yi hiç aşmadı. 3. turun bir seed'i soğuk başlangıçlarda sınırı aştı.

### Öğrenme eğrileri

![Final öğrenme eğrileri](results/figures/final_ogrenme.png)

Üç tur da ilk 300 000 adımda hızla iyileşiyor, sonra 25 °C civarında yataylaşıyor. 2. ve 3. turda üretim başındaki
sapma daha hızlı düşüyor; hazırlık cezası işe yarıyor.

### Bir vardiyada ne oluyor?

![Örnek vardiya](results/figures/final_vardiya.png)

Soğuk başlangıç, yemek molası ve boş bekleme içeren bir test vardiyası. Gri alanlarda üretim yok. İki şey dikkat çekiyor:

- **TD3 sıcaklığı hedefin biraz üstünde tutuyor.** Parti girince sıcaklık bu tampon sayesinde fazla düşmüyor: 3,4.
  saatteki partide PID 715 °C'ye inerken TD3 750 °C civarında kalıyor. Bunu kimse öğretmedi, ajan kendisi buldu.
  Bedeli, hedefi aşma ölçütünün büyümesi.
- **Soğuk başlangıçta TD3 fırını aşırı ısıtıyor (900 °C).** O sırada üretim olmadığı için sıcaklık cezası yok; ajan
  yalnızca enerji bedeli ödüyor.

### Ödül turlarından öğrendiğim

| | Aşma, normal vardiya | Aşma, soğuk başlangıç |
|---|---|---|
| TD3 1. tur | 64,2 °C | 63,3 °C |
| TD3 2. tur | 42,9 °C | 84,5 °C |
| TD3 3. tur | 42,8 °C | 136,7 °C |

Aşma cezası normal vardiyalarda işe yaradı: aşma %33 azaldı. Soğuk başlangıçta ise tersine arttı. Sebep iki cezanın
birbirini etkilemesi: hazırlık cezası "üretimden önce hazır ol" diyor, ajan da soğuk fırını erkenden tam güçle
ısıtıyor. O sırada bölge gerekli olmadığı için aşmanın cezası yok. Yani bir ceza terimi yalnızca işlediği anlarda
etkili; bunu ancak sonuçları vardiya türüne göre ayırınca görebildim.

### Neden TD3 PID'i ortalamada geçemedi?

1. **Ödül ile ölçüt uyuşmuyor:** Sıcaklık cezası yalnızca gerekli anlarda işliyor, aşma ölçütü bütün vardiyayı
   kapsıyor.
2. **Tampon stratejisi:** Hedefin üstünde beklemek düşüşleri azaltıyor ama sürekli bir sapma yaratıyor.
3. **Seed'e bağımlılık:** Aynı ayarla eğitilen modeller arasında 6 °C'ye varan fark var.
4. **PID için kolay bir sistem:** Fırın neredeyse doğrusal ve ölü zaman kısa; PID'in en iyi çalıştığı durum bu.

Bir sonraki adım olarak güvenlik sınırını ödül yerine bir aksiyon filtresiyle zorlamayı ve PID'in çıkışına küçük
düzeltmeler ekleyen bir RL ajanı (residual RL) denemeyi öneriyorum.

## Karşılaştığım Zorluklar

- **Tabloyu ne kadar küçültmeli (vize):** Büyük tablo öğrenilemedi, küçük tablo ince kontrol yapamıyor.
- **Simülatörü ayarlamak:** İlk ayarlarda problem çok kolaydı, gücü azaltınca bu kez fırın yetersiz kaldı.
- **Soğuk başlangıçta PID'in takılması (final):** PID'in integral terimi soğuk fırında büyük bir eksi değere kilitlenip
  ısınmayı engelliyordu; integrali denge gücüyle başlatarak çözdüm.
- **Uzun eğitimler:** Bir TD3 turu 5,5 saat sürüyor; bilgisayar uykuya geçince eğitim duruyordu.
- **Sonucun PID'in gerisinde kalması:** Her iki aşamada da sonucu olduğu gibi yazdım.

## Terimler (basitçe)

| Terim | Anlamı |
|---|---|
| Ajan | Karar veren program; burada ısıtıcıları yöneten |
| State / aksiyon / ödül | Ajanın baktığı bilgi / yaptığı seçim / aldığı puan |
| Q-tablosu | Her durumda her seçeneğin ne kadar iyi olduğunu tutan tablo |
| TD3 | Aktör ve eleştirmen sinir ağlarıyla sürekli aksiyon öğrenen derin RL yöntemi |
| Bölüm (episode) | Baştan sona bir deneme; vizede 2 saatlik çalışma, finalde 8 saatlik vardiya |
| PID | Fabrikalarda yaygın, öğrenmeyen klasik kontrol yöntemi |
| Ölü zaman | Komuttan sonra hiçbir etkinin görülmediği süre (30 s) |
| Önizleme | Gelecek partinin 10 dakika önceden bilinmesi |
| RMSE | Sıcaklığın hedeften ortalama uzaklığı; küçük olan iyi |
| Seed | Rastgeleliğin başlangıç değeri |

## Proje Yapısı

```
├── configs/                  ayarlar (vize ve final ortamları, PID, test vardiyaları)
├── src/furnace_rl/
│   ├── envs/furnace_env.py   fırın simülatörü (gymnasium.Env), vardiya düzeni
│   ├── envs/scenarios.py     parti takvimi ve vardiya üretimi
│   ├── agents/q_table.py     Q-tablosu (vize)
│   ├── agents/td3.py         TD3 (final)
│   └── baselines/pid.py      PID ve mola kurallı PID
├── scripts/                  deney, grafik ve animasyon betikleri
├── tests/                    24 test
├── docs/                     tasarım ve araştırma notları
└── results/                  eğitilmiş modeller, sonuç tabloları, şekiller
```

## Sınırlamalar

- Simülatör parametreleri gerçek bir fırından değil, kalibrasyondan geliyor.
- TD3'ün 600 000 adımlık eğitimi gerçek fırında yaklaşık 625 vardiya eder; doğrudan gerçek fırında eğitilemez.
- Güvenlik sınırı ödülde yumuşak bir ceza; bazı modellerde aşıldı.

## Sonuç

Vizede tablolu Q-Learning fırını yönetmeyi öğrendi ama PID'i geçemedi; nedenleri kaba güç seviyeleri ve tablonun
ısıtıcının gerçek gücünü görmemesiydi. Finalde derin RL (TD3) bu iki sorunu çözdü: partiye bütün yöntemlerden iyi
tepki veriyor ve en iyi modeli ortalama sapmada PID'i geçiyor. Ama sonuç seed'e çok bağlı ve hedefi aşma ile üretime
hazır olmada PID hâlâ daha güvenilir.

En çok şunu öğrendim: tablolu yöntemde algoritma kadar **state tasarımı**, derin RL'de ise algoritma kadar **ödül
tasarımı** önemli. Ödüle eklediğim her terim ajanın davranışını değiştirdi, ama her zaman beklediğim yönde değil.
