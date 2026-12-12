[English version → README.md](README.md)

# Hesap Koruma AI: Kademeli Dolandırıcılık ve Hesap Ele Geçirme Tespiti (Araştırma Prototipi)

Finansal işlemleri ve giriş oturumlarını gerçek zamanlı puanlayıp **kademeli ve insan denetimli** bir savunma kararı üreten makine öğrenmesi prototipi: *izin ver*, *ek doğrulama iste* veya *dondur + insan incelemesi*.

> **Uyarı:** Bu bir **araştırma prototipidir**, üretim sistemi değildir. Gerçek kullanım için bağımsız güvenlik denetimi, mevzuat uyumu (KVKK, bankacılık düzenlemeleri) ve insan inceleme ekibi gerekir. Hesap ele geçirme (ATO) bölümü **simüle edilmiş veriyle** çalışır ve gerçek dünya başarısını ölçmez.

## Tasarım kararları (ve nedenleri)

İlk fikir "saldırı sırasında şifreyi otomatik değiştirip yeni şifreyi kullanıcıya göndermek"ti. Analiz bunun güvensiz olduğunu gösterdi ve tasarım değiştirildi:

| İlk fikir | Sorun | Bu projedeki tasarım |
|---|---|---|
| Şifreyi otomatik değiştir | Saldırgan bunu kasten tetikleyip meşru kullanıcıları dışarıda bırakabilir | **Kademeli** müdahale; erişim kimlik doğrulamasıyla geri verilir |
| Yeni şifreyi bildirimle gönder | Telefon/e-posta ele geçirildiyse şifre saldırgana gider | Şifre **asla gönderilmez**; kullanıcı kendi şifresini belirler |
| Sistem kendini kilitlesin | Toplu kilitleme saldırgana hizmet reddi (DoS) hediyesidir | Saldırı dalgasında yalnızca **riskli oturumlar** sertleşir, herkes kilitlenmez |
| Tam otomatik karar | Yanlış alarm pahalıdır | En yüksek riskli kademede **insan incelemesi** |

## Nasıl çalışır?

```
İşlem özellikleri ──► 3 model topluluğu ──► skor ──► kalibrasyon ──► sahtekârlık olasılığı ─┐
(GB, RF, ExtraTrees)                                                                        ├─► birleşik risk ──► maliyet bazlı karar
Giriş/oturum sinyalleri ──► ATO modeli ─────────────────────────────────────────────────────┘
                                                                                             │
Saldırı dalgası izleme (10 dk pencere) ──► sistem seviyesi "dalga modu" (kademeler sertleşir)◄┘
```

**Karar kuralı (karar teorisi):** Her işlem için bir aksiyonun beklenen faydası `P(sahtekârlık) × tutar × engelleme_olasılığı − P(normal) × müdahale_maliyeti` ile hesaplanır ve en yüksek faydalı aksiyon seçilir. Böylece büyük işlemlerde daha düşük şüphe bile müdahale ettirir, küçük ve düşük riskli işlemlere dokunulmaz.

## Veri

- **İşlem verisi (gerçek):** [Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284.807 işlem, 492 sahtekârlık (%0,173). Sütunlar anonimdir (V1-V28). **Veri bu depoya dahil değildir.**
- **Giriş/oturum verisi (SİMÜLE):** Gerçek giriş verisi bankalara ve çevrimiçi servislere aittir, kamuya açık değildir. 12 sinyal (yanlış şifre, yeni cihaz, imkânsız seyahat hızı, IP itibarı vb.) simüle edildi; simüle saldırganların %35'i normal kullanıcı gibi davranan "sinsi" saldırgandır.

## Değerlendirme yöntemi

- **Zamana göre bölme:** Eğitim ilk %60, doğrulama sonraki %20, test en yeni %20 (gelecek geçmişten tahmin edilir).
- Eşikler ve kalibrasyon **yalnızca doğrulama** setinde belirlenir; test seti sadece ölçüm içindir.
- Ana ölçüt **PR-AUC** (veri %99,8 normal olduğundan doğruluk yanıltıcıdır).
- Test setinde yalnızca **75** sahtekârlık olduğu için %95 bootstrap güven aralıkları raporlanır.

## Sonuçlar (gerçek veri, test seti)

### Modeller

| Model | PR-AUC | %95 aralık |
|---|---|---|
| Gradient Boosting | 0,780 | 0,697 - 0,876 |
| Random Forest | 0,813 | 0,725 - 0,901 |
| Extra Trees | 0,802 | - |
| Isolation Forest (denetimsiz) | 0,033 | - |
| **Topluluk (GB+RF+ET eşit ağırlık)** | **0,809** | **0,731 - 0,896** |

Aralıklar neredeyse tamamen üst üste bindiği için **hiçbir model diğerinden üstün ilan edilmemiştir**. "En iyi" ağırlıklar doğrulamada eşit ağırlığı belirgin biçimde geçmezse (burada 0,776 ve 0,771) sistem otomatik olarak eşit ağırlığa döner. Denetimsiz model bu veride işe yaramadı ve ağırlığı sıfır oldu. Karşılaştırma için: aynı Gradient Boosting modeli rastgele bölmeyle 0,801 alıyor.

**Kalibrasyon:** Doğrulama setinde 5 katlı çapraz doğrulamayla izotonik regresyon seçildi (test log-loss 0,00243; basit Platt yönteminde 0,00277). En riskli dilimde (işlemlerin en şüpheli %0,15'i) tahmin edilen ve gerçekleşen sahtekârlık oranı örtüşüyor (%69,4 ve %69,4). Orta dilimlerde çok az sahtekârlık bulunduğundan o rakamlar fazla yorumlanmamalıdır.

### Kademeli kararlar (maliyet bazlı)

| Kademe | İşlem | Sahtekârlık | İsabet |
|---|---|---|---|
| İzin ver | 56.615 | 15 | - |
| Ek doğrulama | 289 | 6 | %2,1 |
| Dondur + insan incelemesi | 58 | 54 | %93,1 |

- Müdahale edilen sahtekârlık: **60 / 75 (%80,0)**; kaçan: 15 (toplam tutar 2.398, tüm sahtekârlık değerinin yaklaşık %31'i).
- Gereksiz ek doğrulama: 283 normal işlem | yanlış dondurma: **4**.
- Tahmini engellenen kayıp 5.129, müdahale maliyeti 343, **net 4.786**; aynı varsayımlarla önceki bütçe tabanlı kademelerin neti 1.607.

> Maliyet ve engelleme oranları **varsayımdır** (betikte `AYARLAR` bölümünden değiştirilebilir). Bu varsayımlarla ek doğrulama kademesi kabaca başa baş durumdadır; değerin neredeyse tamamı dondurma kademesinden gelir.

![İşlem sonuçları](results/grafik_islem.png)

### Dayanıklılık testleri

**Zamanda kayan ölçüm** (4 ardışık zaman dilimi; her dilim yalnızca öncesindeki veriyle eğitilmiş modelle test edilir):

| Dilim | İşlem | Sahtekârlık | PR-AUC (yeniden eğitilen) | PR-AUC (bir kez eğitilen) |
|---|---|---|---|---|
| 1 | 35.601 | 94 | 0,795 | 0,795 |
| 2 | 35.601 | 35 | 0,746 | 0,737 |
| 3 | 35.601 | 56 | 0,841 | 0,812 |
| 4 | 35.601 | 38 | 0,734 | 0,724 |
| **Ortalama ± std** | | | **0,779 ± 0,042** | **0,767 ± 0,037** |

Yeniden eğitim her dilimde yardımcı oldu (küçük ama tutarlı). Özellik kayması (PSI, ilk %50 ile son %12,5 arası): V14 0,073, V4 **0,250**, V12 0,094, V17 0,070, V7 0,162 (0,25 üzeri büyük kayma sayılır). Bu yüzden kayma izleme ve düzenli yeniden eğitim gerekir.

**Kaçınma (evasion) stres testi** (model ve eşikler sabit; yalnızca test setindeki saldırılar değiştirilir):

| Senaryo | Yakalanan | Sistemden geçen saldırı tutarı |
|---|---|---|
| Değişiklik yok | %80,0 | %31,0 |
| Taklit, alfa = 0,3 | %81,3 | %31,4 |
| Taklit, alfa = 0,5 | %69,3 | %35,4 |
| Taklit, alfa = 0,7 | %36,0 | %56,5 |
| Tutar parçalama (k = 2...20) | %81,3 - %82,7 | yaklaşık %31 |

Sistem hafif taklide dayanıyor, alfa = 0,5'te zayıflıyor, 0,7'de çöküyor. Tutar parçalamanın etkisi yok, çünkü işlem bazlı model tutara neredeyse hiç bakmıyor; parçalamaya asıl savunma hesap bazlı sıklık (velocity) özellikleridir ve bu veri seti onları sağlayamaz. Buradaki taklit, anonim özelliklerin basit doğrusal kaydırılmasıdır; yani gerçek saldırgan yeteneğini değil modelin hassasiyetini ölçer.

**Arıza politikası** (ana model test işlemlerinin rastgele %30'unda, yani 17.127 işlemde devre dışı; içinde 21 sahtekârlık):

| Politika | Yakalanan | Rahatsız edilen normal müşteri | Net |
|---|---|---|---|
| Ana model (kesinti yok, referans) | 18 / 21 | 87 (%0,5) | 3.262 |
| Hepsine izin ver (fail-open) | 0 / 21 | 0 | 0 |
| Hepsini doğrula (fail-closed) | 21 / 21 | 17.106 (%100) | -13.456 |
| Büyük tutar kuralı (>= 1127) | 1 / 21 | 119 (%0,7) | 1.085 |
| **Yedek model** (lojistik regresyon, 8 özellik, PR-AUC 0,691) | 18 / 21 | 90 (%0,5) | 2.904 |

Basit bir yedek model, kesinti sırasında değerin büyük kısmını koruyor. Kesinti diliminde yalnızca 21 sahtekârlık olduğundan rakamlar yön göstericidir.

![Dayanıklılık](results/grafik_dayaniklilik.png)

### Hesap ele geçirme + sistem seviyesi kill switch (SİMÜLASYON)

- ATO modeli PR-AUC (simüle veri): 0,880. Giriş ve işlem skorlarını birleştirme: basit formül 0,891, **öğrenilmiş birleşim 0,942**.
- Birleşik kademeler: 193 simüle saldırı oturumunun 189'una müdahale (%97,9); dondurma kademesindeki 149 oturumun 143'ü saldırı (%96,0).
- Saldırı dalgası simülasyonu (149 saldırı oturumu): dalga modu yokken **%89,8**, varken **%94,3** engelleme. Bedeli: dalga sırasında 2 normal oturum fazladan donduruldu (tüm gün 1 yerine 4).

![ATO ve kill switch](results/grafik_ato_killswitch.png)

> Bu rakamlar mimarinin tasarlandığı gibi çalıştığını gösterir. Sinyallerin önem sırası simülatörün nasıl yazıldığına bağlıdır, gerçek dünya bulgusu değildir.

## Açıklanabilirlik

Her kararla birlikte en etkili 3 neden üretilir (özellik nötrleştirme yöntemi). ATO oturumlarında çıktı okunabilirdir, örneğin: *"girişten kısa süre sonra transfer; kötü itibarlı IP adresi; imkânsız seyahat hızı"*. Kart işlemlerinde nedenler anonim özellik kodlarıdır (V14 baskın); müşteriye okunabilir hale gelmesi için anonim olmayan bir veri seti gerekir.

## Bilinen sınırlamalar

1. Test setinde yalnızca 75 sahtekârlık var: modeller arası farklar gürültü sınırları içindedir.
2. Veri seti 2013 tarihli, iki günlük ve Avrupa kartlarına ait; güncel dolandırıcılık örüntülerini temsil etmez.
3. Özellikler anonimdir; hesap/kart bazlı geçmiş (işlem sıklığı, kişisel harcama alışkanlığı) kurulamaz. Parçalama saldırılarına asıl savunma budur.
4. ATO modülü simülasyondur, gerçek giriş verisiyle doğrulanmamıştır.
5. Maliyet ve engelleme oranları varsayımdır.
6. Kaçınma testleri basittir (taklit, parçalama); tam bir saldırgan modeli değildir.
7. Gerçek kullanım için bağımsız güvenlik denetimi, gizlilik/mevzuat uyumu, insan inceleme süreçleri ve sürekli izleme gerekir.
8. Kod yorumları ve ekran çıktıları şu an Türkçedir (İngilizce sürüm planlanmaktadır).

## Nasıl çalıştırılır?

Herkese açık Kaggle notebook'u: [Kaggle'da aç](https://www.kaggle.com/code/yigitruzgardilek/account-protection-ai-v5)
1. [Kaggle](https://www.kaggle.com)'da yeni bir Notebook aç.
2. **Add Input** ile "Credit Card Fraud Detection" (mlg-ulb) veri setini ekle.
3. `fraud_detection_v5.py` içeriğini bir hücreye yapıştırıp çalıştır (yaklaşık 2-3 dakika, GPU gerekmez).
4. Çıktılar (grafikler ve `rapor_v5.txt`) `/kaggle/working` altına kaydedilir.

Veri seti eklenmemişse betik aynı yapıda sahte veri üretir ve bunu açıkça belirtir.

## Yol haritası

- Hesap/kart bazlı davranış özellikleri (işlem sıklığı, kişisel normdan sapma): hesap kimliği içeren bir veri setiyle
- Giriş modülünü simüle veri yerine büyük bir kamuya açık giriş veri setiyle karşılaştırmak
- Maliyet duyarlılık analizi (maliyet varsayımları değişince kararlar nasıl değişir)
- Etkileşimli demo, İngilizce kod/yorumlar, paketleme ve testler
- Kaymaya bağlı otomatik yeniden eğitim ve analist geri bildirim döngüsü

## Atıf

İşlem verisi: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson ve Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE SSCI, 2015. Veri, Worldline ve ULB Machine Learning Group iş birliğiyle toplanmıştır.

## Lisans

MIT (bkz. `LICENSE`).
