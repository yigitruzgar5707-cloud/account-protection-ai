# ======================================================================
# DOLANDIRICILIK + HESAP ELE GEÇİRME TESPİT SİSTEMİ  -  v5 (Kaggle)
#  A) Daha güçlü model (zamana göre bölme, ayar taraması, 3 model topluluğu)
#  B) Kademeler KARAR TEORİSİYLE yeniden tasarlandı (olasılık + tutar + maliyet)
#  C) Hesap ele geçirme modülü + birleşik risk + sistem seviyesi kill switch
#  v5 EKLERİ: zamanda kayan ölçüm + veri kayması (drift) | kaçınma (evasion) stres testi
#             arıza politikası + yedek model | karar nedenleri (açıklanabilirlik)
#             kalibrasyon seçimi (çapraz doğrulama) | 4. model (Extra Trees)
# Veri: "Credit Card Fraud Detection" (mlg-ulb) -> creditcard.csv
# Kaggle'da yapıştır ve çalıştır. Çıktılar /kaggle/working içine kaydedilir.
# ======================================================================
import os, glob, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import (IsolationForest, HistGradientBoostingClassifier,
                              RandomForestClassifier, ExtraTreesClassifier)
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, brier_score_loss
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
SEED = 42
rng = np.random.default_rng(SEED)
CIKTI = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
T0 = time.time()

# ============================= AYARLAR (istediğin gibi değiştir) =============================
# Maliyet varsayımları (VARSAYIMDIR, gerçek bankada risk ekibi belirler)
ENGEL = {0: 0.0, 1: 0.80, 2: 0.97}      # her aksiyonda saldırının engellenme olasılığı
SURTUNME = {0: 0.0, 1: 1.0, 2: 15.0}    # normal bir müşteriye müdahalenin maliyeti
TUTAR_TABAN = 50.0   # küçük tutarlı saldırı da en az bu kadar zarar sayılır (kart deneme, itibar, takip)
KADEME_AD = ["1-İZİN VER", "2-EK DOĞRULAMA", "3-DONDUR + İNSAN İNCELEMESİ"]
# ===============================================================================================

def bolum(b): print("\n" + "=" * 72 + f"\n{b}\n" + "=" * 72)

class Kuyruk:
    """Skoru 'kuyruk skoruna' çevirir: en uç %0.1'lik farkları da ayırt eder (0-1 arası)."""
    def __init__(self, ref):
        self.ref = np.sort(np.asarray(ref)); self.n = len(self.ref)
    def __call__(self, s):
        r = np.searchsorted(self.ref, s, side="right") / self.n
        return -np.log10(1 - r + 1.0 / (self.n + 1)) / np.log10(self.n + 1)

def esikleri_belirle(val_skor, oranlar):
    """oranlar = (ek, dondur, kilit): üst yüzde kaçı o kademeye ve üstüne düşsün."""
    return [float(np.quantile(val_skor, 1 - o)) for o in oranlar]

def kademe_ata(skor, T):
    return sum((skor >= t).astype(int) for t in T)

# ======================================================================
# BÖLÜM 1: VERİ
# ======================================================================
def veri_yukle():
    adaylar = glob.glob("/kaggle/input/**/creditcard.csv", recursive=True) + glob.glob("creditcard.csv")
    if adaylar:
        print(f"[+] Gerçek veri bulundu: {adaylar[0]}")
        return pd.read_csv(adaylar[0]), True
    print("[!] creditcard.csv BULUNAMADI -> aynı yapıda SAHTE veri üretiliyor.")
    print("    (Sonuçlar gerçek değildir. Kaggle'da 'Add Input' ile veri setini ekle.)")
    n = 80000
    y = (rng.random(n) < 0.003).astype(int)
    X = rng.normal(0, 1, (n, 28))
    kayma = np.array([-2.0, 1.5, -2.2, 1.8, -1.2, -0.8, -1.5, 0.5])
    f = np.where(y == 1)[0]
    ince = rng.random(len(f)) < 0.3                       # %30'u "sinsi" saldırı
    X[f, :8] += kayma * np.where(ince, 0.3, 1.0)[:, None] + rng.normal(0, 1.3, (len(f), 8))
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = np.sort(rng.uniform(0, 172800, n))
    df["Amount"] = np.where(y == 1, rng.gamma(2, 120, n), rng.gamma(2, 60, n))
    df["Class"] = y
    return df, False

bolum("BÖLÜM 1: VERİ HAZIRLIĞI")
df, gercek = veri_yukle()
df = df.sort_values("Time").reset_index(drop=True)          # zaman sırası önemli
df["saat"] = (df["Time"] // 3600) % 24
df["gece_mi"] = df["saat"].isin([0, 1, 2, 3, 4, 5]).astype(int)
df["log_tutar"] = np.log1p(df["Amount"])
oz = [c for c in df.columns if c.startswith("V")] + ["log_tutar", "saat", "gece_mi"]
print(f"[+] Satır: {len(df):,} | Sahtekârlık: {df.Class.sum():,} (%{df.Class.mean()*100:.3f})")

# (A) ZAMANA GÖRE BÖLME: geçmişte eğit, geleceği test et (gerçek hayata en yakın yöntem)
n = len(df); i1, i2 = int(n * .6), int(n * .8)
egt, dog, tst = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
for ad, p in [("Eğitim", egt), ("Doğrulama", dog), ("Test", tst)]:
    print(f"   {ad:<10}: {len(p):>7,} işlem | {int(p.Class.sum()):>4} sahtekârlık")
X_egt, y_egt = egt[oz], egt["Class"]; X_dog, y_dog = dog[oz], dog["Class"]
X_tst, y_tst = tst[oz], tst["Class"]; tutar_tst = tst["Amount"].values

# ======================================================================
# BÖLÜM 2 (A): MODELLER
# ======================================================================
bolum("BÖLÜM 2 (A): MODEL AYARI VE TOPLULUK")
oran = (y_egt == 0).sum() / max(y_egt.sum(), 1)
def agirlik(mod): return np.where(y_egt == 1, oran if mod == "tam" else np.sqrt(oran), 1.0)

denemeler = [  # (öğrenme hızı, yaprak sayısı, l2, ağırlık modu)
    (0.05, 15, 1.0, "karekok"), (0.05, 31, 1.0, "karekok"), (0.10, 15, 1.0, "karekok"),
    (0.10, 31, 0.0, "tam"), (0.05, 15, 1.0, "tam"), (0.10, 63, 5.0, "karekok"),
    (0.03, 31, 1.0, "karekok"), (0.08, 15, 5.0, "tam")]
def gb_egit(c):
    m = HistGradientBoostingClassifier(learning_rate=c[0], max_leaf_nodes=c[1], l2_regularization=c[2],
        max_iter=300, early_stopping=True, n_iter_no_change=20, random_state=SEED)
    return m.fit(X_egt, y_egt, sample_weight=agirlik(c[3]))
print("[+] Gradient Boosting ayar taraması (doğrulama PR-AUC):")
en_iyi, en_iyi_ap, modeller_gb = None, -1, []
for c in denemeler:
    m = gb_egit(c); ap = average_precision_score(y_dog, m.predict_proba(X_dog)[:, 1])
    print(f"   hız={c[0]:<5} yaprak={c[1]:<3} l2={c[2]:<4} ağırlık={c[3]:<8} -> {ap:.3f}")
    if ap > en_iyi_ap: en_iyi, en_iyi_ap, en_iyi_c = m, ap, c
model_gb = en_iyi
print(f"[+] Seçilen: {en_iyi_c} (doğrulama PR-AUC {en_iyi_ap:.3f})")

model_rf = RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=3,
    class_weight="balanced_subsample", max_features="sqrt", n_jobs=-1, random_state=SEED)
model_rf.fit(X_egt, y_egt)
model_if = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(X_egt[y_egt == 0])
model_et = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt",
    class_weight="balanced_subsample", n_jobs=-1, random_state=SEED).fit(X_egt, y_egt)
print(f"[+] Random Forest, Extra Trees ve Isolation Forest eğitildi ({time.time()-T0:.0f} sn)")

ham = {"gb": lambda X: model_gb.predict_proba(X)[:, 1],
       "rf": lambda X: model_rf.predict_proba(X)[:, 1],
       "et": lambda X: model_et.predict_proba(X)[:, 1],
       "if": lambda X: -model_if.score_samples(X)}
ham_dog = {k: f(X_dog) for k, f in ham.items()}
kuyruk = {k: Kuyruk(v) for k, v in ham_dog.items()}          # referans: doğrulama (etiket kullanılmaz)
def model_skorlari(X): return {k: kuyruk[k](ham[k](X)) for k in ham}
sk_dog, sk_tst = model_skorlari(X_dog), model_skorlari(X_tst)

grid = np.arange(0, 1.01, .25)
kombo = [(g, r, e, round(1 - g - r - e, 2)) for g in grid for r in grid for e in grid if g + r + e <= 1.0001]
puan = [average_precision_score(y_dog, g * sk_dog["gb"] + r * sk_dog["rf"] + e * sk_dog["et"] + i * sk_dog["if"])
        for g, r, e, i in kombo]
AG = kombo[int(np.argmax(puan))]
# Güvenlik freni: doğrulamada çok az saldırı var; "en iyi" ağırlık şansa aşırı uyum olabilir.
# En iyi kombinasyon eşit ağırlıklı (GB+RF+ET) topluluğu belirgin (>0.02) geçmiyorsa eşit ağırlık kullan.
ESIT = (1/3, 1/3, 1/3, 0.0)
ap_esit = average_precision_score(y_dog, ESIT[0]*sk_dog["gb"] + ESIT[1]*sk_dog["rf"] + ESIT[2]*sk_dog["et"])
if max(puan) - ap_esit <= 0.02:
    print(f"[+] En iyi ağırlık eşit ağırlığı belirgin geçmedi ({max(puan):.3f} vs {ap_esit:.3f}) -> eşit ağırlık kullanılıyor")
    AG = ESIT
print(f"[+] Topluluk ağırlıkları (doğrulamada seçildi) -> GB {AG[0]:.2f} | RF {AG[1]:.2f} | ExtraTrees {AG[2]:.2f} | Anomali {AG[3]:.2f}")
def topluluk(sk): return AG[0] * sk["gb"] + AG[1] * sk["rf"] + AG[2] * sk["et"] + AG[3] * sk["if"]
s_dog, s_tst = topluluk(sk_dog), topluluk(sk_tst)

print("\n[+] MODEL KARŞILAŞTIRMASI (TEST seti = en yeni %20 zaman dilimi)")
sonuclar = {}
for ad, s in [("Gradient Boosting", sk_tst["gb"]), ("Random Forest", sk_tst["rf"]), ("Extra Trees", sk_tst["et"]),
              ("Anomali (IsoForest)", sk_tst["if"]), ("TOPLULUK", s_tst)]:
    sonuclar[ad] = average_precision_score(y_tst, s)
    print(f"   {ad:<20} PR-AUC: {sonuclar[ad]:.3f} | ROC-AUC: {roc_auc_score(y_tst, s):.3f}")
def boot_ap(y, s, B=200, seed=SEED):
    rr = np.random.default_rng(seed); y = np.asarray(y); v = []
    for _ in range(B):
        i = rr.integers(0, len(y), len(y))
        if y[i].sum() > 0: v.append(average_precision_score(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])
print(f"\n[+] %95 güven aralığı (testte sadece {int(y_tst.sum())} saldırı var -> sonuçlar oynaktır):")
for ad, sk in [("Gradient Boosting", sk_tst["gb"]), ("Random Forest", sk_tst["rf"]), ("TOPLULUK", s_tst)]:
    a_, b_ = boot_ap(y_tst, sk); print(f"   {ad:<20} {a_:.3f} - {b_:.3f}")
# karşılaştırma referansı: v2'deki gibi rastgele bölme
Xr, Xs, yr, ys = train_test_split(df[oz], df["Class"], test_size=0.4, stratify=df["Class"], random_state=SEED)
mr = HistGradientBoostingClassifier(learning_rate=en_iyi_c[0], max_leaf_nodes=en_iyi_c[1],
        l2_regularization=en_iyi_c[2], max_iter=300, random_state=SEED)
mr.fit(Xr, yr, sample_weight=np.where(yr == 1, (yr == 0).sum() / yr.sum() ** 1 if en_iyi_c[3] == "tam"
        else np.sqrt((yr == 0).sum() / yr.sum()), 1.0))
print(f"   (Referans) rastgele bölmeyle aynı GB: PR-AUC {average_precision_score(ys, mr.predict_proba(Xs)[:, 1]):.3f}"
      "  <- v2 ile kıyaslanabilir; zaman bölmesi daha dürüst ve genelde daha düşüktür")

# ======================================================================
# BÖLÜM 3 (B): YENİ KADEMELER
# ======================================================================
bolum("BÖLÜM 3 (B): KARAR TEORİSİ İLE KADEMELER")
# 1) Skoru gerçek sahtekârlık OLASILIĞINA çevir (kalibrasyon, doğrulama setinde)
class Kal:
    def __init__(self, tur): self.tur = tur
    def _f(self, sk):
        sk = np.asarray(sk).reshape(-1)
        if self.tur == "platt": return np.c_[sk * 10]
        if self.tur == "platt2": return np.c_[sk * 10, (sk * 10) ** 2]
        return np.c_[np.log(sk + 0.01)]
    def fit(self, sk, y):
        if self.tur == "iso":
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=1 - 1e-5).fit(np.asarray(sk), y)
        else:
            self.m = LogisticRegression(C=100, max_iter=3000).fit(self._f(sk), y)
        return self
    def p(self, sk):
        if self.tur == "iso": return self.m.predict(np.asarray(sk))
        return self.m.predict_proba(self._f(sk))[:, 1]
print("[+] Kalibrasyon yöntemi seçimi (doğrulama setinde 5 katlı çapraz doğrulama, düşük = iyi):")
yd = y_dog.values; skf = StratifiedKFold(5, shuffle=True, random_state=SEED); kal_puan = {}
for tur in ("platt", "platt2", "log", "iso"):
    gr = Kal(tur).fit(s_dog, yd).p(np.linspace(0, 1, 300))
    if not np.all(np.diff(gr) >= -1e-9): print(f"   {tur:<7} atlandı (tekdüze değil)"); continue
    oof = np.zeros(len(yd))
    for a, b in skf.split(s_dog, yd): oof[b] = Kal(tur).fit(s_dog[a], yd[a]).p(s_dog[b])
    oof = np.clip(oof, 1e-6, 1 - 1e-6); kal_puan[tur] = log_loss(yd, oof)
    print(f"   {tur:<7} log-loss: {kal_puan[tur]:.5f} | Brier: {brier_score_loss(yd, oof):.6f}")
KAL_TUR = min(kal_puan, key=kal_puan.get)
kal = Kal(KAL_TUR).fit(s_dog, yd); olasilik = kal.p
p_tst = olasilik(s_tst)
p_eski = np.clip(Kal("platt").fit(s_dog, yd).p(s_tst), 1e-6, 1 - 1e-6)
print(f"[+] Seçilen kalibrasyon: {KAL_TUR} | TEST log-loss: {log_loss(y_tst, np.clip(p_tst,1e-6,1-1e-6)):.5f} "
      f"(v4 yöntemi: {log_loss(y_tst, p_eski):.5f})")
print("[+] Kalibrasyon kontrolü (test): tahmin edilen olasılık gerçek orana yakın mı?")
sira = np.argsort(-p_tst); N = len(sira)
for ad, a, b in [("en şüpheli %0.15", 0, .0015), ("%0.15 - %0.5", .0015, .005),
                 ("%0.5 - %2", .005, .02), ("geri kalan", .02, 1)]:
    idx = sira[int(N * a):int(N * b)]
    print(f"   {ad:<18} işlem:{len(idx):>6} | tahmin: %{p_tst[idx].mean()*100:6.2f} | gerçek: %{y_tst.values[idx].mean()*100:6.2f}")
# 2) Her işlem için beklenen net faydası en yüksek aksiyonu seç
def karar_ver(p, tutar):
    t = np.maximum(tutar, TUTAR_TABAN)
    F = np.stack([p * t * ENGEL[k] - (1 - p) * SURTUNME[k] for k in range(3)], 1)
    return F.argmax(1)
A = 100.0
p_ek = SURTUNME[1] / (SURTUNME[1] + ENGEL[1] * A)
p_dn = (SURTUNME[2] - SURTUNME[1]) / ((SURTUNME[2] - SURTUNME[1]) + (ENGEL[2] - ENGEL[1]) * A)
print(f"\n[+] Karar kuralı (100 birimlik işlem için): olasılık > %{p_ek*100:.1f} -> ek doğrulama | > %{p_dn*100:.1f} -> dondur")
print("   (Tutar büyüdükçe eşikler düşer: büyük işlemde daha düşük şüphe bile müdahale ettirir.)")
k_tst = karar_ver(p_tst, tutar_tst)

print("\n[+] Bütçe - sonuç değişimi (referans; eşik doğrulamada belirlenir, TEST'te ölçülür):")
print(f"   {'Bütçe':>7} {'Yakalanan saldırı':>18} {'Isabet (precision)':>20} {'Rahatsız edilen normal':>24}")
for b in (0.005, 0.01, 0.015, 0.02, 0.05):
    t = np.quantile(s_dog, 1 - b); m = s_tst >= t
    tp = int(((y_tst == 1) & m).sum()); fp = int(((y_tst == 0) & m).sum())
    print(f"   %{b*100:>5.1f} {tp:>8}/{int(y_tst.sum()):<4} (%{tp/max(y_tst.sum(),1)*100:>4.0f}) "
          f"{'%'+format(tp/max(tp+fp,1)*100,'.1f'):>14} {fp:>18,}")

sonuc = pd.DataFrame({"kademe": k_tst, "gercek": y_tst.values, "tutar": tutar_tst})
tablo = pd.DataFrame({
    "islem": sonuc.groupby("kademe").size(),
    "saldiri": sonuc.groupby("kademe").gercek.sum(),
    "saldiri_tutari": sonuc[sonuc.gercek == 1].groupby("kademe").tutar.sum()}).reindex(range(3)).fillna(0)
tablo["isabet_%"] = (tablo.saldiri / tablo.islem.replace(0, np.nan) * 100).round(1)
tablo.index = KADEME_AD
print("\n[+] KADEMELİ KARAR TABLOSU (test)"); print(tablo.round(1).to_string())

def net_hesapla(kad, engel, surt):
    g, t = y_tst.values, tutar_tst
    kz = sum(t[(g == 1) & (kad == k)].sum() * engel[k] for k in engel)
    ml = sum(((g == 0) & (kad == k)).sum() * surt[k] for k in surt)
    return kz, ml
toplam_s = int(sonuc.gercek.sum())
yak = int(((sonuc.gercek == 1) & (sonuc.kademe > 0)).sum())
fp_ek = int(((sonuc.gercek == 0) & (sonuc.kademe == 1)).sum())
fp_dn = int(((sonuc.gercek == 0) & (sonuc.kademe == 2)).sum())
kacan = sonuc[(sonuc.gercek == 1) & (sonuc.kademe == 0)]
kazanc, maliyet = net_hesapla(k_tst, ENGEL, SURTUNME)
T_V3 = esikleri_belirle(s_dog, (0.015, 0.004, 0.0015)); k_v3 = kademe_ata(s_tst, T_V3)
kz3, ml3 = net_hesapla(k_v3, {0: 0, 1: .8, 2: 1., 3: 1.}, {0: 0, 1: 1., 2: 15., 3: 30.})
print("\n[+] İŞ ETKİSİ (maliyet/engel oranları VARSAYIMDIR, ayarlar bölümünde)")
print(f"   Müdahale edilen saldırı: {yak}/{toplam_s} (%{yak/max(toplam_s,1)*100:.1f}) | kaçan: {len(kacan)} saldırı, toplam {kacan.tutar.sum():,.0f} tutar")
print(f"   Gereksiz ek doğrulama: {fp_ek:,} normal işlem | Yanlış dondurma: {fp_dn}")
print(f"   Engellenen tahmini kayıp: {kazanc:,.0f} | Müdahale maliyeti: {maliyet:,.0f} | NET: {kazanc-maliyet:,.0f}")
print(f"   (Karşılaştırma) v3 bütçe kademeleri aynı varsayımlarla NET: {kz3-ml3:,.0f}")

ornek = X_tst.sample(min(5000, len(X_tst)), random_state=SEED)
ornek = pd.concat([ornek, X_tst[y_tst == 1]]).drop_duplicates()
pi = permutation_importance(model_gb, ornek, y_tst.loc[ornek.index], scoring="average_precision",
                            n_repeats=3, random_state=SEED)
onem = pd.Series(pi.importances_mean, index=oz).sort_values(ascending=False).head(8)
print("\n[+] En etkili 8 özellik:"); print(onem.round(4).to_string())

# ======================================================================
# BÖLÜM 4 (C): HESAP ELE GEÇİRME MODÜLÜ (SİMÜLASYON)
# ======================================================================
bolum("BÖLÜM 4 (C): HESAP ELE GEÇİRME (ATO) MODÜLÜ - SİMÜLASYON")
print("[!] Elimizde gerçek giriş verisi yok; veri SİMÜLE edilir. Sonuçlar mimariyi gösterir,")
print("    gerçek başarı oranını göstermez.")
def ato_simule(n, r, oran=0.01, sinsi=True):
    a = r.random(n) < oran
    w = lambda x, y: np.where(a, x, y)
    yanlis = w(np.where(r.random(n) < .5, r.poisson(6, n), r.poisson(.7, n)),
               np.where(r.random(n) < .04, r.poisson(2.5, n), r.poisson(.15, n)))
    km_l = np.where(r.random(n) < .015, r.uniform(500, 8000, n), r.exponential(15, n))
    sa_l = np.where(km_l > 400, r.uniform(8, 72, n), r.uniform(1, 72, n))
    uzak = r.random(n) < .6
    km_a = np.where(uzak, r.uniform(300, 9000, n), r.exponential(30, n))
    sa_a = np.where(uzak, r.uniform(.05, 6, n), r.uniform(1, 48, n))
    d = pd.DataFrame({
        "yanlis_sifre_10dk": yanlis,
        "yeni_cihaz": w(r.random(n) < .85, r.random(n) < .06).astype(int),
        "yeni_ulke": w(r.random(n) < .55, r.random(n) < .015).astype(int),
        "seyahat_hizi_kmh": np.clip(w(km_a, km_l) / w(sa_a, sa_l), 0, 20000),
        "ip_itibar_riski": w(np.where(r.random(n) < .8, r.beta(4, 3, n), r.beta(1, 10, n)), r.beta(1, 12, n)),
        "saat_sapmasi": w(r.uniform(0, 12, n), np.abs(r.normal(0, 2.5, n))),
        "ayni_ip_hesap_sayisi": w(np.where(r.random(n) < .5, 1 + r.poisson(15, n), 1 + r.poisson(.5, n)),
                                  1 + r.poisson(.1, n)),
        "sifre_sifirlama_24s": w(r.random(n) < .35, r.random(n) < .02).astype(int),
        "yeni_alici_eklendi": w(r.random(n) < .7, r.random(n) < .04).astype(int),
        "ilk_transfer_sn": w(r.lognormal(np.log(25), .8, n), r.lognormal(np.log(200), 1.0, n)),
        "transfer_tutar_orani": w(r.lognormal(1.8, .8, n), r.lognormal(0, .8, n)),
        "otomasyon_skoru": w(np.where(r.random(n) < .4, r.beta(3, 4, n), r.beta(1, 15, n)), r.beta(1, 15, n)),
    })
    d["ato"] = a.astype(int)
    if sinsi:   # saldırganların %35'i "sinsi": giriş davranışı tamamen normal kullanıcı gibi
        L = ato_simule(n, r, 0.0, sinsi=False)
        gizli = a & (r.random(n) < .35)
        kol = [c for c in d.columns if c not in ("ato", "ilk_transfer_sn", "transfer_tutar_orani")]
        d.loc[gizli, kol] = L.loc[gizli, kol].values
    return d
ato = ato_simule(100000, np.random.default_rng(SEED + 1))
j1, j2 = int(len(ato) * .6), int(len(ato) * .8)
a_egt, a_dog, a_tst = ato.iloc[:j1], ato.iloc[j1:j2], ato.iloc[j2:]
af = [c for c in ato.columns if c != "ato"]
orn = (a_egt.ato == 0).sum() / a_egt.ato.sum()
m_ato = HistGradientBoostingClassifier(learning_rate=.08, max_leaf_nodes=15, l2_regularization=1.0,
        max_iter=300, early_stopping=True, random_state=SEED)
m_ato.fit(a_egt[af], a_egt.ato, sample_weight=np.where(a_egt.ato == 1, np.sqrt(orn), 1.0))
ra_dog, ra_tst = m_ato.predict_proba(a_dog[af])[:, 1], m_ato.predict_proba(a_tst[af])[:, 1]
ato_kuyruk = Kuyruk(ra_dog)
print(f"[+] Oturum sayısı: {len(ato):,} | ATO oranı: %{ato.ato.mean()*100:.1f} | test ATO: {int(a_tst.ato.sum())}")
print(f"[+] ATO modeli test PR-AUC: {average_precision_score(a_tst.ato, ra_tst):.3f} | "
      f"ROC-AUC: {roc_auc_score(a_tst.ato, ra_tst):.3f}")
pia = permutation_importance(m_ato, a_tst[af], a_tst.ato, scoring="average_precision", n_repeats=3, random_state=SEED)
print("[+] ATO için en etkili sinyaller:")
print(pd.Series(pia.importances_mean, index=af).sort_values(ascending=False).head(6).round(4).to_string())

# --- Birleşik risk: oturum (giriş) skoru + işlem skoru
def akis_olustur(a_df, a_raw, tx_skor, tx_gercek, r):
    f_idx, l_idx = np.where(tx_gercek == 1)[0], np.where(tx_gercek == 0)[0]
    m = len(a_df); a = a_df.ato.values
    sec_f = (a == 1) & (r.random(m) < .6) & (len(f_idx) > 0)
    idx = np.where(sec_f, r.choice(f_idx, m) if len(f_idx) else 0, r.choice(l_idx, m))
    out = pd.DataFrame({"tx": tx_skor[idx], "ato_s": ato_kuyruk(a_raw), "ato": a, "tx_fraud": tx_gercek[idx]})
    out["saldiri"] = ((out.ato == 1) | (out.tx_fraud == 1)).astype(int)
    out["birlesik"] = 1 - (1 - out.tx) * (1 - out.ato_s)
    return out
rs = np.random.default_rng(SEED + 2)
akis_dog = akis_olustur(a_dog, ra_dog, s_dog, y_dog.values, rs)
akis_tst = akis_olustur(a_tst, ra_tst, s_tst, y_tst.values, rs)
kombi = lambda d: np.c_[d.tx, d.ato_s, d.tx * d.ato_s]
komb = LogisticRegression(C=10, max_iter=1000).fit(kombi(akis_dog), akis_dog.saldiri)
for d in (akis_dog, akis_tst): d["ogrenilmis"] = komb.predict_proba(kombi(d))[:, 1]
print("\n[+] BİRLEŞİK RİSK (simüle oturum + işlem akışı, test) - PR-AUC:")
for ad, kol in [("Sadece işlem skoru", "tx"), ("Sadece giriş (ATO) skoru", "ato_s"),
                ("Basit birleşim (noisy-or)", "birlesik"), ("ÖĞRENİLMİŞ birleşim", "ogrenilmis")]:
    print(f"   {ad:<26} {average_precision_score(akis_tst.saldiri, akis_tst[kol]):.3f}")
print("   (Not: işlem sahtekârlığının bir kısmını giriş sinyali de taşıyor, bu simülasyonun varsayımıdır.)")

prev = akis_dog.saldiri.mean()
T_AK = esikleri_belirle(akis_dog.ogrenilmis.values, (2.5 * prev, 0.8 * prev))
akis_tst["kademe"] = kademe_ata(akis_tst.ogrenilmis.values, T_AK)
tb = akis_tst.groupby("kademe").agg(oturum=("saldiri", "size"), saldiri=("saldiri", "sum")).reindex(range(3)).fillna(0)
tb["isabet_%"] = (tb.saldiri / tb.oturum.replace(0, np.nan) * 100).round(1); tb.index = KADEME_AD
print("\n[+] BİRLEŞİK KADEME TABLOSU (test akışı)"); print(tb.to_string())
ak_yak = int(((akis_tst.saldiri == 1) & (akis_tst.kademe > 0)).sum())
print(f"   Müdahale edilen saldırı: {ak_yak}/{int(akis_tst.saldiri.sum())} (%{ak_yak/akis_tst.saldiri.sum()*100:.1f})")

# --- Sistem seviyesi KILL SWITCH: saldırı dalgası simülasyonu
bolum("BÖLÜM 5: SİSTEM SEVİYESİ KILL SWITCH (SALDIRI DALGASI SİMÜLASYONU)")
ESIK_ACIL, ESIK_SAKIN, SAKIN_DK = 6, 1, 15     # 10 dk'da >=6 yüksek riskli oturum -> dalga modu
leg = akis_tst.loc[akis_tst.saldiri == 0, "kademe"].values
att = akis_tst.loc[akis_tst.saldiri == 1, "kademe"].values
DK, B0, B1 = 1440, 600, 660
olay = []
rd = np.random.default_rng(SEED + 3)
for m in range(DK):
    nl, na = rd.poisson(3), rd.poisson(2.5 if B0 <= m < B1 else 0.02)
    olay.append((rd.choice(leg, nl), rd.choice(att, na)))
def calistir(kill_switch):
    mod, gecmis, sakin = False, [], 0
    acilis = kapanis = None; mod_dk = []; yuk_log = []
    r = dict(dalga_att=0, dalga_dur=0.0, dalga_ek=0, dalga_dn=0, gun_ek=0, gun_dn=0)
    for m, (tl, ta) in enumerate(olay):
        gecmis.append(int((tl >= 2).sum() + (ta >= 2).sum())); son10 = sum(gecmis[-10:]); yuk_log.append(son10)
        if kill_switch:
            if not mod and son10 >= ESIK_ACIL: mod, acilis, sakin = True, (acilis if acilis is not None else m), 0
            elif mod:
                sakin = sakin + 1 if son10 <= ESIK_SAKIN else 0
                if sakin >= SAKIN_DK: mod, kapanis = False, m
        mod_dk.append(mod)
        yuks = lambda t: np.where(t >= 1, np.minimum(t + 1, 2), 0) if mod else t   # dalga modunda bir kademe sertleş
        el, ea = yuks(tl), yuks(ta)
        r["gun_ek"] += int((el == 1).sum()); r["gun_dn"] += int((el >= 2).sum())
        if B0 <= m < B1:
            r["dalga_att"] += len(ea); r["dalga_dur"] += sum(ENGEL[int(t)] for t in ea)
            r["dalga_ek"] += int((el == 1).sum()); r["dalga_dn"] += int((el >= 2).sum())
    return r, acilis, kapanis, mod_dk, yuk_log
r0, _, _, _, yuk0 = calistir(False)
r1, ac, kp, mod_dk, _ = calistir(True)
print(f"[+] Simülasyon: 24 saat, dakikada ~3 normal oturum; {B0}-{B1}. dakikalar arası saldırı dalgası")
print(f"[+] Kill switch açıldı: {ac}. dakika (dalga {B0}. dakikada başladı) | kapandı: {kp}. dakika")
print(f"\n   {'':<30}{'Kill switch YOK':>18}{'Kill switch VAR':>18}")
print(f"   {'Dalgada saldırı oturumu':<30}{r0['dalga_att']:>18}{r1['dalga_att']:>18}")
print(f"   {'Dalgada engellenen (%)':<30}{r0['dalga_dur']/max(r0['dalga_att'],1)*100:>17.1f}%{r1['dalga_dur']/max(r1['dalga_att'],1)*100:>17.1f}%")
print(f"   {'Dalgada normal+doğrulama':<30}{r0['dalga_ek']:>18}{r1['dalga_ek']:>18}")
print(f"   {'Dalgada normal+dondurma':<30}{r0['dalga_dn']:>18}{r1['dalga_dn']:>18}")
print(f"   {'Tüm gün normal+dondurma':<30}{r0['gun_dn']:>18}{r1['gun_dn']:>18}")
print("   Tasarım: dalga modu herkesi KİLİTLEMEZ; yalnızca riskli oturumların kademesini bir adım")
print("   sertleştirir. Böylece saldırgan 'toplu kilitleme' ile bankayı felç edemez.")

# ======================================================================
# BÖLÜM 6: KULLANICI BİLDİRİMLERİ (şifre ASLA gönderilmez)
# ======================================================================
bolum("BÖLÜM 6: ÖRNEK KULLANICI BİLDİRİMLERİ")
BILDIRIM = {1: "Giriş denemende ek doğrulama gerekiyor. Sen değilsen bu mesajı yok say ve bizi ara.",
            2: "Şüpheli erişimi engelledik, para çıkışlarını geçici olarak durdurduk ve güvenlik ekibimiz inceliyor. "
               "Kimliğini doğrulayıp kendi şifreni kendin belirle: [güvenli uygulama içi bağlantı]"}
for k, v in BILDIRIM.items(): print(f"[{KADEME_AD[k]}] {v}")
print("[SİSTEM - güvenlik ekibine] Saldırı dalgası modu açıldı: riskli oturumlar bir kademe sertleşti, "
      "yüksek tutarlı para çıkışları insan onayına düştü. Düşük riskli müşteriler etkilenmiyor.")

# ======================================================================
# BÖLÜM 7: ZAMANDA KAYAN ÖLÇÜM + VERİ KAYMASI
# ======================================================================
bolum("BÖLÜM 7: ZAMANDA KAYAN ÖLÇÜM VE VERİ KAYMASI (DRIFT)")
def gb_fit(Xa, ya, c):
    o = (ya == 0).sum() / max(ya.sum(), 1)
    w = np.where(ya == 1, o if c[3] == "tam" else np.sqrt(o), 1.0)
    m = HistGradientBoostingClassifier(learning_rate=c[0], max_leaf_nodes=c[1], l2_regularization=c[2],
        max_iter=300, early_stopping=True, n_iter_no_change=20, random_state=SEED)
    return m.fit(Xa, ya, sample_weight=w)
kes = [int(n * f) for f in (.5, .625, .75, .875, 1.0)]
satir7, statik, roll_r, roll_s = [], None, [], []
for i in range(4):
    e_i, t_i = df.iloc[:kes[i]], df.iloc[kes[i]:kes[i + 1]]
    m_i = gb_fit(e_i[oz], e_i["Class"], en_iyi_c)
    if i == 0: statik = m_i
    nf = int(t_i.Class.sum())
    ar = average_precision_score(t_i.Class, m_i.predict_proba(t_i[oz])[:, 1]) if nf else np.nan
    as_ = average_precision_score(t_i.Class, statik.predict_proba(t_i[oz])[:, 1]) if nf else np.nan
    satir7.append((i + 1, len(t_i), nf, ar, as_)); roll_r.append(ar); roll_s.append(as_)
tab7 = pd.DataFrame(satir7, columns=["dilim", "islem", "saldiri", "AP_yeniden_egitilen", "AP_bir_kez_egitilen"]).set_index("dilim")
print("[+] Her dilim, kendinden ÖNCEKİ tüm veriyle eğitilmiş modelle test edilir:")
print(tab7.round(3).to_string())
print(f"[+] Ortalama PR-AUC (yeniden eğitilen): {np.nanmean(roll_r):.3f} ± {np.nanstd(roll_r):.3f} | "
      f"(bir kez eğitilen): {np.nanmean(roll_s):.3f} ± {np.nanstd(roll_s):.3f}")
print("    -> İki sütun arasındaki fark, modeli düzenli yeniden eğitmenin değerini gösterir.")
def psi(ref, yeni_, b=10):
    kenar = np.unique(np.quantile(ref, np.linspace(0, 1, b + 1)))
    kenar[0], kenar[-1] = -np.inf, np.inf
    a = np.histogram(ref, kenar)[0] / len(ref) + 1e-6
    c = np.histogram(yeni_, kenar)[0] / len(yeni_) + 1e-6
    return float(np.sum((c - a) * np.log(c / a)))
print("[+] Özellik kayması (PSI: <0.10 kararlı, 0.10-0.25 orta, >0.25 büyük) ilk %50 -> son %12.5:")
for c in list(onem.index[:5]):
    v = psi(df.iloc[:kes[0]][c].values, df.iloc[kes[3]:][c].values)
    print(f"   {c:<10} PSI = {v:.3f}")

# ======================================================================
# BÖLÜM 8: KAÇINMA (EVASION) STRES TESTİ
# ======================================================================
bolum("BÖLÜM 8: KAÇINMA (EVASION) STRES TESTİ")
print("[+] Soru: akıllı bir saldırgan skoru düşürmeye çalışırsa sistem ne kadar dayanır?")
print("    Eşikler ve model SABİT (yeniden eğitim yok). Sadece test setindeki gerçek saldırılar değiştirilir.")
vcols = [c for c in oz if c.startswith("V")]
mu = X_egt.loc[y_egt == 0, vcols].mean().values
fm = (y_tst.values == 1)
Xf, tf = X_tst[fm].copy(), tutar_tst[fm]
def hat(X, tutar):
    sk = model_skorlari(X); sc_ = topluluk(sk); p = olasilik(sc_)
    return karar_ver(p, tutar), p
kad0, _ = hat(Xf, tf)
print(f"[+] Değişiklik yok: yakalanan %{(kad0>0).mean()*100:.1f} | geçen tutar %{tf[kad0==0].sum()/tf.sum()*100:.1f}")
print("\n[+] (a) TAKLİT: saldırganın özellikleri normal davranışa doğru kaydırılır (alfa=0 hiç, 1 tamamen normal)")
mimik = []
for a in (0.1, 0.2, 0.3, 0.5, 0.7):
    Xm = Xf.copy(); Xm[vcols] = Xf[vcols].values + a * (mu - Xf[vcols].values)
    kd, _ = hat(Xm, tf)
    mimik.append((a, (kd > 0).mean() * 100, tf[kd == 0].sum() / tf.sum() * 100))
    print(f"   alfa={a:<4} yakalanan %{mimik[-1][1]:5.1f} | sistemden geçen tutar %{mimik[-1][2]:5.1f}")
print("\n[+] (b) PARÇALAMA: tutar k parçaya bölünür (tek bir parçanın geçmesi tutarın tamamını geçirir sayılır)")
bol = []
for k in (2, 5, 10, 20):
    Xs = Xf.copy(); Xs["log_tutar"] = np.log1p(tf / k)
    kd, _ = hat(Xs, tf / k)
    bol.append((k, (kd > 0).mean() * 100, tf[kd == 0].sum() / tf.sum() * 100))
    print(f"   k={k:<3} yakalanan %{bol[-1][1]:5.1f} | sistemden geçen tutar %{bol[-1][2]:5.1f}")
print("[!] Not: hesap bazlı toplam (ör. 'bu kart son 10 dk'da kaç işlem yaptı') özellikleri bu veride yok.")
print("    Parçalama saldırısına asıl savunma onlardır; gerçek sistemde mutlaka eklenmelidir.")

# ======================================================================
# BÖLÜM 9: ARIZA POLİTİKASI + YEDEK MODEL
# ======================================================================
bolum("BÖLÜM 9: ARIZA POLİTİKASI (ANA MODEL ÇÖKERSE NE OLUR?)")
top8 = list(onem.index[:8])
sc8 = StandardScaler().fit(X_egt[top8])
yedek = LogisticRegression(C=1.0, max_iter=3000).fit(sc8.transform(X_egt[top8]), y_egt)
p_yedek = yedek.predict_proba(sc8.transform(X_tst[top8]))[:, 1]
print(f"[+] Yedek model (basit lojistik regresyon, {len(top8)} özellik) test PR-AUC: "
      f"{average_precision_score(y_tst, p_yedek):.3f} (ana topluluk: {sonuclar['TOPLULUK']:.3f})")
kesinti = np.random.default_rng(SEED + 9).random(len(X_tst)) < 0.30
ESIK_TUTAR = float(np.quantile(dog.loc[dog.Class == 0, "Amount"], 0.99))
politikalar = {
    "Ana model (kesinti YOK, referans)": k_tst,
    "1) Hepsine izin ver (fail-open)": np.zeros(len(X_tst), dtype=int),
    "2) Hepsini ek doğrula (fail-closed)": np.ones(len(X_tst), dtype=int),
    f"3) Büyük tutar kuralı (>={ESIK_TUTAR:.0f})": (tutar_tst >= ESIK_TUTAR).astype(int),
    "4) YEDEK MODEL": karar_ver(p_yedek, tutar_tst)}
def net_mask(kad, mask):
    g, t, kd = y_tst.values[mask], tutar_tst[mask], kad[mask]
    kz = sum(t[(g == 1) & (kd == k)].sum() * ENGEL[k] for k in ENGEL)
    ml = sum(((g == 0) & (kd == k)).sum() * SURTUNME[k] for k in SURTUNME)
    return kz - ml
na = int(((y_tst.values == 1) & kesinti).sum()); nn = int(((y_tst.values == 0) & kesinti).sum())
print(f"[+] Kesinti simülasyonu: işlemlerin rastgele %30'u ({kesinti.sum():,}) ana model olmadan işlendi | içinde {na} saldırı")
print(f"   {'Politika':<42}{'Yakalanan':>10}{'Rahatsız edilen normal':>24}{'Net':>10}")
for ad, kad in politikalar.items():
    yk = int(((y_tst.values == 1) & kesinti & (kad > 0)).sum()); rn = int(((y_tst.values == 0) & kesinti & (kad > 0)).sum())
    print(f"   {ad:<42}{yk:>5}/{na:<4}{rn:>14,} (%{rn/max(nn,1)*100:4.1f}){net_mask(kad, kesinti):>11,.0f}")
print("[+] Öneri: arıza politikası önceden yazılı olmalı. Yedek model, tam kapatma ile tam açıklık arasında dengeli yol sunar.")

# ======================================================================
# BÖLÜM 10: KARAR NEDENLERİ (AÇIKLANABİLİRLİK)
# ======================================================================
bolum("BÖLÜM 10: KARAR NEDENLERİ (HER KARARA 'NEDEN' KODU)")
def nedenler(predict, satir, medyan, top=3):
    taban = predict(satir)[0]; fark = []
    for c in satir.columns:
        x = satir.copy(); x[c] = medyan[c]
        fark.append((taban - predict(x)[0], c))
    return [(c, d) for d, c in sorted(fark, reverse=True)[:top] if d > 0]
med_tx = X_egt[y_egt == 0].median()
gb_pred = lambda X: model_gb.predict_proba(X)[:, 1]
print("[+] İŞLEM kararları (anonim özellik adları veri setinden gelir; gerçek sistemde okunur adlar kullanılır):")
ust = np.where(k_tst == 2)[0]; ust = ust[np.argsort(-p_tst[ust])][:3]
for i in ust:
    nd = nedenler(gb_pred, X_tst.iloc[[i]], med_tx)
    print(f"   İşlem #{i}: risk %{p_tst[i]*100:.0f} | gerçek: {'SALDIRI' if y_tst.values[i] else 'normal'} | "
          "nedenler: " + ", ".join(f"R-{c} (-{d:.2f})" for c, d in nd))
TR = {"yanlis_sifre_10dk": "son 10 dk'da çok sayıda yanlış şifre", "yeni_cihaz": "tanınmayan cihaz",
      "yeni_ulke": "alışılmadık ülkeden giriş", "seyahat_hizi_kmh": "imkânsız seyahat hızı",
      "ip_itibar_riski": "kötü itibarlı IP adresi", "saat_sapmasi": "alışılmadık giriş saati",
      "ayni_ip_hesap_sayisi": "aynı IP'den çok sayıda hesap denemesi", "sifre_sifirlama_24s": "son 24 saatte şifre sıfırlama",
      "yeni_alici_eklendi": "yeni alıcı eklendi", "ilk_transfer_sn": "girişten çok kısa süre sonra transfer",
      "transfer_tutar_orani": "olağandışı yüksek transfer tutarı", "otomasyon_skoru": "bot benzeri davranış"}
med_a = a_egt.loc[a_egt.ato == 0, af].median()
ato_pred = lambda X: m_ato.predict_proba(X)[:, 1]
print("\n[+] HESAP ELE GEÇİRME kararları (müşteriye/denetçiye gösterilecek açıklama):")
ii = np.where((akis_tst.kademe.values == 2) & (akis_tst.ato.values == 1))[0][:3]
for i in ii:
    nd = nedenler(ato_pred, a_tst.iloc[[i]][af], med_a)
    print(f"   Oturum #{i}: " + "; ".join(TR.get(c, c) for c, _ in nd))

# ======================================================================
# GRAFİKLER VE RAPOR
# ======================================================================
fig, ax = plt.subplots(1, 3, figsize=(18, 4.6))
for ad, s in [("Gradient Boosting", sk_tst["gb"]), ("Random Forest", sk_tst["rf"]), ("Topluluk", s_tst)]:
    p, r_, _ = precision_recall_curve(y_tst, s)
    ax[0].plot(r_, p, label=f"{ad} (AP={average_precision_score(y_tst, s):.2f})")
ax[0].set(title="İşlem: Precision-Recall (zaman bazlı test)", xlabel="Recall", ylabel="Precision"); ax[0].legend()
ax[1].hist(s_tst[y_tst == 0], bins=50, alpha=.7, label="Normal", log=True)
ax[1].hist(s_tst[y_tst == 1], bins=50, alpha=.7, label="Saldırı", log=True)
for k_ in (1, 2):
    if (k_tst == k_).any(): ax[1].axvline(s_tst[k_tst == k_].min(), color="k", ls="--", lw=.8)
ax[1].set(title="Topluluk skoru (kesikli=kademe başlangıçları)", xlabel="skor"); ax[1].legend()
ax[2].bar(range(3), tablo["isabet_%"].fillna(0).values, color=["#8fbf8f", "#e6c34a", "#c0392b"])
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["İzin", "Ek doğr.", "Dondur"])
ax[2].set(title="Kademe başına isabet oranı (%)")
plt.tight_layout(); plt.savefig(f"{CIKTI}/grafik_islem.png", dpi=130)

fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
for ad, kol in [("Sadece işlem", "tx"), ("Sadece giriş", "ato_s"), ("Birleşim (öğrenilmiş)", "ogrenilmis")]:
    p, r_, _ = precision_recall_curve(akis_tst.saldiri, akis_tst[kol])
    ax[0].plot(r_, p, label=f"{ad} (AP={average_precision_score(akis_tst.saldiri, akis_tst[kol]):.2f})")
ax[0].set(title="Birleşik risk: Precision-Recall (simülasyon)", xlabel="Recall", ylabel="Precision"); ax[0].legend()
ax[1].plot(yuk0, label="Son 10 dk yüksek riskli oturum", color="#c0392b")
ax[1].axhline(ESIK_ACIL, color="k", ls="--", lw=.8, label="Kill switch eşiği")
ax[1].fill_between(range(DK), 0, max(yuk0), where=mod_dk, alpha=.2, color="orange", label="Dalga modu açık")
ax[1].set(title="Saldırı dalgası ve kill switch", xlabel="dakika"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{CIKTI}/grafik_ato_killswitch.png", dpi=130)

fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
ax[0].plot(range(1, 5), roll_r, "o-", label="Her dilimde yeniden eğitilen")
ax[0].plot(range(1, 5), roll_s, "s--", label="Bir kez eğitilen (kayma)")
ax[0].set(title="Zamanda kayan ölçüm: PR-AUC", xlabel="test dilimi", ylim=(0, 1)); ax[0].legend()
ax[1].plot([0] + [m[0] for m in mimik], [(kad0 > 0).mean() * 100] + [m[1] for m in mimik], "o-")
ax[1].set(title="Taklit saldırısı: yakalanan %", xlabel="alfa (taklit derecesi)", ylim=(0, 105))
ax[2].plot([1] + [b[0] for b in bol], [(kad0 > 0).mean() * 100] + [b[1] for b in bol], "o-")
ax[2].set(title="Parçalama saldırısı: yakalanan %", xlabel="parça sayısı k", ylim=(0, 105))
plt.tight_layout(); plt.savefig(f"{CIKTI}/grafik_dayaniklilik.png", dpi=130)

with open(f"{CIKTI}/rapor_v5.txt", "w", encoding="utf-8") as f:
    f.write(f"Gerçek veri: {gercek}\nPR-AUC (test): {sonuclar}\nTopluluk ağırlıkları: {AG}\n")
    f.write(f"{tablo.round(1).to_string()}\n")
    f.write(f"Müdahale: {yak}/{toplam_s} | gereksiz ek doğrulama {fp_ek} | yanlış dondurma {fp_dn} | net {kazanc-maliyet:,.0f}\n")
    f.write(f"ATO PR-AUC: {average_precision_score(a_tst.ato, ra_tst):.3f}\n{tb.to_string()}\n")
    f.write(f"Zamanda kayan ölçüm:\n{tab7.round(3).to_string()}\n")
    f.write(f"Taklit (alfa, yakalanan%, geçen tutar%): {[tuple(round(x,1) for x in m) for m in mimik]}\n")
    f.write(f"Parçalama (k, yakalanan%, geçen tutar%): {[tuple(round(x,1) for x in b) for b in bol]}\n")
    f.write(f"Kalibrasyon: {KAL_TUR} {kal_puan}\n")
print(f"\n[+] Kaydedildi: {CIKTI}/grafik_islem.png, grafik_ato_killswitch.png, grafik_dayaniklilik.png, rapor_v5.txt  ({time.time()-T0:.0f} sn)")
