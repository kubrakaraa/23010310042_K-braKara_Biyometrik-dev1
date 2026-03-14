import numpy as np
import matplotlib.pyplot as plt

# 1. VERİLERİ YÜKLEME VE NORMALİZASYON
try:
    data = np.load('Features.npy', allow_pickle=True)
    features = data['Features'] if isinstance(data, np.lib.npyio.NpzFile) else data
except:
    data = np.load('Features.npz', allow_pickle=True)
    features = data['Features']

#  İlk 100 kişiyi al (10 zaman, 100 kişi, 6 özellik)
features_100 = features[:, :100, :]

# Normalizasyon [0, 1] aralığına çekme
f_min, f_max = features_100.min(), features_100.max()
features_norm = (features_100 - f_min) / (f_max - f_min)

# 2. TÜM MUHTEMEL SKORLARIN HESAPLANMASI (Matcher: 1 / (1 + Öklid)) [cite: 39]
genuine_scores = []
imposter_scores = []

for i in range(100):  # 1. Kişi
    for j in range(i, 100):  # 2. Kişi
        for t1 in range(10):  # 1. Zaman
            for t2 in range(10):  # 2. Zaman


                if i == j and t1 >= t2:
                    continue

                # Öklid mesafesi ve skor hesabı
                dist = np.linalg.norm(features_norm[t1, i] - features_norm[t2, j])
                skor = 1 / (1 + dist)

                if i == j:
                    genuine_scores.append(skor)
                else:
                    imposter_scores.append(skor)

gen_arr = np.array(genuine_scores)
imp_arr = np.array(imposter_scores)

# 3. FAR, FRR VE EER HESAPLAMA
thresholds = np.linspace(0, 1, 1000)
far, frr = [], []

for t in thresholds:
    far.append(np.sum(imp_arr >= t) / len(imp_arr))
    frr.append(np.sum(gen_arr < t) / len(gen_arr))

far, frr = np.array(far), np.array(frr)
# EER Noktasını en hassas şekilde bulma
eer_idx = np.argmin(np.abs(far - frr))
eer_val = (far[eer_idx] + frr[eer_idx]) / 2

# 4. CANLI VE PROFESYONEL GÖRSELLEŞTİRME
plt.figure(figsize=(10, 15))  # A4 kağıdına uygun uzunluk
plt.suptitle('Biyometrik Sistem Performans Analizi', fontsize=16, fontweight='bold', y=0.98)

# Grafik 1: Skor Dağılımları (Canlı Histogramlar)
plt.subplot(3, 1, 1)
plt.hist(gen_arr, bins=60, color='springgreen', alpha=0.7, label='Gerçek (Genuine)', density=True)
plt.hist(imp_arr, bins=60, color='deeppink', alpha=0.6, label='Sahteci (Imposter)', density=True)
plt.title('Gerçek ve Sahteci Skor Dağılımları')
plt.xlabel('Eşleşme Skoru')
plt.ylabel('Yoğunluk (Density)')
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()

# Grafik 2: FAR, FRR ve EER Noktası
plt.subplot(3, 1, 2)
plt.plot(thresholds, far, color='royalblue', linewidth=2.5, label='FAR (Yanlış Kabul)')
plt.plot(thresholds, frr, color='darkorange', linewidth=2.5, label='FRR (Yanlış Ret)')
plt.plot(thresholds[eer_idx], eer_val, 'yo', markersize=12, markeredgecolor='black', label=f'EER: {eer_val:.4f}')
plt.axvline(x=thresholds[eer_idx], color='gray', linestyle='--', alpha=0.5)
plt.title('Eşik Değerine Göre FAR ve FRR Değişimi')
plt.xlabel('Eşik Değeri (Threshold)')
plt.ylabel('Hata Oranı')
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()

# Grafik 3: ROC / DET Eğrisi
plt.subplot(3, 1, 3)
plt.plot(far, frr, color='darkviolet', linewidth=3)
plt.fill_between(far, frr, color='darkviolet', alpha=0.1)
plt.plot(eer_val, eer_val, 'yo', markersize=10, label=f'EER Noktası ({eer_val:.4f})')
plt.title('FAR vs FRR Değişim Eğrisi')
plt.xlabel('FAR')
plt.ylabel('FRR')
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()

plt.tight_layout(pad=5.0)
plt.show()

print(f"Final EER Değeri: {eer_val:.6f}")