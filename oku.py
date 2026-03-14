import numpy as np
import sys

# Terminalde tüm sayıları görebilmek için (isteğe bağlı)
np.set_printoptions(threshold=sys.maxsize)

# 1. DOSYAYI YÜKLE
# Dosya ismin soldaki listede 'Features.npy' olarak görünüyor, onu kullanıyoruz.
data_package = np.load('Features.npy', allow_pickle=True)

# 2. PAKETİ AÇ (Arkadaşının terminalindeki görüntünün sırrı burası!)
# 'Features' anahtarını kullanarak asıl sayı tablosuna ulaşıyoruz.
features = data_package['Features'] # [cite: 822, 823]

# 3. İLK 100 KİŞİYİ AYIR (Ödev kuralı - 10 Puan)
# Boyutlar: 10 (zaman), 100 (kişi), 6 (özellik)
features_100 = features[:, :100, :] # [cite: 828, 829]

# 4. NORMALİZASYON (Ödev kuralı - Değerleri 0 ile 1 arasına çekme)
f_min, f_max = features_100.min(), features_100.max()
features_norm = (features_100 - f_min) / (f_max - f_min) # [cite: 830]

# 5. İŞTE O MEŞHUR SAYILAR!
print("--- VERİ BAŞARIYLA OKUNDU VE NORMALİZE EDİLDİ ---")
print(features_norm)
print("\nNormalize edilmiş verinin boyutu:", features_norm.shape) # Ekranda (10, 100, 6) yazmalı