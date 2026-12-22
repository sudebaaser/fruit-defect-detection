# FruitScan — Görüntü İşleme ile Meyvelerde Yüzey Kusuru Tespiti

**FruitScan**, Görüntü İşleme dersi için tamamen **Python** dilinde ve **Anaconda** ortamında çalışacak şekilde geliştirilmiş klasik görüntü işleme projesidir. Kullanıcının bilgisayarından yüklediği meyve fotoğrafındaki çürük ve lekeli bölgeleri tespit eder, işaretler ve kusurlu alanın **yalnızca meyve yüzeyine oranını** gerçek piksel sayılarıyla hesaplar.

Desteklenen meyveler: **Elma (`apple`), Armut (`pear`), Muz (`banana`), Domates (`tomato`)**.

Yapay zekâ, derin öğrenme, model eğitimi, veritabanı ve canlı kamera kullanılmamıştır.

## Kullanılan Kütüphaneler ve Bileşenler

| Kütüphane / Modül | Import | Projede Kullanım Amacı |
| :--- | :--- | :--- |
| **OpenCV (`opencv-python`)** | `import cv2` | Görüntü çözme/kodlama, Gaussian Blur, Lab ve HSV renk uzayı dönüşümü, Otsu ve renk eşikleme, maskeleme, morfolojik işlemler, kontur tespiti ve çizim |
| **NumPy** | `import numpy as np` | Piksel matrisleri (`ndarray`), dairesel baskın ton ve medyan hesabı, morfolojik çekirdek matrisleri |
| **Streamlit** | `import streamlit as st` | İki sayfalık **FruitScan** Türkçe web arayüzü (*Ana Sayfa* ve *Analiz*): tıklanabilir meyve kartları, sürükle-bırak yükleme, gelişmiş ayarlar, dairesel grafik ve PNG indirme |
| **Matplotlib** | `import matplotlib.pyplot as plt` | Anaconda Jupyter Notebook içinde yan yana görselleştirme ve kusur oranı grafiği (`plt.subplots`, `plt.imshow`, `plt.pie`) |
| **Tkinter** | `from tkinter import Tk, filedialog` | Jupyter Notebook sürümünde bilgisayardan fotoğraf seçme penceresi |
| **pytest** | `import pytest` | Gerçek piksel hesaplamalarını, yaprak filtrelemeyi ve sınır durumlarını doğrulayan birim testleri |

## Görüntü İşleme Adımları (`image_processor.py`)

1. **Ön İşleme:** `cv2.GaussianBlur` ile gürültü azaltılır, büyük görseller en-boy oranı korunarak en fazla `1000 px` kenara ölçeklenir.
2. **Meyve Yüzeyini Ayırma (Segmentasyon):** Fotoğrafın kenar piksellerinin medyanından arka plan rengi otomatik hesaplanır; Lab renk uzaklığı ve Otsu eşiklemesiyle meyve ayrılır, baskın rengi yeşil olmayan meyvelerde bitişik yeşil yapraklar elenir ve en büyük kontur doldurularak `fruit_mask` oluşturulur.
3. **Kusur Tespiti (HSV):** Meyvenin baskın tonu (dairesel ortalama), medyan parlaklığı ve doygunluğu hesaplanır; belirgin biçimde koyu veya renk değiştirmiş pikseller kusur adayı olarak işaretlenir.
4. **Morfolojik Temizleme ve Kontur Tespiti:** `MORPH_OPEN` ile küçük parazitler silinir, `MORPH_CLOSE` ile parçalanmış leke bölgeleri birleştirilir. Minimum alanın üstündeki kusur konturları çizilir.
5. **Gerçek Piksel Hesabı:**

```text
Kusur Oranı (%) = (Kusurlu Piksel Sayısı / Meyve Yüzeyi Piksel Sayısı) x 100
```

## Klasör Yapısı

```text
fruit-defect-detection/
├── app.py                         # FruitScan iki sayfalık web arayüzü (Ana Sayfa & Analiz)
├── fruit_defect_detection.ipynb   # Anaconda Jupyter Notebook sürümü (tüm kodlar hücre hücre içinde)
├── image_processor.py             # Klasik OpenCV + NumPy görüntü işleme motoru
├── start_app.bat                  # Windows için tek tıkla web uygulaması başlatıcı
├── ui_assets/                     # Arayüz ana görseli ve 4 meyve seçim kartı görseli
├── .streamlit/
│   └── config.toml                # Tema renk ayarları
├── tests/
│   └── test_processor.py          # Birim testleri (19 test)
├── requirements.txt
├── .gitignore
└── README.md
```

## Kurulum ve Çalıştırma

### 1. Web Arayüzü ile Çalıştırma (FruitScan)
Windows'ta `start_app.bat` dosyasına çift tıklayabilir veya **Anaconda Prompt** üzerinden çalıştırabilirsiniz:

```powershell
conda activate my_env_1
pip install -r requirements.txt
streamlit run app.py
```

### 2. Anaconda Jupyter Notebook ile Çalıştırma
1. **Anaconda Navigator** → **Jupyter Notebook (Launch)**.
2. `fruit_defect_detection.ipynb` dosyasını açın (`Python 3 (my_env_1)` çekirdeği ile).
3. Hücreleri sırayla çalıştırıp bilgisayardan meyve fotoğrafı seçin.

### 3. Testleri Çalıştırma
```powershell
python -m pytest -v
```

## Sınırlamalar

- En tutarlı sonuç, düz arka planlı ve iyi aydınlatılmış tek meyve fotoğraflarıyla alınır.
- Arka plan rengi kenar piksellerinden hesaplandığı için meyve fotoğraf kenarına değmemelidir.
- Farklı ışık koşulları için **Gelişmiş Ayarlar** bölümünden parlaklık sapması, renk sapması, minimum alan ve çekirdek boyutu ayarlanabilir.
