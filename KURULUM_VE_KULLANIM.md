# Proje Kurulum ve Kullanım Rehberi

## 📋 İçindekiler
1. [Bağımlılıklar](#bağımlılıklar)
2. [Rapor Yolları](#rapor-yolları)
3. [Python Dosyaları ve İşlevleri](#python-dosyaları-ve-işlevleri)
4. [Optimize vs Normal Versiyonlar](#optimize-vs-normal-versiyonlar)
5. [Kurulum Adımları](#kurulum-adımları)
6. [Kullanım](#kullanım)

---

## 🔧 Bağımlılıklar

### Gerekli Python Kütüphaneleri

```bash
pip install pandas numpy scikit-learn networkx matplotlib beautifulsoup4
```

### Opsiyonel (XGBoost için)
```bash
pip install xgboost
```

### Tam Liste (requirements.txt oluşturmak için)
```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
networkx>=2.6.0
matplotlib>=3.4.0
beautifulsoup4>=4.9.0
xgboost>=1.5.0  # Opsiyonel
```

---

## 📁 Rapor Yolları

Proje çalıştırıldığında aşağıdaki klasörlerde HTML raporları oluşturulur:

- `malatya_merkezilik/` - Malatya Merkezilik analiz raporları
- `linear_regression/` - Doğrusal Regresyon model raporları
- `decision_tree/` - Karar Ağacı model raporları
- `random_forest/` - Rastgele Orman model raporları
- `xgboost/` - XGBoost model raporları
- `analiz_raporlari/` - Model karşılaştırma analiz raporları

**Not:** Bu klasörler otomatik olarak oluşturulur, manuel oluşturmanıza gerek yoktur.

---

## 📄 Python Dosyaları ve İşlevleri

### Ana Dosyalar

| Dosya | İşlev | Açıklama |
|-------|-------|----------|
| `main.py` | Malatya Merkezilik (Normal) | Graf teorisi kullanarak araç merkeziliği hesaplar. Tüm özelliklere bakar. |
| `malatya_merkezilik.py` | Malatya Merkezilik (Normal) | `main.py` ile aynı işlevi görür. |
| `malatya_merkezilik_optimized.py` | Malatya Merkezilik (Optimize) | Sadece önemli 10 özelliğe bakar, büyük veri setleri için optimize edilmiştir. |
| `linear_regression.py` | Doğrusal Regresyon (Normal) | Araç fiyat tahmini için doğrusal regresyon modeli. |
| `linear_regression_optimized.py` | Doğrusal Regresyon (Optimize) | Tek model eğitimi, toplu tahmin, büyük veri setleri için optimize edilmiştir. |
| `decision_tree.py` | Karar Ağacı (Normal) | Araç fiyat tahmini için karar ağacı modeli. |
| `random_forest.py` | Rastgele Orman (Normal) | Araç fiyat tahmini için rastgele orman modeli. |
| `random_forest_optimized.py` | Rastgele Orman (Optimize) | Ensemble yöntemi, paralel işleme, büyük veri setleri için optimize edilmiştir. |
| `xgboost_model.py` | XGBoost (Normal) | Araç fiyat tahmini için XGBoost modeli. |
| `xgboost_optimized.py` | XGBoost (Optimize) | Gradient boosting, early stopping, büyük veri setleri için optimize edilmiştir. |
| `model_analiz_raporu.py` | Model Karşılaştırma | Tüm modellerin sonuçlarını karşılaştıran analiz raporu oluşturur. |

### Yardımcı Dosyalar

- `colab_all_models.py` - Google Colab için tüm modelleri çalıştırma scripti
- `colab_notebook_example.py` - Google Colab örnek notebook

---

## ⚡ Optimize vs Normal Versiyonlar

### Farklar

#### 1. **Malatya Merkezilik**
- **Normal:** Tüm özelliklere bakar (make, model, year, price, body_type, fuel_type, mileage, transmission, drivetrain, condition, vehicle_age, mileage_per_year, exterior_color, interior_color, accident_history, seller_type, trim, engine_hp, owner_count, brand_popularity)
- **Optimize:** Sadece önemli 10 özelliğe bakar (make, model, year, price, body_type, fuel_type, mileage, transmission, drivetrain, condition). Birbirine bağlı özellikler atlanır.

#### 2. **Linear Regression**
- **Normal:** Her test aracı için ayrı model eğitir (yavaş)
- **Optimize:** Tek model eğitir, tüm test araçları için toplu tahmin yapar (çok daha hızlı)

#### 3. **Decision Tree**
- **Normal:** Her test aracı için ayrı model eğitir
- **Optimize:** Tek model eğitir, toplu tahmin yapar, parametreler overfitting'i önlemek için ayarlanmıştır

#### 4. **Random Forest**
- **Normal:** Her test aracı için ayrı model eğitir
- **Optimize:** Tek model eğitir, toplu tahmin yapar, paralel işleme (n_jobs=-1), optimize edilmiş hiperparametreler

#### 5. **XGBoost**
- **Normal:** Her test aracı için ayrı model eğitir
- **Optimize:** Tek model eğitir, toplu tahmin yapar, early stopping, validation set kullanımı, optimize edilmiş hiperparametreler

### Performans Karşılaştırması

| Model | Normal Versiyon | Optimize Versiyon |
|-------|----------------|-------------------|
| **Malatya Merkezilik** | ~20 özellik kontrolü | ~10 özellik kontrolü (2x hızlı) |
| **Linear Regression** | N model eğitimi | 1 model eğitimi (Nx hızlı) |
| **Decision Tree** | N model eğitimi | 1 model eğitimi (Nx hızlı) |
| **Random Forest** | N model eğitimi | 1 model eğitimi + paralel işleme (Nx hızlı) |
| **XGBoost** | N model eğitimi | 1 model eğitimi + early stopping (Nx hızlı) |

**Not:** N = test araç sayısı (genellikle CORE_POOL_SIZE kadar)

---

## 🚀 Kurulum Adımları

### 1. Python Kurulumu
Python 3.7 veya üzeri gereklidir.

### 2. Bağımlılıkları Yükle
```bash
pip install pandas numpy scikit-learn networkx matplotlib beautifulsoup4 xgboost
```

### 3. Veri Seti Kontrolü
`dataset/vehicle_price_prediction.csv` dosyasının mevcut olduğundan emin olun.

### 4. Dosya Yollarını Güncelle
Her Python dosyasında CSV dosya yolu mutlak yol olarak tanımlanmıştır. Yeni bilgisayarda çalıştırmadan önce dosya yollarını güncelleyin:

**Güncellenecek dosyalar:**
- `main.py` (satır 584)
- `malatya_merkezilik.py` (satır 490)
- `malatya_merkezilik_optimized.py` (satır 456)
- `linear_regression.py` (satır 270)
- `linear_regression_optimized.py` (satır 207)
- `decision_tree.py` (satır 285)
- `random_forest.py` (satır 17)
- `random_forest_optimized.py` (satır 216)
- `xgboost_model.py` (satır 290)
- `xgboost_optimized.py` (satır 215)

**Örnek:**
```python
# Eski yol (Mac)
file_path = '/Users/omerkorukmez/Desktop/veri madenciliği/malatyamerkeziliködevi/dataset/vehicle_price_prediction.csv'

# Yeni yol (Windows)
file_path = 'C:/Users/kullanici/Desktop/malatyamerkeziliködevi/dataset/vehicle_price_prediction.csv'

# Veya göreli yol (önerilen)
file_path = 'dataset/vehicle_price_prediction.csv'
```

---

## 💻 Kullanım

### Tek Bir Model Çalıştırma

```bash
# Malatya Merkezilik (Normal)
python main.py

# Malatya Merkezilik (Optimize)
python malatya_merkezilik_optimized.py

# Linear Regression (Normal)
python linear_regression.py

# Linear Regression (Optimize)
python linear_regression_optimized.py

# Decision Tree (Normal)
python decision_tree.py

# Random Forest (Normal)
python random_forest.py

# Random Forest (Optimize)
python random_forest_optimized.py

# XGBoost (Normal)
python xgboost_model.py

# XGBoost (Optimize)
python xgboost_optimized.py
```

### Model Karşılaştırma Analizi

```bash
# Varsayılan çekirdek boyutu ile
python model_analiz_raporu.py

# Belirli bir çekirdek boyutu ile
python model_analiz_raporu.py 100
```

### Çekirdek Boyutunu Değiştirme

Her dosyanın başında `CORE_POOL_SIZE` değişkeni bulunur. Bu değeri değiştirerek analiz edilecek araç sayısını ayarlayabilirsiniz:

```python
CORE_POOL_SIZE = 20  # İlk 20 araç çekirdek grup olarak kullanılır
```

**Not:** Optimize versiyonlar büyük veri setleri için tasarlanmıştır (50,000+ araç). Normal versiyonlar küçük-orta boy veri setleri için uygundur (10-2,000 araç).

---

## ⚠️ Önemli Notlar

1. **Dosya Yolları:** Tüm dosyalarda mutlak yol kullanılmıştır. Yeni bilgisayarda çalıştırmadan önce mutlaka güncelleyin.

2. **Bellek Kullanımı:** Büyük veri setleri için optimize versiyonları kullanın. Normal versiyonlar büyük veri setlerinde bellek sorunlarına yol açabilir.

3. **XGBoost:** XGBoost kütüphanesi opsiyoneldir. Yüklü değilse ilgili scriptler hata verecektir.

4. **Rapor Klasörleri:** Rapor klasörleri otomatik oluşturulur, manuel oluşturmanıza gerek yoktur.

5. **Veri Seti:** CSV dosyasında gerekli kolonların bulunduğundan emin olun (make, model, year, price, vb.).

---

## 📊 Çıktı Formatı

Her model çalıştırıldığında:
- Konsol çıktısı: İlerleme bilgileri ve sonuçlar
- HTML raporu: İlgili klasörde detaylı analiz raporu

Model karşılaştırma analizi çalıştırıldığında:
- `analiz_raporlari/MODEL_KARSILASTIRMA_ANALIZI_{CORE_POOL_SIZE}.html` dosyası oluşturulur

---

## 🔍 Sorun Giderme

### Hata: "FileNotFoundError"
- CSV dosya yolunu kontrol edin
- Dosya yolunu güncelleyin (mutlak veya göreli yol)

### Hata: "ModuleNotFoundError"
- Eksik kütüphaneyi yükleyin: `pip install [kütüphane_adı]`

### Hata: "Yeterli araç yok"
- `CORE_POOL_SIZE` değerini küçültün
- CSV dosyasında yeterli veri olduğundan emin olun

### Performans Sorunları
- Optimize versiyonları kullanın
- `CORE_POOL_SIZE` değerini küçültün
- Daha güçlü bir bilgisayar kullanın

---

## 📝 Özet

- **Normal versiyonlar:** Küçük veri setleri, detaylı analiz
- **Optimize versiyonlar:** Büyük veri setleri, hızlı işleme
- **Raporlar:** HTML formatında, ilgili klasörlerde
- **Bağımlılıklar:** pandas, numpy, scikit-learn, networkx, matplotlib, beautifulsoup4, xgboost (opsiyonel)

