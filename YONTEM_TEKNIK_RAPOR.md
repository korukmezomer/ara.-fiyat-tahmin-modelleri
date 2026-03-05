# Yöntem - Teknik Rapor

## 1. Veri Seti Özellikleri

### 1.1. Veri Seti Yapısı

Bu çalışmada kullanılan veri seti, araç fiyat tahmini için hazırlanmış bir veri setidir. Veri seti aşağıdaki özellikleri içermektedir:

#### Kategorik Özellikler (12 özellik)
| Özellik | Açıklama | Örnek Değerler |
|---------|----------|----------------|
| `make` | Araç markası | Toyota, Ford, BMW |
| `model` | Araç modeli | Camry, F-150, 3 Series |
| `transmission` | Şanzıman tipi | Automatic, Manual |
| `fuel_type` | Yakıt tipi | Gasoline, Diesel, Electric |
| `drivetrain` | Çekiş sistemi | FWD, RWD, AWD |
| `body_type` | Araç tipi | Sedan, SUV, Truck |
| `exterior_color` | Dış renk | Black, White, Silver |
| `interior_color` | İç renk | Black, Beige, Gray |
| `accident_history` | Kaza geçmişi | None, Minor, Major |
| `seller_type` | Satıcı tipi | Dealer, Private |
| `condition` | Araç durumu | Excellent, Good, Fair |
| `trim` | Trim seviyesi | Base, Premium, Luxury |

#### Sayısal Özellikler (8 özellik)
| Özellik | Açıklama | Tolerans Değeri | Açıklama |
|---------|----------|-----------------|----------|
| `price` | Araç fiyatı (hedef değişken) | ±2500 | Ortalama ~19400, Std ~13000 |
| `mileage` | Kilometre | ±12000 | Ortalama ~119000, Std ~72000 |
| `engine_hp` | Motor gücü (HP) | ±25 | Ortalama ~235, Std ~93 |
| `mileage_per_year` | Yıllık kilometre | ±2500 | Ortalama ~14900, Std ~5800 |
| `brand_popularity` | Marka popülaritesi | ±0.001 | Tüm değerler ~0.04 |
| `year` | Üretim yılı | ±2 | Ortalama ~2017, Std ~3.9 |
| `owner_count` | Sahip sayısı | ±1 | Değerler 1-5 arası |
| `vehicle_age` | Araç yaşı | ±2 | Ortalama ~8, Std ~3.8 |

### 1.2. Veri Ön İşleme

Tüm modeller için ortak veri ön işleme adımları:

1. **Kategorik Değişken Kodlama**: Label Encoding kullanılarak kategorik değişkenler sayısal değerlere dönüştürülür
2. **Eksik Değer İşleme**: Sayısal kolonlardaki eksik değerler medyan ile doldurulur
3. **Veri Normalizasyonu**: Bazı modeller için özellik ölçeklendirme uygulanır

#### 1.2.1. Veri Ön İşleme Akış Şeması

```mermaid
flowchart TD
    A[Ham Veri Seti CSV] --> B[Veri Yükleme: pandas.read_csv]
    B --> C[Kolon Kontrolü: Tüm Gerekli Kolonlar Var mı?]
    C -->|Hayır| D[HATA: Eksik Kolonlar]
    C -->|Evet| E[Veri Tipi Kontrolü]
    E --> F[Her Kolon İçin]
    F --> G{Kolon Tipi?}
    G -->|Kategorik object/category| H[Label Encoding Uygula]
    G -->|Sayısal numeric| I[Eksik Değer Kontrolü]
    H --> J[Kategorik Değerleri Sayısal Değerlere Dönüştür]
    J --> K[Örnek: Toyota→0, Ford→1, BMW→2]
    K --> L{Bir Sonraki Kolon Var mı?}
    I --> M{Eksik Değer Var mı?}
    M -->|Evet| N[Medyan Değer ile Doldur]
    M -->|Hayır| L
    N --> L
    L -->|Evet| F
    L -->|Hayır| O[Ön İşlenmiş Veri Seti Hazır]
    O --> P[Özellik Matrisi X ve Hedef Vektörü y Oluştur]
    P --> Q[Model Eğitimi İçin Hazır]
```

#### 1.2.2. Veri Ön İşleme Detayları

**Label Encoding:**
- Her kategorik değer benzersiz bir sayısal değere dönüştürülür
- Örnek: `make` kolonu için: Toyota=0, Ford=1, BMW=2, ...
- Sklearn'in `LabelEncoder` sınıfı kullanılır

**Eksik Değer İşleme:**
- Sayısal kolonlardaki eksik değerler (NaN) medyan ile doldurulur
- Medyan, aykırı değerlere karşı daha dayanıklıdır
- Formül: `değer.fillna(değer.median())`

**Veri Dönüşümü:**
- Tüm özellikler sayısal formata dönüştürülür
- Hedef değişken (price) ayrı tutulur
- Özellik matrisi X (n × m) ve hedef vektörü y (n × 1) oluşturulur

---

## 2. Modeller ve Yöntemler

### 2.1. Doğrusal Regresyon (Linear Regression)

#### 2.1.1. Yöntem Açıklaması

Doğrusal Regresyon, bağımsız değişkenler (özellikler) ile bağımlı değişken (fiyat) arasındaki doğrusal ilişkiyi modelleyen basit bir makine öğrenmesi yöntemidir. En küçük kareler yöntemi (Ordinary Least Squares - OLS) kullanılarak, gerçek değerler ile tahmin edilen değerler arasındaki kareler toplamını minimize eden katsayılar bulunur.

**Matematiksel Formül:**
```
y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ + ε
```

Burada:
- `y`: Tahmin edilen fiyat (bağımlı değişken)
- `x₁, x₂, ..., xₙ`: Özellikler (bağımsız değişkenler)
- `β₀`: Y-kesişimi (bias)
- `β₁, β₂, ..., βₙ`: Ağırlık katsayıları
- `ε`: Hata terimi

**Katsayı Hesaplama (OLS):**
```
β = (XᵀX)⁻¹Xᵀy
```

Burada:
- `X`: Özellik matrisi (n × m)
- `y`: Hedef değişken vektörü (n × 1)
- `β`: Katsayı vektörü (m × 1)

**Maliyet Fonksiyonu:**
```
J(β) = (1/2n) × Σᵢ₌₁ⁿ (yᵢ - ŷᵢ)²
```

Bu fonksiyon minimize edilerek optimal katsayılar bulunur.

#### 2.1.2. Akış Şeması

```mermaid
flowchart TD
    A[Veri Seti Yükle] --> B[Veri Ön İşleme]
    B --> C[Kategorik Özellikleri Encode Et]
    C --> D[Eksik Değerleri Doldur]
    D --> E[Çekirdek Grup Oluştur N araç]
    E --> F[Test Aracı Seç]
    F --> G[Çekirdek Araçları Kullanarak Model Eğit]
    G --> H[OLS ile Katsayıları Hesapla: β = XᵀX⁻¹Xᵀy]
    H --> I[Test Aracının Fiyatını Tahmin Et: y = β₀ + β₁x₁ + ... + βₙxₙ]
    I --> J[Hata Hesapla: |y_gerçek - y_tahmin|]
    J --> K[Skor = -Hata]
    K --> L{Tüm Test Araçları<br/>İşlendi mi?}
    L -->|Hayır| F
    L -->|Evet| M[Sonuçları Sırala ve Raporla]
```

#### 2.1.3. Detaylı Algoritma Açıklaması

**Adım 1: Veri Hazırlama**
- Kategorik özellikler Label Encoding ile sayısal değerlere dönüştürülür
- Eksik değerler medyan ile doldurulur
- Özellik matrisi X ve hedef vektörü y oluşturulur

**Adım 2: Model Eğitimi**
- Normal denklemler kullanılarak katsayılar hesaplanır: `β = (XᵀX)⁻¹Xᵀy`
- Alternatif olarak gradient descent kullanılabilir (büyük veri setleri için)
- Katsayılar, gerçek değerler ile tahminler arasındaki kareler toplamını minimize eder

**Adım 3: Tahmin**
- Yeni bir araç için: `ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ`
- Her özellik değeri kendi katsayısı ile çarpılır ve toplanır

**Adım 4: Değerlendirme**
- Mutlak hata: `MAE = |y_gerçek - y_tahmin|`
- Kare hata: `MSE = (y_gerçek - y_tahmin)²`
- R² skoru: Modelin açıkladığı varyans oranı

#### 2.1.4. Sözde Kod (Pseudocode)

```
FONKSIYON LinearRegression_Tahmin(core_vehicles, test_vehicle):
    // 1. Veri hazırlama
    X_core = core_vehicles[özellikler]  // Eğitim verisi
    y_core = core_vehicles[fiyat]        // Eğitim hedefi
    X_test = test_vehicle[özellikler]    // Test verisi
    
    // 2. Model eğitimi
    model = LinearRegression()
    model.fit(X_core, y_core)  // En küçük kareler yöntemi
    
    // 3. Tahmin
    y_pred = model.predict(X_test)
    
    // 4. Hata hesaplama
    hata = |y_gerçek - y_pred|
    skor = -hata  // Düşük hata = yüksek skor
    
    DÖNDÜR skor
```

#### 2.1.5. Artıları ve Eksileri

| Artıları | Eksileri |
|----------|----------|
| ✅ Basit ve anlaşılır | ❌ Doğrusal olmayan ilişkileri yakalayamaz |
| ✅ Hızlı eğitim ve tahmin | ❌ Özellikler arası etkileşimleri modelleyemez |
| ✅ Yorumlanabilir (katsayılar anlamlı) | ❌ Aykırı değerlere hassas |
| ✅ Küçük veri setlerinde iyi çalışır | ❌ Karmaşık ilişkileri öğrenemez |
| ✅ Overfitting riski düşük | ❌ Yüksek boyutlu verilerde zayıf |

---

### 2.2. Karar Ağacı (Decision Tree)

#### 2.2.1. Yöntem Açıklaması

Karar Ağacı, veriyi özelliklere göre bölerek (split) ağaç yapısında karar kuralları oluşturan bir yöntemdir. Her düğüm bir özellik, her dal bir karar kuralı, her yaprak bir tahmin değeri temsil eder. Recursive binary splitting (özyinelemeli ikili bölme) kullanarak en iyi bölme noktalarını bulur.

**Algoritma Mantığı:**
1. En iyi bölme noktasını bul (information gain veya gini impurity)
2. Veriyi iki alt kümeye böl
3. Her alt küme için tekrarla (recursive)
4. Durma kriterine ulaşınca dur (max_depth, min_samples_split)

**Bölme Kriteri (Regression için):**
```
MSE = (1/n) × Σ(yᵢ - ȳ)²
```

Her bölme için MSE azaltılır:
```
MSE_split = (n_left/n) × MSE_left + (n_right/n) × MSE_right
```

En düşük `MSE_split` değerine sahip özellik ve eşik değeri seçilir.

**Information Gain (Sınıflandırma için):**
```
IG = H(S) - Σ (|Sᵢ|/|S|) × H(Sᵢ)
```

Burada `H(S)` entropi, `Sᵢ` alt kümelerdir.

#### 2.2.2. Akış Şeması

```mermaid
flowchart TD
    A[Veri Seti Yükle] --> B[Veri Ön İşleme]
    B --> C[Çekirdek Grup Oluştur N araç]
    C --> D[Test Aracı Seç]
    D --> E[Karar Ağacı Oluştur]
    E --> F{Kök Düğüm: Tüm Veri}
    F --> G[Her Özellik İçin Bölme Noktası Bul]
    G --> H[MSE Hesapla: Her Bölme İçin]
    H --> I[En İyi Bölme Noktasını Seç]
    I --> J{Derinlik < max_depth<br/>VE<br/>Örnek Sayısı > min_samples_split?}
    J -->|Evet| K[Veriyi İki Alt Kümeye Böl]
    K --> L[Sol Alt Ağaç Oluştur]
    K --> M[Sağ Alt Ağaç Oluştur]
    L --> G
    M --> G
    J -->|Hayır| N[Yaprak Düğüm: Ortalama Değer]
    N --> O[Test Aracını Ağaçta Gezin]
    O --> P[Yaprak Düğümdeki Değeri Tahmin Olarak Al]
    P --> Q[Hata Hesapla: |y_gerçek - y_tahmin|]
    Q --> R[Skor = -Hata]
    R --> S{Tüm Test Araçları<br/>İşlendi mi?}
    S -->|Hayır| D
    S -->|Evet| T[Sonuçları Sırala ve Raporla]
```

#### 2.2.3. Detaylı Algoritma Açıklaması

**Adım 1: Ağaç Oluşturma (Recursive Splitting)**
- Başlangıç: Tüm veri kök düğümde
- Her düğüm için:
  - Her özellik için tüm olası bölme noktalarını dene
  - Her bölme için MSE hesapla
  - En düşük MSE'ye sahip bölmeyi seç
  - Veriyi iki alt kümeye böl

**Adım 2: Durma Kriterleri**
- `max_depth`: Maksimum derinlik (5)
- `min_samples_split`: Bölme için minimum örnek sayısı (50)
- `min_samples_leaf`: Yaprak için minimum örnek sayısı (20)
- Bu kriterlerden biri sağlanırsa yaprak düğüm oluştur

**Adım 3: Yaprak Düğüm Değeri**
- Yaprak düğümdeki tüm örneklerin ortalama değeri tahmin olarak kullanılır:
```
ŷ_leaf = (1/n_leaf) × Σᵢ₌₁ⁿˡᵉᵃᶠ yᵢ
```

**Adım 4: Tahmin**
- Yeni bir araç için:
  - Kök düğümden başla
  - Karar kurallarına göre aşağı in
  - Yaprak düğüme ulaş
  - Yaprak düğümün değerini tahmin olarak kullan

#### 2.2.4. Sözde Kod (Pseudocode)

```
FONKSIYON DecisionTree_Tahmin(core_vehicles, test_vehicle):
    // 1. Veri hazırlama
    X_core = core_vehicles[özellikler]
    y_core = core_vehicles[fiyat]
    X_test = test_vehicle[özellikler]
    
    // 2. Model eğitimi (overfitting önleme parametreleri)
    model = DecisionTreeRegressor(
        max_depth = 5,              // Maksimum derinlik
        min_samples_split = 50,     // Bölme için minimum örnek
        min_samples_leaf = 20,      // Yaprak için minimum örnek
        max_features = 'sqrt'       // Her bölmede kullanılacak özellik sayısı
    )
    model.fit(X_core, y_core)
    
    // 3. Tahmin
    y_pred = model.predict(X_test)
    
    // 4. Hata hesaplama
    hata = |y_gerçek - y_pred|
    skor = -hata
    
    DÖNDÜR skor
```

#### 2.2.5. Artıları ve Eksileri

| Artıları | Eksileri |
|----------|----------|
| ✅ Doğrusal olmayan ilişkileri yakalayabilir | ❌ Overfitting'e eğilimli |
| ✅ Yorumlanabilir (karar kuralları görülebilir) | ❌ Küçük veri değişikliklerine hassas |
| ✅ Kategorik ve sayısal özellikleri birlikte kullanabilir | ❌ Yüksek varyans (instability) |
| ✅ Özellik ölçeklendirme gerektirmez | ❌ Global optimum bulamayabilir |
| ✅ Eksik değerleri işleyebilir | ❌ Tek ağaç genelde zayıf performans gösterir |

---

### 2.3. Rastgele Orman (Random Forest)

#### 2.3.1. Yöntem Açıklaması

Rastgele Orman, birden fazla karar ağacının birleşiminden oluşan bir ensemble yöntemidir. Her ağaç farklı veri alt kümeleri ve özellik alt kümeleri ile eğitilir, sonuçlar ortalaması alınır (bagging). Bu yaklaşım, tek bir ağacın yüksek varyansını azaltır ve daha stabil tahminler üretir.

**Algoritma Mantığı:**
1. N adet karar ağacı oluştur (n_estimators = 100)
2. Her ağaç için:
   - Bootstrap sampling ile veri alt kümesi seç (yerine koyarak örnekleme)
   - Rastgele özellik alt kümesi seç (max_features = 'sqrt')
   - Ağacı eğit
3. Tüm ağaçların tahminlerinin ortalamasını al

**Bootstrap Sampling:**
- Orijinal veri setinden yerine koyarak rastgele örnekler seçilir
- Her ağaç farklı bir bootstrap örneği ile eğitilir
- Bu, ağaçlar arası çeşitliliği artırır

**Rastgele Özellik Seçimi:**
- Her bölme için rastgele özellik alt kümesi seçilir
- `max_features = 'sqrt'`: √(toplam_özellik_sayısı) kadar özellik
- Bu, ağaçlar arası korelasyonu azaltır

**Matematiksel Formül:**
```
ŷ = (1/N) × Σᵢ₌₁ᴺ ŷᵢ
```

Burada:
- `ŷ`: Final tahmin
- `N`: Ağaç sayısı (100)
- `ŷᵢ`: i. ağacın tahmini

**Varyans Azaltma:**
```
Var(ŷ_RF) = (1/N) × Var(ŷ_tree) + (1 - 1/N) × Cov(ŷᵢ, ŷⱼ)
```

Ağaçlar arası korelasyon düşük olduğunda varyans önemli ölçüde azalır.

#### 2.3.2. Akış Şeması

```mermaid
flowchart TD
    A[Veri Seti Yükle] --> B[Veri Ön İşleme]
    B --> C[Çekirdek Grup Oluştur N araç]
    C --> D[Test Aracı Seç]
    D --> E[N Ağaç Oluştur n_estimators=100]
    E --> F[Ağaç Sayacı: i = 1]
    F --> G[Bootstrap Sampling: Veri Alt Kümesi Seç]
    G --> H[Rastgele Özellik Alt Kümesi Seç max_features='sqrt']
    H --> I[Karar Ağacı Eğit]
    I --> J{i < N?}
    J -->|Evet| K[i = i + 1]
    K --> G
    J -->|Hayır| L[Tüm Ağaçlar Hazır]
    L --> M[Test Aracını Her Ağaçta Gezin]
    M --> N[Her Ağaçtan Tahmin Al]
    N --> O[Tüm Tahminlerin Ortalamasını Al: ŷ = 1/N × Σŷᵢ]
    O --> P[Hata Hesapla: |y_gerçek - y_tahmin|]
    P --> Q[Skor = -Hata]
    Q --> R{Tüm Test Araçları<br/>İşlendi mi?}
    R -->|Hayır| D
    R -->|Evet| S[Sonuçları Sırala ve Raporla]
```

#### 2.3.3. Detaylı Algoritma Açıklaması

**Adım 1: Bootstrap Sampling**
- Her ağaç için orijinal veri setinden yerine koyarak örnekleme yapılır
- Örnek boyutu genelde orijinal veri seti boyutu ile aynıdır
- Bazı örnekler birden fazla kez seçilir, bazıları hiç seçilmez (out-of-bag)

**Adım 2: Rastgele Özellik Seçimi**
- Her bölme için rastgele özellik alt kümesi seçilir
- `max_features = 'sqrt'`: √(toplam_özellik) kadar özellik
- Bu, ağaçlar arası çeşitliliği artırır ve overfitting'i azaltır

**Adım 3: Ağaç Eğitimi**
- Her ağaç, kendi bootstrap örneği ve rastgele özellik seçimi ile eğitilir
- Karar ağacı algoritması kullanılır (MSE minimizasyonu)

**Adım 4: Tahmin (Aggregation)**
- Yeni bir araç için:
  - Her ağaçtan tahmin al
  - Tüm tahminlerin ortalamasını hesapla
  - Bu ortalama final tahmindir

**Adım 5: Out-of-Bag (OOB) Skoru**
- Her ağaç için, bootstrap'ta seçilmeyen örnekler OOB örnekleridir
- OOB örnekleri ile model performansı değerlendirilebilir
- Bu, ayrı bir validation seti gerektirmez

#### 2.3.4. Sözde Kod (Pseudocode)

```
FONKSIYON RandomForest_Tahmin(core_vehicles, test_vehicle):
    // 1. Veri hazırlama
    X_core = core_vehicles[özellikler]
    y_core = core_vehicles[fiyat]
    X_test = test_vehicle[özellikler]
    
    // 2. Model eğitimi
    model = RandomForestRegressor(
        n_estimators = 100,         // Ağaç sayısı
        max_depth = 10,             // Maksimum derinlik
        min_samples_split = 5,      // Bölme için minimum örnek
        min_samples_leaf = 2,       // Yaprak için minimum örnek
        max_features = 'sqrt',      // Rastgele özellik seçimi
        random_state = 42
    )
    model.fit(X_core, y_core)
    
    // 3. Tahmin (tüm ağaçların ortalaması)
    y_pred = model.predict(X_test)  // Otomatik olarak ortalaması alınır
    
    // 4. Hata hesaplama
    hata = |y_gerçek - y_pred|
    skor = -hata
    
    DÖNDÜR skor
```

#### 2.3.5. Artıları ve Eksileri

| Artıları | Eksileri |
|----------|----------|
| ✅ Overfitting riski düşük (ensemble etkisi) | ❌ Yorumlanabilirlik düşük (çok sayıda ağaç) |
| ✅ Yüksek doğruluk (genelde) | ❌ Daha yavaş eğitim (çok ağaç) |
| ✅ Aykırı değerlere dayanıklı | ❌ Daha fazla bellek kullanımı |
| ✅ Özellik önem sıralaması yapabilir | ❌ Model boyutu büyük |
| ✅ Karmaşık ilişkileri öğrenebilir | ❌ Hiperparametre ayarı önemli |

---

### 2.4. XGBoost (Extreme Gradient Boosting)

#### 2.4.1. Yöntem Açıklaması

XGBoost, gradient boosting algoritmasının optimize edilmiş bir versiyonudur. Zayıf öğrenicileri (weak learners) sıralı olarak birleştirerek güçlü bir model oluşturur. Her yeni ağaç, önceki ağaçların hatalarını düzeltmeye çalışır. XGBoost, gradient boosting'in hız, ölçeklenebilirlik ve doğruluk açısından optimize edilmiş versiyonudur.

**Algoritma Mantığı:**
1. İlk tahmin: Ortalama değer veya sabit değer
2. Her iterasyonda (t = 1, 2, ..., T):
   - Önceki modellerin hatalarını hesapla (gradient ve hessian)
   - Bu hataları minimize eden yeni ağaç eğit
   - Yeni ağacı önceki modele ekle (learning rate ile)
3. Tüm ağaçların toplamı final tahmini verir

**Gradient ve Hessian Hesaplama:**
```
gᵢ = ∂L(yᵢ, ŷᵢ^(t-1)) / ∂ŷᵢ^(t-1)  // Gradient (birinci türev)
hᵢ = ∂²L(yᵢ, ŷᵢ^(t-1)) / ∂(ŷᵢ^(t-1))²  // Hessian (ikinci türev)
```

Burada `L` loss fonksiyonudur (MSE için: `L = (y - ŷ)²`).

**Ağaç Eğitimi (Gain Hesaplama):**
```
Gain = (1/2) × [G_L²/(H_L + λ) + G_R²/(H_R + λ) - (G_L + G_R)²/(H_L + H_R + λ)] - γ
```

Burada:
- `G_L, G_R`: Sol ve sağ alt ağacın gradient toplamları
- `H_L, H_R`: Sol ve sağ alt ağacın hessian toplamları
- `λ`: L2 regularization parametresi
- `γ`: Minimum gain (pruning için)

**Matematiksel Formül:**
```
ŷᵢ^(t) = ŷᵢ^(t-1) + η × f_t(xᵢ)
```

Burada:
- `ŷᵢ^(t)`: t. iterasyondan sonra i. örnek için tahmin
- `η`: Learning rate (0.1)
- `f_t`: t. ağaç fonksiyonu

**Final Tahmin:**
```
ŷᵢ = Σₜ₌₁ᵀ f_t(xᵢ)
```

#### 2.4.2. Akış Şeması

```mermaid
flowchart TD
    A[Veri Seti Yükle] --> B[Veri Ön İşleme]
    B --> C[Çekirdek Grup Oluştur N araç]
    C --> D[Test Aracı Seç]
    D --> E[İlk Tahmin: Ortalama Değer]
    E --> F[İterasyon Sayacı: t = 1]
    F --> G[Gradient ve Hessian Hesapla]
    G --> H[gᵢ = ∂L/∂ŷ, hᵢ = ∂²L/∂ŷ²]
    H --> I[Yeni Ağaç Eğit: Gradient ve Hessian Kullan]
    I --> J[Her Bölme İçin Gain Hesapla]
    J --> K[En Yüksek Gain'e Sahip Bölmeyi Seç]
    K --> L{Derinlik < max_depth?}
    L -->|Evet| M[Devam Et: Alt Ağaçlar Oluştur]
    M --> J
    L -->|Hayır| N[Ağaç Tamamlandı]
    N --> O[Yeni Tahmin: ŷ^(t) = ŷ^(t-1) + η × f_t]
    O --> P{t < T?<br/>T = n_estimators}
    P -->|Evet| Q[t = t + 1]
    Q --> G
    P -->|Hayır| R[Final Tahmin: ŷ = Σf_t]
    R --> S[Hata Hesapla: |y_gerçek - y_tahmin|]
    S --> T[Skor = -Hata]
    T --> U{Tüm Test Araçları<br/>İşlendi mi?}
    U -->|Hayır| D
    U -->|Evet| V[Sonuçları Sırala ve Raporla]
```

#### 2.4.3. Detaylı Algoritma Açıklaması

**Adım 1: İlk Tahmin**
- Tüm örnekler için ortalama değer veya sabit bir değer kullanılır
- `ŷᵢ^(0) = (1/n) × Σyᵢ` veya `ŷᵢ^(0) = 0`

**Adım 2: Gradient ve Hessian Hesaplama**
- Her iterasyonda, mevcut tahminlerin hataları hesaplanır
- MSE loss için:
  - `gᵢ = 2 × (ŷᵢ - yᵢ)` (gradient)
  - `hᵢ = 2` (hessian, sabit)

**Adım 3: Ağaç Eğitimi**
- Gradient ve hessian değerleri kullanılarak yeni ağaç eğitilir
- Her bölme için gain hesaplanır
- En yüksek gain'e sahip bölme seçilir
- Regularization (λ, γ) overfitting'i önler

**Adım 4: Model Güncelleme**
- Yeni ağaç, önceki modele learning rate ile eklenir
- `ŷᵢ^(t) = ŷᵢ^(t-1) + η × f_t(xᵢ)`
- Küçük learning rate (0.1) yavaş ama stabil öğrenme sağlar

**Adım 5: Early Stopping**
- Validation set üzerinde performans takip edilir
- Performans artmıyorsa eğitim durdurulur
- Overfitting'i önler

**XGBoost Optimizasyonları:**
- **Paralel İşleme**: Ağaç eğitimi paralel yapılabilir
- **Sparse Matrix Desteği**: Eksik değerler otomatik işlenir
- **Cache Optimizasyonu**: Veri cache'lenerek hız artırılır
- **Approximate Algorithm**: Büyük veri setleri için yaklaşık algoritma

#### 2.4.4. Sözde Kod (Pseudocode)

```
FONKSIYON XGBoost_Tahmin(core_vehicles, test_vehicle):
    // 1. Veri hazırlama
    X_core = core_vehicles[özellikler]
    y_core = core_vehicles[fiyat]
    X_test = test_vehicle[özellikler]
    
    // 2. Model eğitimi
    model = XGBRegressor(
        n_estimators = 100,         // Ağaç sayısı (iterasyon)
        max_depth = 6,              // Maksimum derinlik
        learning_rate = 0.1,       // Öğrenme hızı
        random_state = 42
    )
    model.fit(X_core, y_core)
    
    // 3. Tahmin (tüm ağaçların toplamı)
    y_pred = model.predict(X_test)
    
    // 4. Hata hesaplama
    hata = |y_gerçek - y_pred|
    skor = -hata
    
    DÖNDÜR skor
```

#### 2.4.5. Artıları ve Eksileri

| Artıları | Eksileri |
|----------|----------|
| ✅ Çok yüksek doğruluk (genelde en iyi) | ❌ Overfitting riski yüksek |
| ✅ Büyük veri setlerinde hızlı | ❌ Hiperparametre ayarı kritik |
| ✅ Eksik değerleri otomatik işler | ❌ Yorumlanabilirlik zor |
| ✅ Regularization içerir (L1, L2) | ❌ Model karmaşıklığı yüksek |
| ✅ Paralel işleme desteği | ❌ Eğitim süresi uzun olabilir |

---

### 2.5. Malatya Merkezilik (Graph-Based Centrality)

#### 2.5.1. Yöntem Açıklaması

Malatya Merkezilik, graf teorisi tabanlı bir merkezilik ölçüsüdür. Araçları düğüm (node), benzerlikleri kenar (edge) olarak modelleyen bir graf oluşturur ve her düğümün merkezilik skorunu hesaplar. Bu yöntem, fiyat tahmini yapmak yerine, araçların graf içindeki merkezilik pozisyonunu ölçer.

**Graf Yapısı:**
- **Düğümler (Nodes)**: Araçlar (vehicles)
- **Kenarlar (Edges)**: Benzerlik ilişkileri (ağırlıklı, weighted)
- **Kenar Ağırlığı**: İki araç arasındaki benzer özellik sayısı (4-10 arası)

**Graf Oluşturma:**
- Her araç bir düğüm olarak temsil edilir
- İki araç arasında en az `min_weight` (4) benzerlik varsa kenar oluşturulur
- Kenar ağırlığı, benzer özellik sayısına eşittir

**Benzerlik Hesaplama (Sadece 10 Önemli Özellik):**
1. `make` (marka) - En önemli
2. `model` (model) - Make aynıysa kontrol edilir
3. `year` (yıl)
4. `price` (fiyat)
5. `body_type` (araç tipi)
6. `fuel_type` (yakıt tipi)
7. `mileage` (kilometre)
8. `transmission` (şanzıman)
9. `drivetrain` (çekiş sistemi)
10. `condition` (durum)

**Atlanan Özellikler (Birbirine Bağlı Olanlar):**
- `vehicle_age` → `year` ile bağlı
- `mileage_per_year` → `mileage` ile bağlı
- `exterior_color`, `interior_color` → Daha az önemli
- `accident_history`, `seller_type`, `trim` → Daha az önemli
- `engine_hp`, `owner_count`, `brand_popularity` → Daha az önemli

**Malatya Merkezilik Formülü:**
```
MC(vᵢ) = Σⱼ∈N(vᵢ) (d(vᵢ) / d(vⱼ))
```

Burada:
- `MC(vᵢ)`: i. düğümün Malatya Merkezilik skoru
- `N(vᵢ)`: i. düğümün komşuları
- `d(vᵢ)`: i. düğümün ağırlıklı derecesi (weighted degree)
- `d(vⱼ)`: j. düğümün ağırlıklı derecesi

**Ağırlıklı Derece (Weighted Degree):**
```
d(vᵢ) = Σⱼ∈N(vᵢ) w(vᵢ, vⱼ)
```

Burada `w(vᵢ, vⱼ)` i ve j düğümleri arasındaki kenar ağırlığıdır (benzer özellik sayısı).

**Merkezilik Yorumu:**
- Yüksek MC skoru: Düğüm, yüksek ağırlıklı dereceye sahip ve komşularına göre daha merkezi
- Düşük MC skoru: Düğüm, düşük ağırlıklı dereceye sahip veya komşularına göre daha az merkezi
- MC = 0: Düğümün hiç komşusu yok (izole düğüm)

#### 2.5.2. Akış Şeması

```mermaid
flowchart TD
    A[Veri Seti Yükle] --> B[Veri Ön İşleme]
    B --> C[Çekirdek Grup Oluştur N araç]
    C --> D[Çekirdek Graf Oluştur]
    D --> E[Her Araç Çifti İçin]
    E --> F[Benzerlik Ağırlığı Hesapla]
    F --> G{Make Aynı mı?}
    G -->|Evet| H[Model Kontrolü]
    G -->|Hayır| I[Model Kontrolü Atla]
    H --> J[Diğer 8 Özelliği Kontrol Et]
    I --> J
    J --> K[Toplam Benzerlik Ağırlığı]
    K --> L{Ağırlık >= min_weight?}
    L -->|Evet| M[Kenar Ekle: weight = ağırlık]
    L -->|Hayır| N[Kenar Ekleme]
    M --> O{Tüm Çiftler<br/>Kontrol Edildi mi?}
    N --> O
    O -->|Hayır| E
    O -->|Evet| P[Çekirdek Graf Hazır]
    P --> Q[Test Aracı Seç]
    Q --> R[Test Aracının Çekirdek Araçlarla Benzerliklerini Hesapla]
    R --> S[Test Aracının Ağırlıklı Derecesini Hesapla: d_test]
    S --> T[Her Komşu İçin MC Hesapla]
    T --> U[d_core_updated = d_core_original + w_test_core]
    U --> V[Oran = d_test / d_core_updated]
    V --> W[Tüm Oranları Topla: MC = Σ oran]
    W --> X{Tüm Test Araçları<br/>İşlendi mi?}
    X -->|Hayır| Q
    X -->|Evet| Y[Sonuçları Sırala ve Raporla]
```

#### 2.5.3. Detaylı Algoritma Açıklaması

**Adım 1: Benzerlik Ağırlığı Hesaplama**
- İki araç arasında 10 önemli özellik kontrol edilir
- Her eşleşen özellik için +1 ağırlık eklenir
- Kategorik özellikler: Birebir eşitlik kontrolü
- Sayısal özellikler: Tolerans değerleri içinde benzerlik kontrolü
- Toplam ağırlık 4-10 arası olabilir

**Adım 2: Graf Oluşturma**
- Her araç bir düğüm olarak eklenir
- Her araç çifti için benzerlik ağırlığı hesaplanır
- Ağırlık ≥ min_weight (4) ise kenar eklenir
- Graf, ağırlıklı, yönsüz (undirected) bir graftır

**Adım 3: Ağırlıklı Derece Hesaplama**
- Her düğüm için, tüm komşularına olan kenar ağırlıklarının toplamı hesaplanır
- `d(vᵢ) = Σⱼ∈N(vᵢ) w(vᵢ, vⱼ)`
- Yüksek ağırlıklı derece = daha fazla ve daha güçlü bağlantılar

**Adım 4: Malatya Merkezilik Hesaplama**
- Her düğüm için, komşularıyla olan oranlar toplanır
- `MC(vᵢ) = Σⱼ∈N(vᵢ) (d(vᵢ) / d(vⱼ))`
- Yüksek MC skoru = düğüm, komşularına göre daha merkezi

**Adım 5: Test Aracı İçin MC Hesaplama**
- Test aracı çekirdek grafa eklenmez (sanal olarak)
- Test aracının çekirdek araçlarla benzerlikleri hesaplanır
- Test aracının ağırlıklı derecesi hesaplanır
- Her komşu için güncellenmiş derece hesaplanır (çekirdek + test kenarı)
- MC skoru hesaplanır

#### 2.5.6. Benzerlik Hesaplama Akış Şeması

```mermaid
flowchart TD
    A[İki Araç: Arac1 ve Arac2] --> B[Make Kontrolü]
    B --> C{Make Aynı mı?}
    C -->|Evet| D[Make Ağırlığı: +1]
    C -->|Hayır| E[Make Ağırlığı: +0]
    D --> F[Model Kontrolü]
    E --> G[Model Kontrolü Atla]
    F --> H{Model Aynı mı?}
    H -->|Evet| I[Model Ağırlığı: +1]
    H -->|Hayır| J[Model Ağırlığı: +0]
    I --> K[Diğer Özellikler: year, price, body_type, fuel_type, mileage, transmission, drivetrain, condition]
    J --> K
    G --> K
    K --> L[Her Özellik İçin]
    L --> M{Özellik Tipi?}
    M -->|Kategorik| N[Değerler Eşit mi?]
    M -->|Sayısal| O[Fark Hesapla: |val1 - val2|]
    N -->|Evet| P[Ağırlık: +1]
    N -->|Hayır| Q[Ağırlık: +0]
    O --> R{Fark <= Tolerans?}
    R -->|Evet| P
    R -->|Hayır| Q
    P --> S{Tüm Özellikler<br/>Kontrol Edildi mi?}
    Q --> S
    S -->|Hayır| L
    S -->|Evet| T[Toplam Ağırlık Hesapla]
    T --> U{Ağırlık >= min_weight?}
    U -->|Evet| V[Kenar Oluştur: weight = toplam_ağırlık]
    U -->|Hayır| W[Kenar Oluşturma]
```

#### 2.5.4. Sözde Kod (Pseudocode) - Detaylı Versiyon

```
// ============================================================
// FONKSIYON 1: Benzerlik Ağırlığı Hesaplama
// ============================================================
// Bu fonksiyon, iki araç arasındaki benzerlik ağırlığını hesaplar
// Sadece 10 önemli özelliğe bakar (birbirine bağlı özellikler hariç)
// Girdi: arac1, arac2 (iki araç verisi)
// Çıktı: ağırlık (0-10 arası, benzer özellik sayısı)

FONKSIYON Benzerlik_Ağırlığı_Hesapla(arac1, arac2, min_ağırlık):
    // Başlangıç değerleri
    ağırlık = 0
    make_aynı = YANLIŞ
    
    // ============================================================
    // ADIM 1: Make (Marka) Kontrolü
    // ============================================================
    // Make en önemli özelliktir, önce kontrol edilir
    // Make farklıysa model de farklı olur, bu yüzden model kontrolü atlanabilir
    
    EĞER arac1.make DEĞERİ VAR VE arac1.make != NULL VE arac1.make != NaN:
        EĞER arac2.make DEĞERİ VAR VE arac2.make != NULL VE arac2.make != NaN:
            EĞER arac1.make == arac2.make:
                ağırlık = ağırlık + 1
                make_aynı = DOĞRU
                YAZDIR "Make eşleşti: " + arac1.make + " (+1 ağırlık)"
            DEĞİLSE:
                make_aynı = YANLIŞ
                YAZDIR "Make farklı: " + arac1.make + " vs " + arac2.make
        DEĞİLSE:
            YAZDIR "UYARI: arac2.make değeri eksik veya geçersiz"
    DEĞİLSE:
        YAZDIR "UYARI: arac1.make değeri eksik veya geçersiz"
    
    // ============================================================
    // ADIM 2: Model Kontrolü (Sadece Make Aynıysa)
    // ============================================================
    // Make farklıysa model de farklı olur, kontrol etmeye gerek yok
    // Bu optimizasyon, gereksiz hesaplamaları önler
    
    EĞER make_aynı == DOĞRU:
        EĞER arac1.model DEĞERİ VAR VE arac1.model != NULL VE arac1.model != NaN:
            EĞER arac2.model DEĞERİ VAR VE arac2.model != NULL VE arac2.model != NaN:
                EĞER arac1.model == arac2.model:
                    ağırlık = ağırlık + 1
                    YAZDIR "Model eşleşti: " + arac1.model + " (+1 ağırlık)"
                DEĞİLSE:
                    YAZDIR "Model farklı: " + arac1.model + " vs " + arac2.model
            DEĞİLSE:
                YAZDIR "UYARI: arac2.model değeri eksik veya geçersiz"
        DEĞİLSE:
            YAZDIR "UYARI: arac1.model değeri eksik veya geçersiz"
    DEĞİLSE:
        YAZDIR "Make farklı olduğu için model kontrolü atlandı"
    
    // ============================================================
    // ADIM 3: Diğer Önemli Özelliklerin Kontrolü
    // ============================================================
    // Kalan 8 önemli özellik kontrol edilir:
    // - Kategorik: body_type, fuel_type, transmission, drivetrain, condition
    // - Sayısal: year, price, mileage
    
    KATEGORIK_OZELLIKLER = [body_type, fuel_type, transmission, drivetrain, condition]
    SAYISAL_OZELLIKLER = [year, price, mileage]
    
    // Tolerans değerleri (sayısal özellikler için)
    TOLERANS = {
        year: 2,        // ±2 yıl tolerans
        price: 2500,    // ±2500 TL tolerans
        mileage: 12000  // ±12000 km tolerans
    }
    
    // ============================================================
    // ADIM 3.1: Kategorik Özelliklerin Kontrolü
    // ============================================================
    // Kategorik özellikler için birebir eşitlik kontrolü yapılır
    
    HER özellik İÇİN KATEGORIK_OZELLIKLER:
        EĞER arac1[özellik] DEĞERİ VAR VE arac1[özellik] != NULL VE arac1[özellik] != NaN:
            EĞER arac2[özellik] DEĞERİ VAR VE arac2[özellik] != NULL VE arac2[özellik] != NaN:
                EĞER arac1[özellik] == arac2[özellik]:
                    ağırlık = ağırlık + 1
                    YAZDIR özellik + " eşleşti: " + arac1[özellik] + " (+1 ağırlık)"
                DEĞİLSE:
                    YAZDIR özellik + " farklı: " + arac1[özellik] + " vs " + arac2[özellik]
            DEĞİLSE:
                YAZDIR "UYARI: arac2." + özellik + " değeri eksik veya geçersiz"
        DEĞİLSE:
            YAZDIR "UYARI: arac1." + özellik + " değeri eksik veya geçersiz"
    
    // ============================================================
    // ADIM 3.2: Sayısal Özelliklerin Kontrolü
    // ============================================================
    // Sayısal özellikler için tolerans değerleri içinde benzerlik kontrolü yapılır
    
    HER özellik İÇİN SAYISAL_OZELLIKLER:
        EĞER arac1[özellik] DEĞERİ VAR VE arac1[özellik] != NULL VE arac1[özellik] != NaN:
            EĞER arac2[özellik] DEĞERİ VAR VE arac2[özellik] != NULL VE arac2[özellik] != NaN:
                // Sayısal değerlere dönüştür
                DENEME:
                    değer1 = SAYIYA_DÖNÜŞTÜR(arac1[özellik])
                    değer2 = SAYIYA_DÖNÜŞTÜR(arac2[özellik])
                    
                    // Mutlak fark hesapla
                    fark = MUTLAK_DEĞER(değer1 - değer2)
                    
                    // Tolerans değerini al
                    tolerans = TOLERANS[özellik]
                    
                    // Tolerans kontrolü
                    EĞER tolerans == 0:
                        // Tolerans yok, birebir eşitlik gerekli
                        EĞER değer1 == değer2:
                            ağırlık = ağırlık + 1
                            YAZDIR özellik + " eşit: " + değer1 + " (+1 ağırlık)"
                        DEĞİLSE:
                            YAZDIR özellik + " farklı: " + değer1 + " vs " + değer2
                    DEĞİLSE:
                        // Tolerans var, benzerlik kontrolü
                        EĞER fark <= tolerans:
                            ağırlık = ağırlık + 1
                            YAZDIR özellik + " benzer: " + değer1 + " vs " + değer2 + " (fark: " + fark + " <= " + tolerans + ") (+1 ağırlık)"
                        DEĞİLSE:
                            YAZDIR özellik + " farklı: " + değer1 + " vs " + değer2 + " (fark: " + fark + " > " + tolerans + ")"
                YAKALA HATA:
                    YAZDIR "HATA: " + özellik + " değerleri sayıya dönüştürülemedi"
            DEĞİLSE:
                YAZDIR "UYARI: arac2." + özellik + " değeri eksik veya geçersiz"
        DEĞİLSE:
            YAZDIR "UYARI: arac1." + özellik + " değeri eksik veya geçersiz"
    
    // ============================================================
    // ADIM 4: Sonuç Döndürme
    // ============================================================
    YAZDIR "Toplam benzerlik ağırlığı: " + ağırlık + " / 10"
    DÖNDÜR ağırlık

// ============================================================
// FONKSIYON 2: Graf Oluşturma
// ============================================================
// Bu fonksiyon, araç listesinden bir graf oluşturur
// Girdi: araç_listesi (araç verileri listesi), min_ağırlık (minimum benzerlik eşiği)
// Çıktı: G (ağırlıklı, yönsüz graf)

FONKSIYON Graf_Oluştur(araç_listesi, min_ağırlık):
    // ============================================================
    // ADIM 1: Boş Graf Oluşturma
    // ============================================================
    G = BOŞ_GRAF()  // Ağırlıklı, yönsüz (undirected, weighted) graf
    
    YAZDIR "Graf oluşturuluyor: " + LEN(araç_listesi) + " araç"
    
    // ============================================================
    // ADIM 2: Düğümleri (Nodes) Ekleme
    // ============================================================
    // Her araç bir düğüm olarak grafa eklenir
    // Düğüm özellikleri, araç verilerini içerir
    
    düğüm_sayacı = 0
    HER araç İÇİN araç_listesi:
        G.EKLE_DÜĞÜM(araç.id, {
            make: araç.make,
            model: araç.model,
            year: araç.year,
            price: araç.price,
            body_type: araç.body_type,
            fuel_type: araç.fuel_type,
            mileage: araç.mileage,
            transmission: araç.transmission,
            drivetrain: araç.drivetrain,
            condition: araç.condition,
            // ... diğer özellikler
        })
        düğüm_sayacı = düğüm_sayacı + 1
    
    YAZDIR "Düğümler eklendi: " + düğüm_sayacı + " düğüm"
    
    // ============================================================
    // ADIM 3: Kenarları (Edges) Ekleme
    // ============================================================
    // Her araç çifti için benzerlik ağırlığı hesaplanır
    // Ağırlık >= min_ağırlık ise kenar eklenir
    // O(n²) karmaşıklık: n araç için n×(n-1)/2 karşılaştırma
    
    toplam_karşılaştırma = 0
    kenar_sayacı = 0
    
    YAZDIR "Kenarlar hesaplanıyor..."
    
    HER i İÇİN 0..LEN(araç_listesi):
        // İlerleme göstergesi (büyük veri setleri için)
        EĞER i % 100 == 0:
            ilerleme = (i / LEN(araç_listesi)) * 100
            YAZDIR "İlerleme: " + ilerleme + "% (" + i + "/" + LEN(araç_listesi) + ")"
        
        arac1 = araç_listesi[i]
        
        HER j İÇİN (i+1)..LEN(araç_listesi):
            arac2 = araç_listesi[j]
            
            // Benzerlik ağırlığı hesapla
            ağırlık = Benzerlik_Ağırlığı_Hesapla(arac1, arac2, min_ağırlık)
            toplam_karşılaştırma = toplam_karşılaştırma + 1
            
            // Kenar ekleme koşulu
            EĞER ağırlık >= min_ağırlık:
                G.EKLE_KENAR(arac1.id, arac2.id, ağırlık=ağırlık)
                kenar_sayacı = kenar_sayacı + 1
                YAZDIR "Kenar eklendi: " + arac1.id + " <-> " + arac2.id + " (ağırlık: " + ağırlık + ")"
            DEĞİLSE:
                YAZDIR "Kenar eklenmedi: " + arac1.id + " <-> " + arac2.id + " (ağırlık: " + ağırlık + " < " + min_ağırlık + ")"
    
    YAZDIR "Kenarlar eklendi: " + kenar_sayacı + " kenar"
    YAZDIR "Toplam karşılaştırma: " + toplam_karşılaştırma
    
    DÖNDÜR G

// ============================================================
// FONKSIYON 3: Ağırlıklı Derece Hesaplama
// ============================================================
// Bu fonksiyon, bir düğümün ağırlıklı derecesini hesaplar
// Ağırlıklı derece = tüm komşulara olan kenar ağırlıklarının toplamı
// Girdi: G (graf), düğüm_id (düğüm kimliği)
// Çıktı: ağırlıklı_derece (sayısal değer)

FONKSIYON Ağırlıklı_Derece_Hesapla(G, düğüm_id):
    ağırlıklı_derece = 0.0
    
    // Düğümün komşularını al
    komşular = G.KOMŞULAR(düğüm_id)
    
    // Her komşu için kenar ağırlığını topla
    HER komşu_id İÇİN komşular:
        kenar_ağırlığı = G.KENAR_AĞIRLIĞI(düğüm_id, komşu_id)
        ağırlıklı_derece = ağırlıklı_derece + kenar_ağırlığı
        YAZDIR "Komşu " + komşu_id + ": kenar ağırlığı = " + kenar_ağırlığı
    
    YAZDIR "Düğüm " + düğüm_id + " ağırlıklı derecesi: " + ağırlıklı_derece
    DÖNDÜR ağırlıklı_derece

// ============================================================
// FONKSIYON 4: Çekirdek Graf için Malatya Merkezilik Hesaplama
// ============================================================
// Bu fonksiyon, çekirdek graf içindeki tüm düğümlerin MC skorlarını hesaplar
// Girdi: G (çekirdek graf)
// Çıktı: mc_skorları (düğüm_id -> MC_skoru eşlemesi)

FONKSIYON Çekirdek_Malatya_Merkezilik_Hesapla(G):
    mc_skorları = {}  // Boş sözlük (dictionary)
    
    // Önce tüm düğümlerin ağırlıklı derecelerini hesapla ve cache'le
    ağırlıklı_derece_cache = {}
    
    YAZDIR "Ağırlıklı dereceler hesaplanıyor..."
    HER düğüm_id İÇİN G.TÜM_DÜĞÜMLER():
        ağırlıklı_derece = Ağırlıklı_Derece_Hesapla(G, düğüm_id)
        ağırlıklı_derece_cache[düğüm_id] = ağırlıklı_derece
    
    YAZDIR "Malatya Merkezilik skorları hesaplanıyor..."
    
    // Her düğüm için MC skorunu hesapla
    HER düğüm_id İÇİN G.TÜM_DÜĞÜMLER():
        d_vi = ağırlıklı_derece_cache[düğüm_id]
        
        // Eğer düğümün hiç komşusu yoksa, MC = 0
        EĞER d_vi == 0:
            mc_skorları[düğüm_id] = 0.0
            YAZDIR "Düğüm " + düğüm_id + ": izole düğüm, MC = 0.0"
            DEVAM_ET  // Bir sonraki düğüme geç
        
        // Komşuları al
        komşular = G.KOMŞULAR(düğüm_id)
        toplam_oran = 0.0
        
        // Her komşu için oran hesapla ve topla
        HER komşu_id İÇİN komşular:
            d_vj = ağırlıklı_derece_cache[komşu_id]
            
            // Sıfıra bölme kontrolü
            EĞER d_vj > 0:
                oran = d_vi / d_vj
                toplam_oran = toplam_oran + oran
                YAZDIR "Düğüm " + düğüm_id + " -> Komşu " + komşu_id + ": " + d_vi + " / " + d_vj + " = " + oran
            DEĞİLSE:
                YAZDIR "UYARI: Komşu " + komşu_id + " ağırlıklı derecesi 0, atlandı"
        
        mc_skorları[düğüm_id] = toplam_oran
        YAZDIR "Düğüm " + düğüm_id + " MC skoru: " + toplam_oran
    
    DÖNDÜR mc_skorları

// ============================================================
// FONKSIYON 5: Test Aracı İçin Malatya Merkezilik Hesaplama
// ============================================================
// Bu fonksiyon, bir test aracının çekirdek grafa eklenmesi durumunda
// alacağı MC skorunu hesaplar (test aracı gerçekte grafa eklenmez)
// Girdi: G (çekirdek graf), test_arac (test aracı verisi), çekirdek_araçlar (çekirdek araç listesi)
// Çıktı: mc_skoru (test aracının MC skoru)

FONKSIYON Test_Aracı_Malatya_Merkezilik_Hesapla(G, test_arac, çekirdek_araçlar, min_ağırlık):
    YAZDIR "Test aracı için MC skoru hesaplanıyor: Arac ID = " + test_arac.id
    
    // ============================================================
    // ADIM 1: Test Aracının Çekirdek Araçlarla Benzerliklerini Hesapla
    // ============================================================
    // Test aracı grafa eklenmez, sadece benzerlikler hesaplanır
    
    test_kenarları = {}  // {çekirdek_araç_id: kenar_ağırlığı}
    test_ağırlıklı_derece = 0.0
    
    YAZDIR "Test aracının çekirdek araçlarla benzerlikleri hesaplanıyor..."
    
    HER çekirdek_araç İÇİN çekirdek_araçlar:
        // Benzerlik ağırlığı hesapla
        ağırlık = Benzerlik_Ağırlığı_Hesapla(test_arac, çekirdek_araç, min_ağırlık)
        
        // Eğer ağırlık yeterliyse, kenar oluştur (sanal olarak)
        EĞER ağırlık >= min_ağırlık:
            test_kenarları[çekirdek_araç.id] = ağırlık
            test_ağırlıklı_derece = test_ağırlıklı_derece + ağırlık
            YAZDIR "Test aracı <-> Çekirdek arac " + çekirdek_araç.id + ": ağırlık = " + ağırlık
        DEĞİLSE:
            YAZDIR "Test aracı <-> Çekirdek arac " + çekirdek_araç.id + ": ağırlık = " + ağırlık + " (yetersiz)"
    
    YAZDIR "Test aracının toplam ağırlıklı derecesi: " + test_ağırlıklı_derece
    YAZDIR "Test aracının komşu sayısı: " + LEN(test_kenarları)
    
    // ============================================================
    // ADIM 2: MC Skorunu Hesaplama
    // ============================================================
    // Eğer test aracının hiç komşusu yoksa, MC = 0
    
    EĞER test_ağırlıklı_derece == 0:
        YAZDIR "Test aracının hiç komşusu yok, MC = 0.0"
        DÖNDÜR 0.0
    
    // Çekirdek grafın ağırlıklı derecelerini cache'le (bir kez hesapla)
    çekirdek_ağırlıklı_derece_cache = {}
    HER çekirdek_id İÇİN test_kenarları.ANAHTARLAR():
        çekirdek_ağırlıklı_derece = Ağırlıklı_Derece_Hesapla(G, çekirdek_id)
        çekirdek_ağırlıklı_derece_cache[çekirdek_id] = çekirdek_ağırlıklı_derece
    
    // MC skorunu hesapla
    toplam_oran = 0.0
    
    YAZDIR "MC skoru hesaplanıyor..."
    
    HER çekirdek_id, kenar_ağırlığı İÇİN test_kenarları.ÖĞELER():
        // Çekirdek aracın orijinal ağırlıklı derecesi
        çekirdek_ağırlıklı_derece_original = çekirdek_ağırlıklı_derece_cache[çekirdek_id]
        
        // Test aracı eklendiğinde çekirdek aracın güncellenmiş derecesi
        // (Orijinal derece + test aracıyla olan kenar ağırlığı)
        çekirdek_ağırlıklı_derece_updated = çekirdek_ağırlıklı_derece_original + kenar_ağırlığı
        
        // Sıfıra bölme kontrolü
        EĞER çekirdek_ağırlıklı_derece_updated > 0:
            // Oran hesapla: d_test / d_core_updated
            oran = test_ağırlıklı_derece / çekirdek_ağırlıklı_derece_updated
            toplam_oran = toplam_oran + oran
            
            YAZDIR "Çekirdek arac " + çekirdek_id + ":"
            YAZDIR "  - Orijinal derece: " + çekirdek_ağırlıklı_derece_original
            YAZDIR "  - Test kenarı ağırlığı: " + kenar_ağırlığı
            YAZDIR "  - Güncellenmiş derece: " + çekirdek_ağırlıklı_derece_updated
            YAZDIR "  - Oran: " + test_ağırlıklı_derece + " / " + çekirdek_ağırlıklı_derece_updated + " = " + oran
        DEĞİLSE:
            YAZDIR "UYARI: Çekirdek arac " + çekirdek_id + " güncellenmiş derecesi 0, atlandı"
    
    YAZDIR "Test aracının MC skoru: " + toplam_oran
    DÖNDÜR toplam_oran

// ============================================================
// FONKSIYON 6: Ana Malatya Merkezilik Algoritması
// ============================================================
// Bu fonksiyon, tüm süreci yönetir: graf oluşturma, çekirdek MC hesaplama, test MC hesaplama
// Girdi: veri_seti (tüm araç verileri), core_pool_size (çekirdek grup boyutu), min_ağırlık (minimum benzerlik eşiği)
// Çıktı: çekirdek_mc_skorları, test_mc_skorları (sıralı listeler)

FONKSIYON Malatya_Merkezilik_Ana_Algoritma(veri_seti, core_pool_size, min_ağırlık):
    YAZDIR "=========================================="
    YAZDIR "MALATYA MERKEZİLİK ALGORİTMASI BAŞLADI"
    YAZDIR "=========================================="
    
    // ============================================================
    // AŞAMA 1: Veri Hazırlama
    // ============================================================
    YAZDIR "AŞAMA 1: Veri Hazırlama"
    
    çekirdek_araç_indisleri = [0, 1, 2, ..., core_pool_size - 1]
    test_araç_indisleri = [core_pool_size, core_pool_size + 1, ..., 2 * core_pool_size - 1]
    
    çekirdek_araçlar = []
    HER i İÇİN çekirdek_araç_indisleri:
        çekirdek_araçlar.EKLE(veri_seti[i])
    
    test_araçlar = []
    HER i İÇİN test_araç_indisleri:
        test_araçlar.EKLE(veri_seti[i])
    
    YAZDIR "Çekirdek araç sayısı: " + LEN(çekirdek_araçlar)
    YAZDIR "Test araç sayısı: " + LEN(test_araçlar)
    
    // ============================================================
    // AŞAMA 2: Çekirdek Graf Oluşturma
    // ============================================================
    YAZDIR ""
    YAZDIR "AŞAMA 2: Çekirdek Graf Oluşturma"
    
    G_çekirdek = Graf_Oluştur(çekirdek_araçlar, min_ağırlık)
    
    YAZDIR "Çekirdek graf oluşturuldu:"
    YAZDIR "  - Düğüm sayısı: " + G_çekirdek.DÜĞÜM_SAYISI()
    YAZDIR "  - Kenar sayısı: " + G_çekirdek.KENAR_SAYISI()
    
    // ============================================================
    // AŞAMA 3: Çekirdek Araçların MC Skorlarını Hesaplama
    // ============================================================
    YAZDIR ""
    YAZDIR "AŞAMA 3: Çekirdek Araçların MC Skorlarını Hesaplama"
    
    çekirdek_mc_skorları = Çekirdek_Malatya_Merkezilik_Hesapla(G_çekirdek)
    
    // Sonuçları sırala (yüksekten düşüğe)
    çekirdek_sonuç_listesi = []
    HER düğüm_id, mc_skoru İÇİN çekirdek_mc_skorları.ÖĞELER():
        araç_verisi = çekirdek_araçlar[düğüm_id]
        araç_bilgisi = araç_verisi.make + " " + araç_verisi.model + " (Yıl: " + araç_verisi.year + ")"
        çekirdek_sonuç_listesi.EKLE((düğüm_id, mc_skoru, araç_bilgisi))
    
    çekirdek_sonuç_listesi.SIRALA(mc_skoru, AZALAN_SIRALAMA)
    
    YAZDIR "Çekirdek araçların MC skorları hesaplandı ve sıralandı"
    
    // ============================================================
    // AŞAMA 4: Test Araçlarının MC Skorlarını Hesaplama
    // ============================================================
    YAZDIR ""
    YAZDIR "AŞAMA 4: Test Araçlarının MC Skorlarını Hesaplama"
    
    test_sonuç_listesi = []
    
    HER i İÇİN 0..LEN(test_araçlar):
        // İlerleme göstergesi
        EĞER i % 10 == 0 VEYA i == 0 VEYA i == LEN(test_araçlar) - 1:
            ilerleme = ((i + 1) / LEN(test_araçlar)) * 100
            YAZDIR "İlerleme: " + ilerleme + "% (" + (i + 1) + "/" + LEN(test_araçlar) + ")"
        
        test_arac = test_araçlar[i]
        
        // Test aracının MC skorunu hesapla
        mc_skoru = Test_Aracı_Malatya_Merkezilik_Hesapla(G_çekirdek, test_arac, çekirdek_araçlar, min_ağırlık)
        
        // Sonuçları kaydet
        araç_bilgisi = test_arac.make + " " + test_arac.model + " (Yıl: " + test_arac.year + ")"
        test_sonuç_listesi.EKLE((test_arac.id, mc_skoru, araç_bilgisi))
    
    // Sonuçları sırala (yüksekten düşüğe)
    test_sonuç_listesi.SIRALA(mc_skoru, AZALAN_SIRALAMA)
    
    YAZDIR "Test araçlarının MC skorları hesaplandı ve sıralandı"
    
    // ============================================================
    // AŞAMA 5: Sonuçları Döndürme
    // ============================================================
    YAZDIR ""
    YAZDIR "=========================================="
    YAZDIR "MALATYA MERKEZİLİK ALGORİTMASI TAMAMLANDI"
    YAZDIR "=========================================="
    
    DÖNDÜR çekirdek_sonuç_listesi, test_sonuç_listesi
```

#### 2.5.5. Artıları ve Eksileri

| Artıları | Eksileri |
|----------|----------|
| ✅ Graf teorisi tabanlı, yeni bir yaklaşım | ❌ Hesaplama maliyeti yüksek (O(n²)) |
| ✅ Benzerlik tabanlı, yorumlanabilir | ❌ Büyük veri setlerinde yavaş |
| ✅ Özellik seçimi optimize edilmiş (10 özellik) | ❌ Graf yapısına bağımlı |
| ✅ Merkezilik skoru anlamlı | ❌ Minimum benzerlik eşiği kritik |
| ✅ Fiyat tahmini yapmaz, merkezilik ölçer | ❌ Diğer modellerle direkt karşılaştırılamaz |

---

## 3. Model Karşılaştırması

### 3.1. Genel Karşılaştırma Tablosu

| Özellik | Linear Regression | Decision Tree | Random Forest | XGBoost | Malatya Merkezilik |
|---------|-------------------|---------------|---------------|---------|---------------------|
| **Yöntem Tipi** | Parametrik | Non-parametrik | Ensemble (Bagging) | Ensemble (Boosting) | Graf Teorisi |
| **Karmaşıklık** | Düşük | Orta | Yüksek | Çok Yüksek | Çok Yüksek |
| **Eğitim Hızı** | Çok Hızlı | Hızlı | Orta | Yavaş | Çok Yavaş |
| **Tahmin Hızı** | Çok Hızlı | Hızlı | Orta | Hızlı | Yavaş |
| **Doğruluk** | Düşük-Orta | Orta | Yüksek | Çok Yüksek | Farklı (Merkezilik) |
| **Yorumlanabilirlik** | Çok Yüksek | Yüksek | Orta | Düşük | Yüksek |
| **Overfitting Riski** | Düşük | Yüksek | Düşük | Orta-Yüksek | Düşük |
| **Özellik Etkileşimi** | Hayır | Evet | Evet | Evet | Evet (Graf) |
| **Doğrusal Olmayan İlişkiler** | Hayır | Evet | Evet | Evet | Evet |
| **Aykırı Değer Hassasiyeti** | Yüksek | Düşük | Düşük | Düşük | Orta |
| **Bellek Kullanımı** | Düşük | Düşük | Yüksek | Yüksek | Çok Yüksek |
| **Hiperparametre Sayısı** | Az | Orta | Çok | Çok | Az |

### 3.2. Kullanım Senaryoları

| Senaryo | Önerilen Model | Neden |
|---------|----------------|-------|
| Hızlı prototip | Linear Regression | En hızlı, basit |
| Yorumlanabilirlik önemli | Linear Regression, Decision Tree | Katsayılar ve kurallar görülebilir |
| Yüksek doğruluk gerekli | XGBoost, Random Forest | En iyi performans |
| Küçük veri seti | Linear Regression, Decision Tree | Overfitting riski düşük |
| Büyük veri seti | XGBoost, Random Forest | Ölçeklenebilir |
| Benzerlik analizi | Malatya Merkezilik | Graf tabanlı yaklaşım |
| Gerçek zamanlı tahmin | Linear Regression | En hızlı tahmin |

### 3.3. Performans Karşılaştırması (Beklenen)

| Model | Eğitim Süresi | Tahmin Süresi | Doğruluk (R²) | Hata (MAE) |
|-------|---------------|---------------|---------------|------------|
| Linear Regression | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| Decision Tree | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| Random Forest | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| XGBoost | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| Malatya Merkezilik | ⭐ | ⭐⭐ | - | - |

*Not: Malatya Merkezilik fiyat tahmini yapmaz, merkezilik skoru hesaplar.*

---

## 4. Çalışma Prensibi (Tüm Modeller İçin Ortak)

### 4.1. Çekirdek-Test Yaklaşımı

Tüm modeller aynı çalışma prensibini kullanır:

1. **Çekirdek Grup Oluşturma**: İlk N aracı çekirdek grup olarak belirle
2. **Test Grubu**: Sonraki N aracı test grubu olarak belirle
3. **Her Test Aracı İçin**:
   - Çekirdek araçları kullanarak model eğit
   - Test aracının fiyatını tahmin et (veya merkezilik skorunu hesapla)
   - Gerçek değer ile karşılaştır
   - Skor hesapla

### 4.2. Genel Akış Şeması (Tüm Modeller)

```mermaid
flowchart TD
    A[Veri Seti Yükle] --> B[Veri Ön İşleme]
    B --> C[Kategorik Özellikleri Encode Et]
    C --> D[Eksik Değerleri Doldur]
    D --> E[Çekirdek Grup: İlk N Araç]
    E --> F[Test Grubu: Sonraki N Araç]
    F --> G[Test Aracı Seç]
    G --> H{Model Tipi?}
    H -->|Linear Regression| I[Doğrusal Regresyon Modeli Eğit]
    H -->|Decision Tree| J[Karar Ağacı Modeli Eğit]
    H -->|Random Forest| K[Rastgele Orman Modeli Eğit]
    H -->|XGBoost| L[XGBoost Modeli Eğit]
    H -->|Malatya Merkezilik| M[Graf Oluştur ve MC Hesapla]
    I --> N[Tahmin Yap]
    J --> N
    K --> N
    L --> N
    M --> O[MC Skoru Hesapla]
    N --> P[Hata Hesapla: |y_gerçek - y_tahmin|]
    P --> Q[Skor = -Hata]
    O --> R[Skor = MC Değeri]
    Q --> S{Tüm Test Araçları<br/>İşlendi mi?}
    R --> S
    S -->|Hayır| G
    S -->|Evet| T[Sonuçları Sırala]
    T --> U[En Yüksek Skorlu Araçları Belirle]
    U --> V[HTML Rapor Oluştur]
```

### 4.3. Skor Hesaplama

**Fiyat Tahmin Modelleri İçin:**
```
Hata = |Gerçek_Fiyat - Tahmin_Edilen_Fiyat|
Skor = -Hata  // Düşük hata = yüksek skor
```

**Malatya Merkezilik İçin:**
```
Skor = MC(vᵢ) = Σⱼ∈N(vᵢ) (d(vᵢ) / d(vⱼ))
// Yüksek merkezilik = yüksek skor
```

---

## 5. Optimizasyonlar

### 5.1. Performans Optimizasyonları

Tüm modeller için uygulanan optimizasyonlar:

1. **Veri Cache'leme**: Araç verileri önceden cache'lenir
2. **NumPy Array Kullanımı**: DataFrame yerine NumPy array (daha hızlı)
3. **Toplu İşleme**: Mümkün olduğunda toplu tahmin
4. **İlerleme Göstergesi**: Büyük veri setleri için ilerleme takibi

### 5.2. Overfitting Önleme

**Decision Tree:**
- `max_depth = 5` (sığ ağaç)
- `min_samples_split = 50` (yeterli örnek)
- `min_samples_leaf = 20` (yaprak kontrolü)

**Random Forest:**
- `max_depth = 10`
- `min_samples_split = 5`
- `max_features = 'sqrt'` (rastgele özellik seçimi)

**XGBoost:**
- `max_depth = 6`
- `learning_rate = 0.1` (küçük adımlar)
- Regularization parametreleri

---

## 6. Özet ve Sonuç

### 6.1. Yöntem Özeti

Bu çalışmada beş farklı yöntem karşılaştırılmıştır:

| Model | Temel Yaklaşım | Güçlü Yönler | Zayıf Yönler |
|-------|----------------|--------------|--------------|
| **Doğrusal Regresyon** | Parametrik, doğrusal ilişki | Basit, hızlı, yorumlanabilir | Doğrusal olmayan ilişkileri yakalayamaz |
| **Karar Ağacı** | Non-parametrik, ağaç yapısı | Doğrusal olmayan ilişkiler, yorumlanabilir | Overfitting riski yüksek |
| **Rastgele Orman** | Ensemble (Bagging), çoklu ağaç | Yüksek doğruluk, overfitting riski düşük | Yorumlanabilirlik düşük |
| **XGBoost** | Ensemble (Boosting), gradient | En yüksek doğruluk, ölçeklenebilir | Overfitting riski, karmaşık |
| **Malatya Merkezilik** | Graf teorisi, benzerlik | Benzerlik analizi, yorumlanabilir | Hesaplama maliyeti yüksek |

### 6.2. Model Seçim Kriterleri

**Hız Öncelikli:**
- Doğrusal Regresyon → En hızlı eğitim ve tahmin

**Doğruluk Öncelikli:**
- XGBoost → Genelde en yüksek doğruluk
- Random Forest → Yüksek doğruluk, daha stabil

**Yorumlanabilirlik Öncelikli:**
- Doğrusal Regresyon → Katsayılar anlamlı
- Karar Ağacı → Karar kuralları görülebilir
- Malatya Merkezilik → Benzerlik ilişkileri görülebilir

**Küçük Veri Seti:**
- Doğrusal Regresyon → Overfitting riski düşük
- Karar Ağacı → Parametrelerle kontrol edilebilir

**Büyük Veri Seti:**
- XGBoost → Ölçeklenebilir, hızlı
- Random Forest → Paralel işleme

**Benzerlik Analizi:**
- Malatya Merkezilik → Graf tabanlı yaklaşım

### 6.3. Sonuç

Her yöntemin kendine özgü artıları ve eksileri vardır. Kullanım senaryosuna göre uygun model seçilmelidir:

- **Hızlı prototip ve basit modeller** için: Doğrusal Regresyon
- **Yorumlanabilir ve doğrusal olmayan ilişkiler** için: Karar Ağacı
- **Yüksek doğruluk ve stabilite** için: Random Forest
- **En yüksek doğruluk** için: XGBoost
- **Benzerlik ve merkezilik analizi** için: Malatya Merkezilik

Tüm modeller, çekirdek-test yaklaşımı kullanılarak değerlendirilmiş ve sonuçlar karşılaştırılmıştır.

