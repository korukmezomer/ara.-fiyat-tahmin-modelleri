import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from datetime import datetime
import os
import warnings

warnings.filterwarnings("ignore")

# =====================================================
# AYARLAR
# =====================================================
CORE_POOL_SIZE = 2000
TOP_N = 20

CSV_PATH = "/Users/omerkorukmez/Desktop/veri madenciliği/malatyamerkeziliködevi/dataset/vehicle_price_prediction.csv"

# =====================================================
# VERİ ÖN İŞLEME
# =====================================================
def preprocess_data(df):
    df = df.copy()

    # Tüm kategorik kolonları otomatik tespit et (price hariç)
    # Sayısal olmayan tüm kolonları encode et
    for col in df.columns:
        if col != 'price':  # price kolonunu atla
            if df[col].dtype == 'object' or df[col].dtype.name == 'category':
                # Kategorik kolon - encode et
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
            elif df[col].dtype not in [np.int64, np.int32, np.float64, np.float32]:
                # Diğer non-numeric tipler - encode et
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))

    # Sayısal kolonlardaki eksik değerleri doldur
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col].fillna(df[col].median(), inplace=True)

    return df

# =====================================================
# HTML RAPOR
# =====================================================
def generate_html_report(results):
    os.makedirs("random_forest", exist_ok=True)

    file_name = "random_forest/RASTGELE_ORMAN_(RANDOM_FOREST)_CEKIRDEK_TEST_RAPORU_50000.html"

    html = f"""
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Rastgele Orman (Random Forest) Çekirdek Test Raporu</title>
        <style>
            body {{ font-family: Arial, sans-serif; background-color: #f4f4f4; margin: 20px; }}
            h1 {{ text-align: center; color: #333; }}
            h2 {{ color: #555; border-bottom: 2px solid #ccc; padding-bottom: 5px; }}
            h3 {{ color: #666; margin-top: 30px; }}
            .container {{ width: 90%; margin: auto; background-color: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
            th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
            th {{ background-color: #f0f0f0; }}
            tr:nth-child(even) {{ background-color: #f9f9f9; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Rastgele Orman (Random Forest) Çekirdek Test Raporu</h1>
            <p><strong>Rapor Tarihi:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>Eğitim (Çekirdek) Araç Sayısı:</strong> {CORE_POOL_SIZE}</p>
            <p><strong>Test Araç Sayısı:</strong> {CORE_POOL_SIZE}</p>
            
            <h2>En Doğru Tahmin Edilen {TOP_N} Araç</h2>
            <p>Çekirdek {CORE_POOL_SIZE} araca eklendiğinde model tahmin doğruluğuna göre sıralama (en iyi tahmin edilen {TOP_N} araç gösteriliyor):</p>
            <table>
                <tr>
                    <th>Sıra</th>
                    <th>Araç ID</th>
                    <th>Tahmin Skoru</th>
                    <th>Araç Bilgisi</th>
                </tr>
    """

    for i, (vid, score, info) in enumerate(results, start=1):
        # Skor negatif olduğu için daha okunabilir format
        error_value = abs(score)  # Hata değeri (pozitif)
        html += f"""
                <tr>
                    <td>{i}</td>
                    <td>{vid}</td>
                    <td>{score:.2f}</td>
                    <td>{info}</td>
                </tr>
        """

    html += """
            </table>
            
            <h3>Model Açıklaması</h3>
            <p>
                Bu rapor, araç fiyat tahmini için Rastgele Orman modeli kullanılarak oluşturulmuştur.
                Rastgele orman yöntemi, birden fazla karar ağacı kullanan bir yöntem olduğundan,
                karar ağacının yanması ve doğru çalışmaması durumunda daha doğru sonuçlar üreten bir modeldir.
                Çekirdek grup içindeki tüm araçlar kullanılarak tek bir model eğitilmiş
                ve test grubundaki her aracın tahmin doğruluğu hesaplanmıştır.
            </p>
            
            <h3>Tahmin Skoru Hesaplama Detayları</h3>
            <p>
                Her araç için tahmin skoru, modelin o aracın fiyatını ne kadar doğru tahmin edebildiğine göre hesaplanır:
            </p>
            <ol>
                <li><strong>Model Eğitimi:</strong>
                    <ul>
                        <li>İlk {CORE_POOL_SIZE} araç (çekirdek grup) kullanılarak bir Rastgele Orman modeli eğitilir.</li>
                        <li>Model parametreleri: n_estimators=300, max_depth=20, min_samples_split=5, min_samples_leaf=2</li>
                    </ul>
                </li>
                <li><strong>Fiyat Tahmini:</strong>
                    <ul>
                        <li>Eğitilen model kullanılarak test grubundaki (sonraki {CORE_POOL_SIZE} araç) her aracın fiyatı tahmin edilir.</li>
                        <li>Gerçek fiyat ile tahmin edilen fiyat arasındaki mutlak hata hesaplanır.</li>
                        <li>Formül: Tahmin_Hatası = |Gerçek_Fiyat - Tahmin_Edilen_Fiyat|</li>
                    </ul>
                </li>
                <li><strong>Skor Hesaplama:</strong>
                    <ul>
                        <li>Düşük hata = yüksek skor (daha iyi tahmin edilen araçlar daha üstte)</li>
                        <li>Skor = -Tahmin_Hatası (negatif hata: küçükten büyüğe sıralama için)</li>
                        <li>En yüksek skorlu araçlar = En iyi tahmin edilen araçlar</li>
                    </ul>
                </li>
            </ol>
            <p>
                <strong>Sıralama Mantığı:</strong> Araçlar tahmin doğruluğuna göre sıralanır. 
                En iyi tahmin edilen araçlar (en düşük hata) en üstte, en kötü tahmin edilen araçlar (en yüksek hata) en altta yer alır.
            </p>
        </div>
    </body>
    </html>
    """

    with open(file_name, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"✅ HTML rapor oluşturuldu: {file_name}")

# =====================================================
# ANA PROGRAM
# =====================================================
if __name__ == "__main__":
    print("📥 Veri yükleniyor...")
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        print(f"❌ HATA: '{CSV_PATH}' dosyası bulunamadı.")
        exit(1)
    except Exception as e:
        print(f"❌ Veri yüklenirken bir hata oluştu: {e}")
        exit(1)

    # Veri kontrolü
    required_size = CORE_POOL_SIZE * 2
    if len(df) < required_size:
        print(f"❌ HATA: Yeterli araç yok. {required_size} araca ihtiyaç var ama {len(df)} araç var.")
        exit(1)

    print("⚙️ Ön işleme yapılıyor...")
    # ÖNEMLİ: Önce eğitim ve test setlerini ayır, sonra ön işleme yap
    # Böylece LabelEncoder'lar eğitim setinde fit edilip test setinde transform edilir
    df_train = df.iloc[:CORE_POOL_SIZE].copy()
    df_test = df.iloc[CORE_POOL_SIZE:CORE_POOL_SIZE * 2].copy()
    
    # LabelEncoder'ları eğitim setinde fit et
    label_encoders = {}
    for col in df_train.columns:
        if col != 'price':
            if df_train[col].dtype == 'object' or df_train[col].dtype.name == 'category':
                le = LabelEncoder()
                df_train[col] = le.fit_transform(df_train[col].astype(str))
                label_encoders[col] = le
            elif df_train[col].dtype not in [np.int64, np.int32, np.float64, np.float32]:
                le = LabelEncoder()
                df_train[col] = le.fit_transform(df_train[col].astype(str))
                label_encoders[col] = le
    
    # Test setini eğitim setindeki encoder'larla transform et
    for col in df_test.columns:
        if col != 'price' and col in label_encoders:
            le = label_encoders[col]
            # Test setindeki yeni değerleri handle et
            test_values = df_test[col].astype(str)
            known_classes = set(le.classes_)
            # Bilinmeyen değerleri en sık kullanılan değerle değiştir
            test_values = test_values.apply(lambda x: x if x in known_classes else le.classes_[0])
            df_test[col] = le.transform(test_values)
    
    # Eksik değerleri doldur (eğitim setindeki medyanlarla)
    numeric_cols = df_train.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df_train[col].isna().any():
            median_val = df_train[col].median()
            df_train[col].fillna(median_val, inplace=True)
        if df_test[col].isna().any():
            median_val = df_train[col].median()  # Eğitim setindeki medyanı kullan
            df_test[col].fillna(median_val, inplace=True)
    
    feature_cols = [c for c in df_train.columns if c != "price"]
    
    X_core = df_train[feature_cols].values
    y_core = df_train["price"].values
    
    X_test = df_test[feature_cols].values
    y_test = df_test["price"].values
    
    # Debug: Eğitim ve test setlerinin ayrı olduğunu kontrol et
    print(f"   Eğitim seti: {len(X_core)} araç")
    print(f"   Test seti: {len(X_test)} araç")
    print(f"   Feature sayısı: {len(feature_cols)}")

    print("🌲 Random Forest modeli eğitiliyor (TEK MODEL)...")
    
    # Model parametrelerini daha makul değerlere ayarla
    model = RandomForestRegressor(
        n_estimators=100,  # 300'den 100'e düşürdük (daha hızlı, daha az overfit)
        max_depth=15,      # 20'den 15'e düşürdük (overfitting'i azaltmak için)
        min_samples_split=10,  # 5'ten 10'a çıkardık (overfitting'i azaltmak için)
        min_samples_leaf=5,    # 2'den 5'e çıkardık (overfitting'i azaltmak için)
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_core, y_core)
    
    # Eğitim seti üzerinde kontrol
    y_train_pred = model.predict(X_core)
    train_errors = np.abs(y_train_pred - y_core)
    print(f"📊 Eğitim seti hata istatistikleri:")
    print(f"   Min hata: {np.min(train_errors):.2f}")
    print(f"   Max hata: {np.max(train_errors):.2f}")
    print(f"   Ortalama hata: {np.mean(train_errors):.2f}")
    print(f"   0 hata sayısı: {np.sum(train_errors < 0.01)}")

    print("🔮 Test verisi için toplu tahmin yapılıyor...")
    y_pred = model.predict(X_test)

    errors = np.abs(y_pred - y_test)
    scores = -errors   # düşük hata = yüksek skor

    # Debug bilgisi
    print(f"📊 Test seti hata istatistikleri:")
    print(f"   Min hata: {np.min(errors):.2f}")
    print(f"   Max hata: {np.max(errors):.2f}")
    print(f"   Ortalama hata: {np.mean(errors):.2f}")
    print(f"   Medyan hata: {np.median(errors):.2f}")
    print(f"   0 hata sayısı (hata < 0.01): {np.sum(errors < 0.01)}")
    print(f"   Min skor: {np.min(scores):.2f}")
    print(f"   Max skor: {np.max(scores):.2f}")
    
    # İlk birkaç tahmin detayını göster
    print(f"\n🔍 İlk 5 tahmin detayı:")
    for i in range(min(5, len(y_test))):
        print(f"   Araç {CORE_POOL_SIZE + i}: Gerçek={y_test[i]:.2f}, Tahmin={y_pred[i]:.2f}, Hata={errors[i]:.2f}")

    print(f"🏆 En iyi {TOP_N} araç seçiliyor...")
    top_indices = np.argsort(scores)[-TOP_N:][::-1]

    top_results = []
    for idx in top_indices:
        real_id = CORE_POOL_SIZE + idx
        v = df.loc[real_id]
        vehicle_info = f"{v['make']} {v['model']} (Yıl: {v['year']})"
        error_value = errors[idx]
        score_value = scores[idx]
        top_results.append((real_id, score_value, vehicle_info))
        print(f"   Araç {real_id}: Hata={error_value:.2f}, Skor={score_value:.2f}")

    print("📝 HTML raporu oluşturuluyor...")
    generate_html_report(top_results)

    print("🚀 İşlem başarıyla tamamlandı.")
