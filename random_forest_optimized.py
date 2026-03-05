"""
Random Forest Model - Optimize Edilmiş Versiyon
500,000+ veri için optimize edilmiştir.

Optimizasyonlar:
- NumPy array kullanımı (DataFrame yerine)
- Tek model eğitimi (her test aracı için ayrı model yerine)
- Toplu tahmin (tüm test araçları için tek seferde)
- Ensemble yöntemi (bagging): N ağacın ortalaması
- Paralel işleme (n_jobs=-1)
- İlerleme göstergeleri
- Detaylı istatistikler
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
import os
from datetime import datetime
import time

warnings.filterwarnings("ignore", category=UserWarning)

# =====================================================
# AYARLAR
# =====================================================
CORE_POOL_SIZE = 500000
TOP_N_FOR_GRAPH = 20

# =====================================================
# VERİ ÖN İŞLEME
# =====================================================
def preprocess_data(df):
    """
    Veri setini ön işleme adımlarından geçirir.
    ⚡ OPTİMİZASYON: Tüm kategorik kolonları otomatik tespit eder.
    """
    df_processed = df.copy()
    label_encoders = {}
    
    # Tüm kategorik kolonları otomatik tespit et (price hariç)
    for col in df_processed.columns:
        if col != 'price':  # price kolonunu atla
            if df_processed[col].dtype == 'object' or df_processed[col].dtype.name == 'category':
                # Kategorik kolon - encode et
                le = LabelEncoder()
                df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                label_encoders[col] = le
            elif df_processed[col].dtype not in [np.int64, np.int32, np.float64, np.float32]:
                # Diğer non-numeric tipler - encode et
                le = LabelEncoder()
                df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                label_encoders[col] = le
    
    # Sayısal kolonlardaki eksik değerleri doldur (medyan ile)
    numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df_processed[col].isna().any():
            df_processed[col].fillna(df_processed[col].median(), inplace=True)
    
    return df_processed, label_encoders


def get_top_n_for_table(core_pool_size):
    """
    Tabloda gösterilecek araç sayısını belirler.
    """
    if core_pool_size < 20:
        return core_pool_size
    else:
        return 20


def generate_html_report(test_results_list, df_full_data, core_pool_size):
    """
    Model sonuçlarını HTML raporu olarak kaydeder.
    """
    report_dir = "random_forest"
    os.makedirs(report_dir, exist_ok=True)
    
    filename = os.path.join(report_dir, f"RANDOM_FOREST_OPTIMIZED_CEKIRDEK_TEST_RAPORU_{core_pool_size}.html")
    print(f"'{filename}' raporu oluşturuluyor...")
    
    top_n_table = get_top_n_for_table(core_pool_size)
    test_results_display = test_results_list[:top_n_table]
    
    html_content = f"""
    <html>
    <head>
        <title>Random Forest Çekirdek Test Raporu - Optimize Edilmiş</title>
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
            .info {{ background-color: #e7f3ff; padding: 15px; border-radius: 5px; margin-bottom: 20px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Random Forest Çekirdek Test Raporu - Optimize Edilmiş</h1>
            <p><strong>Rapor Tarihi:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>Çekirdek Boyutu:</strong> {core_pool_size} araç</p>
            
            <div class="info">
                <strong>ℹ️ Model Bilgisi:</strong><br>
                Rastgele Orman (Random Forest) - Ensemble öğrenme yöntemi (bagging)<br>
                Model eğitimi: N ağacın ortalaması alınır<br>
                Formül: ŷ = (1/N) × Σᵢ₌₁ᴺ ŷᵢ
            </div>
            
            <h2>Test Edilen {core_pool_size} Aracın Model Tahmin Skorlarına Göre Sıralaması</h2>
            <p>Çekirdek {core_pool_size} araca eklendiğinde model tahmin doğruluğuna göre sıralama (en iyi tahmin edilen {top_n_table} araç gösteriliyor):</p>
            <table>
                <tr>
                    <th>Sıra</th>
                    <th>Test Edilen Araç ID</th>
                    <th>Tahmin Skoru</th>
                    <th>Araç Bilgisi</th>
                </tr>
    """
    
    for idx, (arac_id, skor, ad) in enumerate(test_results_display):
        html_content += f"""
                <tr>
                    <td>{idx + 1}</td>
                    <td>{arac_id}</td>
                    <td>{skor:.4f}</td>
                    <td>{ad}</td>
                </tr>
        """
    
    html_content += """
            </table>
            
            <h3>Model Açıklaması</h3>
            <p>
                Bu rapor, araç fiyat tahmini için Rastgele Orman (Random Forest) modeli kullanılarak oluşturulmuştur.
                Rastgele orman, birden fazla karar ağacının birleşiminden oluşan bir ensemble öğrenme yöntemidir.
                Her karar ağacı, veri setinin farklı bir alt kümesi ve rastgele seçilmiş özellikler kullanılarak eğitilir.
                Nihai tahmin, tüm ağaçların tahminlerinin ortalaması alınarak elde edilir.
            </p>
            
            <h3>Random Forest Algoritması</h3>
            <p>
                <strong>Ensemble Mantığı (Bagging):</strong><br>
                ŷ = (1/N) × Σᵢ₌₁ᴺ ŷᵢ<br>
                <br>
                Burada:<br>
                - N: Ağaç sayısı (n_estimators = 100)<br>
                - ŷᵢ: i. ağacın tahmini<br>
                - ŷ: Final tahmin (tüm ağaçların ortalaması)<br>
                <br>
                <strong>Bootstrap Sampling:</strong><br>
                - Her ağaç için orijinal veri setinden yerine koyarak örnekleme yapılır<br>
                - Bazı örnekler birden fazla kez seçilir, bazıları hiç seçilmez (out-of-bag)<br>
                <br>
                <strong>Rastgele Özellik Seçimi:</strong><br>
                - Her bölme için rastgele özellik alt kümesi seçilir (max_features = 'sqrt')<br>
                - Bu, ağaçlar arası çeşitliliği artırır ve overfitting'i azaltır
            </p>
            
            <h3>Tahmin Skoru Hesaplama Detayları</h3>
            <p>
                Her araç için tahmin skoru, modelin o aracın fiyatını ne kadar doğru tahmin edebildiğine göre hesaplanır:
            </p>
            <ol>
                <li><strong>Model Eğitimi:</strong>
                    <ul>
                        <li>Çekirdek {core_pool_size} araç kullanılarak bir Random Forest modeli eğitilir.</li>
                        <li>Model parametreleri: n_estimators=100, max_depth=15, min_samples_split=10, min_samples_leaf=5</li>
                        <li>Her ağaç farklı bootstrap örneği ve rastgele özellik seçimi ile eğitilir.</li>
                    </ul>
                </li>
                <li><strong>Fiyat Tahmini:</strong>
                    <ul>
                        <li>Eğitilen model kullanılarak test grubundaki her aracın fiyatı tahmin edilir.</li>
                        <li>Her ağaçtan tahmin alınır ve ortalaması hesaplanır.</li>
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
        </div>
    </body>
    </html>
    """
    
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"Rapor başarıyla '{filename}' dosyasına kaydedildi.")
    except Exception as e:
        print(f"HATA: Rapor dosyası yazılırken sorun oluştu: {e}")


if __name__ == "__main__":
    start_total = time.time()
    
    try:
        file_path = '/Users/omerkorukmez/Desktop/veri madenciliği/malatyamerkeziliködevi/dataset/vehicle_price_prediction.csv'
        df_full = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"HATA: '{file_path}' dosyası bulunamadı.")
        exit(1)
    except Exception as e:
        print(f"Veri yüklenirken bir hata oluştu: {e}")
        exit(1)
    
    print("Veri seti başarıyla yüklendi.")
    print(f"📊 Toplam {len(df_full):,} araç verisi yüklendi.")
    
    # Veri ön işleme
    print("\n--- Veri Ön İşleme Başladı ---")
    start_preprocess = time.time()
    df_processed, label_encoders = preprocess_data(df_full)
    preprocess_time = time.time() - start_preprocess
    print(f"Veri ön işleme tamamlandı. Süre: {preprocess_time:.2f} saniye")
    
    core_vehicle_indices = list(range(CORE_POOL_SIZE))
    print(f"\nÇekirdek araçlar (ilk {CORE_POOL_SIZE}) belirlendi")
    
    # Aşama 2: Test araçları
    test_start_index = CORE_POOL_SIZE
    test_end_index = CORE_POOL_SIZE + CORE_POOL_SIZE
    
    if len(df_full) < test_end_index:
        print(f"HATA: Yeterli araç yok. {test_end_index} araca ihtiyaç var ama {len(df_full)} araç var.")
        exit(1)
    
    test_vehicle_indices = list(range(test_start_index, test_end_index))
    print(f"\n--- AŞAMA 2: Test Simülasyonu Başladı ---")
    print(f"Toplam {len(test_vehicle_indices)} araç test edilecek (Araç ID: {test_start_index} - {test_end_index-1})")
    
    # ⚡⚡⚡ PERFORMANS OPTİMİZASYONU: NumPy array'e çevir (bir kez, başlangıçta)
    feature_cols = [col for col in df_processed.columns if col != 'price']
    X_all = df_processed[feature_cols].values  # Tüm veriyi NumPy array'e çevir
    y_all = df_processed['price'].values
    
    # ⚡ Eğitim verisini önceden hazırla (her döngüde tekrar hesaplamayı önle)
    X_core = X_all[core_vehicle_indices]  # Bir kez hazırla
    y_core = y_all[core_vehicle_indices]
    
    print(f"⚡ Optimizasyon: Veri hazırlandı")
    print(f"   - Eğitim verisi: {X_core.shape}")
    print(f"   - Test verisi: {len(test_vehicle_indices)} araç")
    print(f"   - Özellik sayısı: {len(feature_cols)}")
    
    # ⚡⚡⚡ AGRESİF OPTİMİZASYON: Tek model eğit, toplu tahmin yap
    print(f"\n🌲 Random Forest modeli eğitiliyor (TEK MODEL - Toplu Tahmin)...")
    
    if len(core_vehicle_indices) < 2:
        print("❌ HATA: Yetersiz eğitim verisi.")
        exit(1)
    
    # Model eğitimi - Optimize edilmiş parametreler
    start_train = time.time()
    model = RandomForestRegressor(
        n_estimators=100,           # Ağaç sayısı (ensemble boyutu)
        max_depth=15,               # Maksimum derinlik (overfitting önleme)
        min_samples_split=10,       # Minimum örnek sayısı (split için)
        min_samples_leaf=5,         # Minimum örnek sayısı (leaf için)
        max_features='sqrt',        # Rastgele özellik seçimi (√n_features)
        bootstrap=True,              # Bootstrap sampling (varsayılan)
        random_state=42,
        n_jobs=-1,                  # Tüm CPU çekirdeklerini kullan (paralel işleme)
        verbose=0                    # İlerleme mesajlarını kapat
    )
    
    model.fit(X_core, y_core)
    train_time = time.time() - start_train
    
    print(f"✅ Model eğitimi tamamlandı. Süre: {train_time:.2f} saniye")
    print(f"   - Ağaç sayısı: {model.n_estimators}")
    print(f"   - R² skoru (eğitim): {model.score(X_core, y_core):.4f}")
    
    # Eğitim seti üzerinde kontrol
    y_train_pred = model.predict(X_core)
    train_errors = np.abs(y_train_pred - y_core)
    print(f"   - Eğitim seti ortalama hata: {np.mean(train_errors):.2f}")
    
    # ⚡⚡⚡ Test verisini hazırla ve toplu tahmin yap
    print("🔮 Test verisi için toplu tahmin yapılıyor...")
    X_test = X_all[test_vehicle_indices]  # Tüm test verisi
    y_test = y_all[test_vehicle_indices]  # Gerçek değerler
    
    # Toplu tahmin (çok daha hızlı!)
    start_predict = time.time()
    y_pred_all = model.predict(X_test)
    predict_time = time.time() - start_predict
    
    print(f"✅ Toplu tahmin tamamlandı. Süre: {predict_time:.4f} saniye")
    print(f"   - Tahmin edilen araç sayısı: {len(y_pred_all)}")
    
    # Hataları hesapla
    errors = np.abs(y_pred_all - y_test)
    scores = -errors  # düşük hata = yüksek skor
    
    # Debug: İlk 10 araç için detaylı bilgi göster
    print(f"\n📊 İlk 10 araç için detaylı bilgi:")
    for i in range(min(10, len(test_vehicle_indices))):
        test_vehicle_id = test_vehicle_indices[i]
        print(f"   Araç {test_vehicle_id}: Gerçek={y_test[i]:.2f}, Tahmin={y_pred_all[i]:.2f}, Hata={errors[i]:.2f}, Skor={scores[i]:.2f}")
    
    # Sonuçları hazırla
    tested_vehicle_centralities = []
    for i, test_vehicle_id in enumerate(test_vehicle_indices):
        vehicle_data = df_full.loc[test_vehicle_id]
        vehicle_name = f"{vehicle_data['make']} {vehicle_data['model']} (Yıl: {vehicle_data['year']})"
        tested_vehicle_centralities.append((test_vehicle_id, scores[i], vehicle_name))
    
    print("\n--- AŞAMA 2 TAMAMLANDI ---")
    
    tested_vehicle_centralities.sort(key=lambda x: x[1], reverse=True)
    
    print("Test Edilen Araçların Model Tahmin Skorlarına Göre Sıralaması:")
    print(f"{'Sıra':<5} | {'Araç ID':<8} | {'Tahmin Skoru':<15} | {'Araç Bilgisi':<40}")
    print("-" * 75)
    for idx, (arac_id, skor, ad) in enumerate(tested_vehicle_centralities):
        print(f"{idx + 1:<5} | {arac_id:<8} | {skor:<15.4f} | {ad:<40}")
    
    # İstatistikler
    print(f"\n📈 Tahmin İstatistikleri:")
    print(f"   - Minimum hata: {np.min(errors):.2f}")
    print(f"   - Maksimum hata: {np.max(errors):.2f}")
    print(f"   - Ortalama hata: {np.mean(errors):.2f}")
    print(f"   - Medyan hata: {np.median(errors):.2f}")
    print(f"   - Standart sapma: {np.std(errors):.2f}")
    print(f"   - 25. persentil: {np.percentile(errors, 25):.2f}")
    print(f"   - 75. persentil: {np.percentile(errors, 75):.2f}")
    
    # Model performans metrikleri
    r2 = r2_score(y_test, y_pred_all)
    mae = mean_absolute_error(y_test, y_pred_all)
    mse = mean_squared_error(y_test, y_pred_all)
    rmse = np.sqrt(mse)
    
    print(f"\n📊 Model Performans Metrikleri (Test Seti):")
    print(f"   - R² Skoru: {r2:.4f}")
    print(f"   - MAE (Mean Absolute Error): {mae:.2f}")
    print(f"   - MSE (Mean Squared Error): {mse:.2f}")
    print(f"   - RMSE (Root Mean Squared Error): {rmse:.2f}")
    
    # Feature importance (en önemli özellikler)
    feature_importance = model.feature_importances_
    top_features_idx = np.argsort(feature_importance)[-10:][::-1]  # En önemli 10 özellik
    
    print(f"\n🔍 En Önemli 10 Özellik (Feature Importance):")
    for i, idx in enumerate(top_features_idx, 1):
        print(f"   {i}. {feature_cols[idx]}: {feature_importance[idx]:.4f}")
    
    # Rapor oluştur
    if tested_vehicle_centralities:
        generate_html_report(
            tested_vehicle_centralities,
            df_full,
            CORE_POOL_SIZE
        )
    else:
        print("Rapor oluşturulamadı, hiç veri üretilmedi.")
    
    total_time = time.time() - start_total
    print(f"\n🚀 İşlem başarıyla tamamlandı.")
    print(f"   - Toplam süre: {total_time:.2f} saniye")
    print(f"   - Ön işleme: {preprocess_time:.2f} saniye ({preprocess_time/total_time*100:.1f}%)")
    print(f"   - Model eğitimi: {train_time:.2f} saniye ({train_time/total_time*100:.1f}%)")
    print(f"   - Tahmin: {predict_time:.4f} saniye ({predict_time/total_time*100:.1f}%)")
    print(f"   - Diğer işlemler: {total_time - preprocess_time - train_time - predict_time:.2f} saniye")

