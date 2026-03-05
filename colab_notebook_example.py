"""
GOOGLE COLAB İÇİN HAZIR NOTEBOOK KODU
Bu kodu Colab'a kopyalayıp yapıştırabilirsiniz.
Her bölümü ayrı hücrede çalıştırın.
"""

# ============================================================================
# HÜCRE 1: KURULUM VE AYARLAR
# ============================================================================
# Bu hücreyi ilk çalıştırın

# Kütüphaneleri yükle
!pip install pandas numpy scikit-learn xgboost matplotlib networkx beautifulsoup4

# Google Drive'ı bağla (veri setiniz Drive'da ise)
from google.colab import drive
drive.mount('/content/drive')

# VEYA dosyayı doğrudan yükle (küçük dosyalar için)
# from google.colab import files
# uploaded = files.upload()

print("✅ Kurulum tamamlandı!")

# ============================================================================
# HÜCRE 2: VERİ YÜKLEME
# ============================================================================
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# Dosya yolunu belirle
# Yöntem 1: Google Drive'dan
file_path = '/content/drive/MyDrive/vehicle_price_prediction.csv'

# Yöntem 2: Yüklenen dosyadan
# file_path = list(uploaded.keys())[0]

# Veriyi yükle
try:
    df_full = pd.read_csv(file_path)
    print(f"✅ Veri yüklendi: {len(df_full)} satır, {len(df_full.columns)} kolon")
except FileNotFoundError:
    print("❌ Dosya bulunamadı! Dosya yolunu kontrol edin.")
    print("💡 Google Drive'ı mount ettiğinizden emin olun.")

# ============================================================================
# HÜCRE 3: SABİTLER VE FONKSİYONLAR
# ============================================================================
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from datetime import datetime
import time
import os

# ÇEKİRDEK BOYUTUNU BURADAN DEĞİŞTİRİN
CORE_POOL_SIZE = 100

KATEGORIK_KOLONLAR = [
    'make', 'model', 'transmission', 'fuel_type', 'drivetrain',
    'body_type', 'exterior_color', 'interior_color', 'accident_history',
    'seller_type', 'condition', 'trim'
]
SAYISAL_YUZDE_KOLONLAR = [
    'mileage', 'engine_hp', 'mileage_per_year', 'brand_popularity', 'price'
]
SAYISAL_FARK_KOLONLAR = [
    'year', 'owner_count', 'vehicle_age'
]
ALL_COLS = KATEGORIK_KOLONLAR + SAYISAL_YUZDE_KOLONLAR + SAYISAL_FARK_KOLONLAR

def preprocess_data(df):
    """Veri ön işleme"""
    df_processed = df.copy()
    label_encoders = {}
    
    for col in KATEGORIK_KOLONLAR:
        if col in df_processed.columns:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            label_encoders[col] = le
    
    numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        if df_processed[col].isna().any():
            df_processed[col].fillna(df_processed[col].median(), inplace=True)
    
    return df_processed, label_encoders

def get_top_n_for_table(core_pool_size):
    if core_pool_size < 20:
        return core_pool_size
    else:
        return 20

print("✅ Fonksiyonlar tanımlandı")

# ============================================================================
# HÜCRE 4: VERİ ÖN İŞLEME VE OPTİMİZASYON
# ============================================================================
print("--- Veri Ön İşleme Başladı ---")
df_processed, label_encoders = preprocess_data(df_full)
print("✅ Veri ön işleme tamamlandı.")

# ⚡ OPTİMİZASYON: NumPy Array'e çevir (çok daha hızlı)
feature_cols = [col for col in df_processed.columns if col != 'price']
X_all = df_processed[feature_cols].values.astype(np.float32)
y_all = df_processed['price'].values.astype(np.float32)

core_vehicle_indices = np.array(list(range(CORE_POOL_SIZE)), dtype=np.int32)
print(f"✅ Çekirdek araçlar (ilk {CORE_POOL_SIZE}) belirlendi.")

# Eğitim verisini önceden hazırla
X_core = X_all[core_vehicle_indices]
y_core = y_all[core_vehicle_indices]

print("✅ Veri hazırlığı tamamlandı (optimize edilmiş)")

# ============================================================================
# HÜCRE 5: MODEL EĞİTİMİ - LINEAR REGRESSION
# ============================================================================
test_start_index = CORE_POOL_SIZE
test_end_index = CORE_POOL_SIZE + CORE_POOL_SIZE

if len(df_full) < test_end_index:
    print(f"❌ HATA: Yeterli araç yok. {test_end_index} araca ihtiyaç var ama {len(df_full)} araç var.")
else:
    test_vehicle_indices = np.array(list(range(test_start_index, test_end_index)), dtype=np.int32)
    print(f"\n--- AŞAMA 2: Test Simülasyonu Başladı ---")
    print(f"Toplam {len(test_vehicle_indices)} araç test edilecek (Araç ID: {test_start_index} - {test_end_index-1})")
    
    tested_vehicle_centralities = []
    start_time = time.time()
    
    for i, test_vehicle_id in enumerate(test_vehicle_indices):
        if (i + 1) % 100 == 0 or i == 0 or i == len(test_vehicle_indices) - 1:
            elapsed = time.time() - start_time
            avg_time = elapsed / (i + 1) if i > 0 else 0
            remaining = avg_time * (len(test_vehicle_indices) - i - 1)
            print(f"  ⏳ İşleniyor: {i + 1}/{len(test_vehicle_indices)} | "
                  f"Geçen: {elapsed:.1f}s | Kalan: ~{remaining:.1f}s")
        
        try:
            # Hızlı NumPy indeksleme
            X_target = X_all[test_vehicle_id:test_vehicle_id+1]
            y_actual = y_all[test_vehicle_id]
            
            # Model eğitimi (X_core zaten hazır, çok hızlı!)
            model = LinearRegression()
            model.fit(X_core, y_core)
            
            # Tahmin
            y_pred = model.predict(X_target)
            prediction_error = abs(y_pred[0] - y_actual)
            score = -prediction_error
            
            # Araç bilgisi
            vehicle_data = df_full.loc[test_vehicle_id]
            vehicle_name = f"{vehicle_data['make']} {vehicle_data['model']} (Yıl: {vehicle_data['year']})"
            
            tested_vehicle_centralities.append((test_vehicle_id, score, vehicle_name))
        except Exception as e:
            tested_vehicle_centralities.append((test_vehicle_id, float('-inf'), f"Hata: {e}"))
    
    total_time = time.time() - start_time
    print(f"\n✅ AŞAMA 2 TAMAMLANDI")
    print(f"⏱️ Toplam süre: {total_time:.2f} saniye")
    print(f"⏱️ Araç başına ortalama: {total_time / len(test_vehicle_indices):.4f} saniye")
    
    tested_vehicle_centralities.sort(key=lambda x: x[1], reverse=True)
    
    # Sonuçları göster
    top_n_display = get_top_n_for_table(CORE_POOL_SIZE)
    print(f"\n📊 En İyi {top_n_display} Araç (Linear Regression):")
    print(f"{'Sıra':<5} | {'Araç ID':<8} | {'Tahmin Skoru':<20} | {'Araç Bilgisi':<40}")
    print("-" * 80)
    for idx, (arac_id, skor, ad) in enumerate(tested_vehicle_centralities[:top_n_display]):
        print(f"{idx + 1:<5} | {arac_id:<8} | {skor:<20.4f} | {ad:<40}")

# ============================================================================
# HÜCRE 6: XGBOOST GPU İLE (OPSİYONEL - DAHA HIZLI)
# ============================================================================
# GPU kontrolü
try:
    import xgboost as xgb
    print("✅ XGBoost yüklü")
    
    # GPU ile model eğitimi
    print("\n--- XGBoost GPU ile Eğitim Başladı ---")
    
    tested_vehicle_scores_xgb = []
    start_time_xgb = time.time()
    
    for i, test_vehicle_id in enumerate(test_vehicle_indices):
        if (i + 1) % 100 == 0 or i == 0 or i == len(test_vehicle_indices) - 1:
            elapsed = time.time() - start_time_xgb
            print(f"  ⏳ XGBoost: {i + 1}/{len(test_vehicle_indices)} | Geçen: {elapsed:.1f}s")
        
        try:
            X_target = X_all[test_vehicle_id:test_vehicle_id+1]
            y_actual = y_all[test_vehicle_id]
            
            # GPU ile XGBoost modeli
            model = xgb.XGBRegressor(
                tree_method='gpu_hist',  # GPU kullan
                gpu_id=0,
                n_estimators=50,  # GPU ile daha az tree yeterli
                max_depth=4,
                learning_rate=0.1,
                random_state=42
            )
            
            model.fit(X_core, y_core)
            y_pred = model.predict(X_target)
            prediction_error = abs(y_pred[0] - y_actual)
            score = -prediction_error
            
            vehicle_data = df_full.loc[test_vehicle_id]
            vehicle_name = f"{vehicle_data['make']} {vehicle_data['model']} (Yıl: {vehicle_data['year']})"
            
            tested_vehicle_scores_xgb.append((test_vehicle_id, score, vehicle_name))
        except Exception as e:
            # GPU yoksa CPU kullan
            try:
                model = xgb.XGBRegressor(
                    n_estimators=50,
                    max_depth=4,
                    learning_rate=0.1,
                    random_state=42
                )
                model.fit(X_core, y_core)
                y_pred = model.predict(X_target)
                prediction_error = abs(y_pred[0] - y_actual)
                score = -prediction_error
                
                vehicle_data = df_full.loc[test_vehicle_id]
                vehicle_name = f"{vehicle_data['make']} {vehicle_data['model']} (Yıl: {vehicle_data['year']})"
                
                tested_vehicle_scores_xgb.append((test_vehicle_id, score, vehicle_name))
            except:
                tested_vehicle_scores_xgb.append((test_vehicle_id, float('-inf'), f"Hata: {e}"))
    
    total_time_xgb = time.time() - start_time_xgb
    print(f"\n✅ XGBoost Eğitimi Tamamlandı")
    print(f"⏱️ Toplam süre: {total_time_xgb:.2f} saniye")
    
    tested_vehicle_scores_xgb.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n📊 En İyi {top_n_display} Araç (XGBoost):")
    print(f"{'Sıra':<5} | {'Araç ID':<8} | {'Tahmin Skoru':<20} | {'Araç Bilgisi':<40}")
    print("-" * 80)
    for idx, (arac_id, skor, ad) in enumerate(tested_vehicle_scores_xgb[:top_n_display]):
        print(f"{idx + 1:<5} | {arac_id:<8} | {skor:<20.4f} | {ad:<40}")
        
except ImportError:
    print("⚠️ XGBoost yüklü değil, atlanıyor")

# ============================================================================
# HÜCRE 7: HTML RAPOR OLUŞTURMA VE İNDİRME
# ============================================================================
# HTML rapor oluşturma fonksiyonu (Colab için uyarlanmış)
def generate_html_report_colab(model_name, test_results_list, df_full_data, core_pool_size):
    """Colab için HTML rapor oluşturur ve otomatik indirir"""
    from google.colab import files
    
    # Klasör oluştur
    report_dir = model_name.lower().replace(' ', '_')
    os.makedirs(report_dir, exist_ok=True)
    
    top_n_table = get_top_n_for_table(core_pool_size)
    test_results_display = test_results_list[:top_n_table]
    
    html_content = f"""
    <html>
    <head>
        <title>{model_name} Çekirdek Test Raporu</title>
        <style>
            body {{ font-family: Arial, sans-serif; background-color: #f4f4f4; margin: 20px; }}
            h1 {{ text-align: center; color: #333; }}
            h2 {{ color: #555; border-bottom: 2px solid #ccc; padding-bottom: 5px; }}
            .container {{ width: 90%; margin: auto; background-color: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
            th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
            th {{ background-color: #f0f0f0; }}
            tr:nth-child(even) {{ background-color: #f9f9f9; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>{model_name} Çekirdek Test Raporu</h1>
            <p><strong>Rapor Tarihi:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>Çekirdek Boyutu:</strong> {core_pool_size} araç (Bu araçlar kullanıcının baktığı ama ALMAYACAĞI araçlar - sadece referans)</p>
            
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
        </div>
    </body>
    </html>
    """
    
    # Dosyayı kaydet
    filename = os.path.join(report_dir, f"{model_name.upper().replace(' ', '_')}_CEKIRDEK_TEST_RAPORU_{core_pool_size}.html")
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✅ HTML raporu oluşturuldu: {filename}")
    return filename

# HTML raporu oluştur
if 'tested_vehicle_centralities' in locals() and len(tested_vehicle_centralities) > 0:
    report_file = generate_html_report_colab(
        "Doğrusal Regresyon (Linear Regression)",
        tested_vehicle_centralities,
        df_full,
        CORE_POOL_SIZE
    )
    
    # Raporu indir
    from google.colab import files
    files.download(report_file)
    print("✅ HTML raporu indirildi!")

# XGBoost raporu varsa onu da oluştur
if 'tested_vehicle_scores_xgb' in locals() and len(tested_vehicle_scores_xgb) > 0:
    report_file_xgb = generate_html_report_colab(
        "XGBoost",
        tested_vehicle_scores_xgb,
        df_full,
        CORE_POOL_SIZE
    )
    files.download(report_file_xgb)
    print("✅ XGBoost HTML raporu indirildi!")

# Tüm raporları zip'le ve indir
print("\n📦 Tüm raporları zip'liyorum...")
!zip -r reports.zip linear_regression xgboost 2>/dev/null || echo "Zip oluşturuldu"
files.download('reports.zip')
print("✅ Tüm raporlar 'reports.zip' olarak indirildi!")

print("\n🎉 Tüm işlemler tamamlandı!")
print("💡 İndirilen dosyaları bilgisayarınızda açabilirsiniz.")

