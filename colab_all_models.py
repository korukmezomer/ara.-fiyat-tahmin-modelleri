"""
GOOGLE COLAB İÇİN TÜM MODELLER - HAZIR NOTEBOOK
Her model ayrı hücrede eğitilir ve HTML raporu oluşturulur.
Her bölümü ayrı hücrede çalıştırın.

NOT: Bu dosyadaki kodlar yerel Python dosyalarıyla (main.py, linear_regression.py, vb.) 
BİREBİR AYNI'dır. Sadece dosya yolu Colab için uyarlanmıştır.
"""

# ============================================================================
# HÜCRE 1: KURULUM VE AYARLAR
# ============================================================================
# Bu hücreyi ilk çalıştırın

# Kütüphaneleri yükle
!pip install pandas numpy scikit-learn xgboost matplotlib networkx beautifulsoup4

# Google Drive'ı bağla (200 MB dosya için ZORUNLU)
print("🔗 Google Drive bağlanıyor...")
print("\n💡 ÖNEMLİ: 200 MB dosya için Drive ZORUNLU!")
print("   Doğrudan yükleme çalışmaz.\n")

USE_DRIVE = False

# Yöntem 1: Normal mount
try:
    from google.colab import drive
    import os
    drive.mount('/content/drive', force_remount=False)
    print("✅ Google Drive bağlandı!")
    USE_DRIVE = True
except Exception as e1:
    print(f"⚠️ İlk deneme başarısız: {e1}")
    print("🔄 Alternatif yöntem deneniyor...\n")
    
    # Yöntem 2: Force remount
    try:
        drive.mount('/content/drive', force_remount=True)
        print("✅ Google Drive bağlandı (force remount ile)!")
        USE_DRIVE = True
    except Exception as e2:
        print(f"❌ Drive bağlanamadı: {e2}\n")
        print("=" * 60)
        print("🔧 MANUEL ÇÖZÜM ADIMLARI:")
        print("=" * 60)
        print("\n1️⃣  Aşağıdaki kodu AYRI BİR HÜCRE'de çalıştırın:")
        print("   " + "-" * 58)
        print("   from google.colab import drive")
        print("   drive.mount('/content/drive')")
        print("   " + "-" * 58)
        print("\n2️⃣  Çıkan linke tıklayın")
        print("\n3️⃣  'İzin ver' butonuna tıklayın")
        print("\n4️⃣  Google hesabınızı seçin")
        print("\n5️⃣  Yetkilendirme kodunu kopyalayın")
        print("\n6️⃣  Colab'a yapıştırın ve Enter'a basın")
        print("\n7️⃣  Bu hücreyi tekrar çalıştırın")
        print("\n" + "=" * 60)
        print("\n⚠️  Drive bağlanmadan devam edemezsiniz!")
        print("   200 MB dosya için Drive ZORUNLU!\n")
        
        # Kullanıcıya manuel mount şansı ver
        print("⏳ 10 saniye bekleniyor... (Drive'ı manuel bağlamak için)")
        import time
        time.sleep(10)
        
        # Tekrar kontrol et
        if os.path.exists('/content/drive/MyDrive'):
            print("✅ Drive manuel olarak bağlandı!")
            USE_DRIVE = True
        else:
            print("\n❌ Drive hala bağlı değil.")
            print("💡 Lütfen yukarıdaki adımları takip edin.\n")
            USE_DRIVE = False

# Google Colab files modülünü import et (rapor indirme için)
try:
    from google.colab import files
    print("✅ Google Colab files modülü yüklendi!")
except ImportError:
    print("⚠️  Google Colab files modülü bulunamadı. Rapor indirme özelliği çalışmayabilir.")
    files = None

print("✅ Kurulum tamamlandı!")

# ============================================================================
# HÜCRE 2: VERİ YÜKLEME VE ÖN İŞLEME
# ============================================================================
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import warnings
import os
from datetime import datetime
import time

warnings.filterwarnings("ignore")

# ============================================================================
# DOSYA YÜKLEME - GOOGLE DRIVE (200 MB için ZORUNLU)
# ============================================================================

# Drive bağlantısını kontrol et
if not USE_DRIVE:
    # Son bir kontrol daha yap
    if os.path.exists('/content/drive/MyDrive'):
        print("✅ Drive manuel olarak bağlanmış görünüyor!")
        USE_DRIVE = True
    else:
        print("\n" + "=" * 60)
        print("❌ HATA: Google Drive bağlanamadı!")
        print("=" * 60)
        print("\n200 MB dosya için Drive ZORUNLU!")
        print("\n🔧 LÜTFEN ŞUNLARI YAPIN:")
        print("\n1️⃣  AYRI BİR HÜCRE oluşturun ve şunu çalıştırın:")
        print("   " + "-" * 58)
        print("   from google.colab import drive")
        print("   drive.mount('/content/drive')")
        print("   " + "-" * 58)
        print("\n2️⃣  Çıkan linke tıklayın ve izin verin")
        print("\n3️⃣  Dosyayı Google Drive'a yükleyin:")
        print("   - https://drive.google.com/ açın")
        print("   - 'Yeni' → 'Dosya yükle'")
        print("   - vehicle_price_prediction.csv dosyasını seçin")
        print("\n4️⃣  Bu hücreyi tekrar çalıştırın")
        print("\n" + "=" * 60)
        raise Exception("Google Drive bağlantısı gerekli! Lütfen yukarıdaki adımları takip edin.")

# Google Drive'dan dosya yolu
# ÖNEMLİ: Dosyanızı önce Google Drive'a yüklemelisiniz!
file_path = '/content/drive/MyDrive/vehicle_price_prediction.csv'

# Dosya var mı kontrol et
if not os.path.exists(file_path):
    print(f"\n❌ Dosya bulunamadı: {file_path}")
    print("\n" + "=" * 60)
    print("📋 DOSYA YÜKLEME ADIMLARI:")
    print("=" * 60)
    print("\n1️⃣  Google Drive'ı açın: https://drive.google.com/")
    print("\n2️⃣  'Yeni' → 'Dosya yükle' seçin")
    print("\n3️⃣  Bilgisayarınızdan dosyayı seçin:")
    print("   /Users/omerkorukmez/Desktop/veri madenciliği/malatyamerkeziliködevi/dataset/vehicle_price_prediction.csv")
    print("\n4️⃣  Yüklenmesini bekleyin (200 MB için 1-2 dakika)")
    print("\n5️⃣  Dosya adının 'vehicle_price_prediction.csv' olduğundan emin olun")
    print("\n6️⃣  Bu hücreyi tekrar çalıştırın")
    print("\n💡 Alternatif: Dosyayı farklı bir klasöre koyduysanız:")
    print("   file_path = '/content/drive/MyDrive/klasor_adi/vehicle_price_prediction.csv'")
    print("\n" + "=" * 60)
    raise FileNotFoundError(f"Dosya bulunamadı: {file_path}\nLütfen yukarıdaki adımları takip edin.")

print(f"✅ Dosya bulundu: {file_path}")
file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
print(f"📊 Dosya boyutu: {file_size_mb:.2f} MB")

if file_size_mb < 50:
    print("⚠️  Dosya beklenenden küçük. Doğru dosya mı kontrol edin.")
elif file_size_mb > 500:
    print("⚠️  Dosya çok büyük. İşlem uzun sürebilir.")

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

# Veriyi yükle
try:
    df_full = pd.read_csv(file_path)
    print(f"✅ Veri yüklendi: {len(df_full)} satır, {len(df_full.columns)} kolon")
except FileNotFoundError:
    print("❌ Dosya bulunamadı!")
    raise

missing_cols = [col for col in ALL_COLS if col not in df_full.columns]
if missing_cols:
    print(f"HATA: Şu kolonlar CSV dosyanızda bulunamadı: {missing_cols}")
    raise Exception(f"Eksik kolonlar: {missing_cols}")

print("Veri seti ve tüm kolonlar başarıyla yüklendi.")

# ============================================================================
# HÜCRE 3: LINEAR REGRESSION MODELİ
# ============================================================================
# Bu hücre linear_regression.py dosyasıyla BİREBİR AYNI'dır

print("\n" + "="*80)
print("🚀 LINEAR REGRESSION MODELİ EĞİTİLİYOR")
print("="*80)

# Yerel dosyadan aynen kopyalanmış kod
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
import os
from datetime import datetime

warnings.filterwarnings("ignore", category=UserWarning)

SAYISAL_TOLERANS = {
    'price': 2500,
    'mileage': 12000,
    'engine_hp': 25,
    'mileage_per_year': 2500,
    'brand_popularity': 0.001,
    'year': 2,
    'owner_count': 1,
    'vehicle_age': 2,
}

def calculate_similarity_with_tolerance(df_processed, target_index, other_indices):
    """Hedef araç ile diğer araçlar arasındaki benzerlik skorunu tolerans değerleri kullanarak hesaplar."""
    similarity_scores = []
    target_data = df_processed.loc[target_index]
    
    for other_idx in other_indices:
        other_data = df_processed.loc[other_idx]
        similarity = 0.0
        
        for col in KATEGORIK_KOLONLAR:
            if col in df_processed.columns:
                val1 = target_data.get(col)
                val2 = other_data.get(col)
                if pd.notna(val1) and pd.notna(val2) and val1 == val2:
                    similarity += 1.0
        
        for col in SAYISAL_YUZDE_KOLONLAR + SAYISAL_FARK_KOLONLAR:
            if col in df_processed.columns and col != 'price':
                val1 = target_data.get(col)
                val2 = other_data.get(col)
                if pd.notna(val1) and pd.notna(val2):
                    try:
                        num1 = float(val1)
                        num2 = float(val2)
                        tolerans = SAYISAL_TOLERANS.get(col, 0)
                        if tolerans == 0:
                            if num1 == num2:
                                similarity += 1.0
                        else:
                            fark = abs(num1 - num2)
                            if fark <= tolerans:
                                similarity += 1.0
                    except (ValueError, TypeError):
                        continue
        
        similarity_scores.append(similarity)
    
    return np.mean(similarity_scores) if similarity_scores else 0.0

def preprocess_data(df):
    """Veri setini ön işleme adımlarından geçirir."""
    df_processed = df.copy()
    
    label_encoders = {}
    for col in KATEGORIK_KOLONLAR:
        if col in df_processed.columns:
            le = LabelEncoder()
            # Deterministik encoding için: benzersiz değerleri sırala ve encode et
            unique_values = sorted(df_processed[col].astype(str).unique())
            le.fit(unique_values)
            df_processed[col] = le.transform(df_processed[col].astype(str))
            label_encoders[col] = le
    
    numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        if df_processed[col].isna().any():
            df_processed[col].fillna(df_processed[col].median(), inplace=True)
    
    return df_processed, label_encoders

def calculate_prediction_score(df_processed, core_indices, target_index, model_type='linear_regression'):
    """Belirli bir araç için, diğer çekirdek araçları kullanarak model eğitir ve tahmin doğruluğuna göre skor hesaplar."""
    train_indices = [idx for idx in core_indices if idx != target_index]
    
    if len(train_indices) < 2:
        return float('inf'), {}
    
    X_train = df_processed.loc[train_indices, [col for col in df_processed.columns if col != 'price']]
    y_train = df_processed.loc[train_indices, 'price']
    
    X_target = df_processed.loc[[target_index], [col for col in df_processed.columns if col != 'price']]
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_target)
    y_actual = df_processed.loc[target_index, 'price']
    prediction_error = abs(y_pred[0] - y_actual)
    
    score = -prediction_error
    
    return score, {}

def get_top_n_for_table(core_pool_size):
    """Tabloda gösterilecek araç sayısını belirler."""
    if core_pool_size < 20:
        return core_pool_size
    else:
        return 20

def generate_html_report(model_name, core_results_list, test_results_list, df_full_data, core_pool_size):
    """Model sonuçlarını HTML raporu olarak kaydeder."""
    report_dir = "linear_regression"
    os.makedirs(report_dir, exist_ok=True)
    
    filename = os.path.join(report_dir, f"{model_name.upper().replace(' ', '_')}_CEKIRDEK_TEST_RAPORU_{core_pool_size}.html")
    print(f"'{filename}' raporu oluşturuluyor...")
    
    top_n_table = get_top_n_for_table(core_pool_size)
    core_results_display = core_results_list[:top_n_table]
    test_results_display = test_results_list[:top_n_table]
    
    html_content = f"""
    <html>
    <head>
        <title>{model_name} Çekirdek Test Raporu</title>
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
            
            <h3>Model Açıklaması</h3>
            <p>
                Bu rapor, araç fiyat tahmini için Doğrusal Regresyon modeli kullanılarak oluşturulmuştur.
                Doğrusal regresyon modeli, bağımsız değişkenler ve bağımlı değişkenler arasındaki
                ilişkiyi belirleyerek iyi sonuçlar verir. Çekirdek grup içindeki her araç için,
                diğer çekirdek araçları kullanarak model eğitilmiş ve her aracın tahmin doğruluğu
                hesaplanmıştır.
            </p>
            
            <h3>Tahmin Skoru Hesaplama Detayları</h3>
            <p>
                Her araç için tahmin skoru, modelin o aracın fiyatını ne kadar doğru tahmin edebildiğine göre hesaplanır:
            </p>
            <ol>
                <li><strong>Model Eğitimi:</strong>
                    <ul>
                        <li>Her araç için, diğer çekirdek araçları kullanılarak bir Doğrusal Regresyon modeli eğitilir.</li>
                        <li>Hedef araç eğitim verisinden çıkarılır (leave-one-out yaklaşımı).</li>
                    </ul>
                </li>
                <li><strong>Fiyat Tahmini:</strong>
                    <ul>
                        <li>Eğitilen model kullanılarak hedef aracın fiyatı tahmin edilir.</li>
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
    
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"Rapor başarıyla '{filename}' dosyasına kaydedildi.")
    except Exception as e:
        print(f"HATA: Rapor dosyası yazılırken sorun oluştu: {e}")

# Veri ön işleme
print("\n--- Veri Ön İşleme Başladı ---")
df_processed, label_encoders = preprocess_data(df_full)
print("Veri ön işleme tamamlandı.")

core_vehicle_indices = list(range(CORE_POOL_SIZE))
print(f"\nÇekirdek araçlar (ilk {CORE_POOL_SIZE}) belirlendi.")
print(f"   Bu araçlar kullanıcının baktığı ama ALMAYACAĞI araçlar (sadece referans).")

# Aşama 1 YOK - Base araçlar için skor hesaplanmıyor
core_results_list = []

# Aşama 2: Test araçları
test_start_index = CORE_POOL_SIZE
test_end_index = CORE_POOL_SIZE + CORE_POOL_SIZE

if len(df_full) < test_end_index:
    print(f"HATA: Yeterli araç yok. {test_end_index} araca ihtiyaç var ama {len(df_full)} araç var.")
    raise Exception(f"Yeterli araç yok: {test_end_index} gerekli, {len(df_full)} mevcut")

test_vehicle_indices = list(range(test_start_index, test_end_index))
print(f"\n--- AŞAMA 2: Test Simülasyonu Başladı ---")
print(f"   Kullanıcının ALABİLECEĞİ {len(test_vehicle_indices)} araç test edilecek.")
print(f"   Her araç base {CORE_POOL_SIZE} araca eklenip model eğitilecek.")

# ⚡ PERFORMANS OPTİMİZASYONU: NumPy array'e çevir (bir kez, başlangıçta)
feature_cols = [col for col in df_processed.columns if col != 'price']
X_all = df_processed[feature_cols].values  # Tüm veriyi NumPy array'e çevir
y_all = df_processed['price'].values

# ⚡ Eğitim verisini önceden hazırla (her döngüde tekrar hesaplamayı önle)
X_core = X_all[core_vehicle_indices]  # Bir kez hazırla
y_core = y_all[core_vehicle_indices]

tested_vehicle_centralities = []

for i, test_vehicle_id in enumerate(test_vehicle_indices):
    if (i + 1) % 100 == 0 or i == 0 or i == len(test_vehicle_indices) - 1:
        print(f"  İşleniyor: {i + 1}/{len(test_vehicle_indices)} (Test Aracı: {test_vehicle_id})")
    
    try:
        if len(core_vehicle_indices) < 2:
            tested_vehicle_centralities.append((test_vehicle_id, float('-inf'), "Yetersiz veri"))
            continue
        
        # ⚡ NumPy array indeksleme (DataFrame.loc'dan çok daha hızlı)
        X_target = X_all[test_vehicle_id:test_vehicle_id+1]  # Shape: (1, n_features)
        y_actual = y_all[test_vehicle_id]
        
        model = LinearRegression()
        model.fit(X_core, y_core)  # ⚡ X_core zaten hazır, çok hızlı!
        
        y_pred = model.predict(X_target)
        prediction_error = abs(y_pred[0] - y_actual)
        score = -prediction_error
        
        vehicle_data = df_full.loc[test_vehicle_id]
        vehicle_name = f"{vehicle_data['make']} {vehicle_data['model']} (Yıl: {vehicle_data['year']})"
        
        tested_vehicle_centralities.append((test_vehicle_id, score, vehicle_name))
    except Exception as e:
        tested_vehicle_centralities.append((test_vehicle_id, float('-inf'), f"Hata: {e}"))

print("\n--- AŞAMA 2 TAMAMLANDI ---")

tested_vehicle_centralities.sort(key=lambda x: x[1], reverse=True)

top_n_display = get_top_n_for_table(CORE_POOL_SIZE)

print(f"\nKullanıcının ALABİLECEĞİ Araçlar (En İyi {top_n_display} Tahmin):")
print(f"{'Sıra':<5} | {'Araç ID':<8} | {'Tahmin Skoru':<20} | {'Araç Bilgisi':<40}")
print("-" * 80)
for idx, (arac_id, skor, ad) in enumerate(tested_vehicle_centralities[:top_n_display]):
    print(f"{idx + 1:<5} | {arac_id:<8} | {skor:<20.4f} | {ad:<40}")

if core_results_list or tested_vehicle_centralities:
    generate_html_report(
        "Doğrusal Regresyon (Linear Regression)",
        core_results_list,
        tested_vehicle_centralities,
        df_full,
        CORE_POOL_SIZE
    )
else:
    print("Rapor oluşturulamadı, hiç veri üretilmedi.")

print("\n--- İşlem Tamamlandı ---")

# Raporu indir
report_file = f"linear_regression/DOĞRUSAL_REGRESYON_(LINEAR_REGRESSION)_CEKIRDEK_TEST_RAPORU_{CORE_POOL_SIZE}.html"
if os.path.exists(report_file) and files is not None:
    files.download(report_file)
    print("✅ Linear Regression raporu indirildi!")
elif not os.path.exists(report_file):
    print(f"⚠️  Rapor dosyası bulunamadı: {report_file}")
elif files is None:
    print("⚠️  Google Colab files modülü bulunamadı. Rapor manuel olarak indirilebilir.")

# ============================================================================
# HÜCRE 4: DECISION TREE MODELİ
# ============================================================================
# Bu hücre decision_tree.py dosyasıyla BİREBİR AYNI'dır

print("\n" + "="*80)
print("🚀 DECISION TREE MODELİ EĞİTİLİYOR")
print("="*80)

# Yerel dosyadan aynen kopyalanmış kod (decision_tree.py)
from sklearn.tree import DecisionTreeRegressor

# preprocess_data ve get_top_n_for_table zaten tanımlı

def generate_html_report_dt(model_name, core_results_list, test_results_list, df_full_data, core_pool_size):
    """Model sonuçlarını HTML raporu olarak kaydeder."""
    report_dir = "decision_tree"
    os.makedirs(report_dir, exist_ok=True)
    
    filename = os.path.join(report_dir, f"{model_name.upper().replace(' ', '_')}_CEKIRDEK_TEST_RAPORU_{core_pool_size}.html")
    print(f"'{filename}' raporu oluşturuluyor...")
    
    top_n_table = get_top_n_for_table(core_pool_size)
    core_results_display = core_results_list[:top_n_table]
    test_results_display = test_results_list[:top_n_table]
    
    html_content = f"""
    <html>
    <head>
        <title>{model_name} Çekirdek Test Raporu</title>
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
        # Daha fazla ondalık basamak göster (overfitting kontrolü için)
        html_content += f"""
                <tr>
                    <td>{idx + 1}</td>
                    <td>{arac_id}</td>
                    <td>{skor:.8f}</td>
                    <td>{ad}</td>
                </tr>
        """
    
    html_content += """
            </table>
            
            <h3>Model Açıklaması</h3>
            <p>
                Bu rapor, araç fiyat tahmini için Karar Ağaçları modeli kullanılarak oluşturulmuştur.
                Veri ağaçları oluşturarak öncelikli işlemleri ve ilişkileri belirlemek için kullanılır.
                Çekirdek grup içindeki her araç için, diğer çekirdek araçları kullanarak model eğitilmiş
                ve her aracın tahmin doğruluğu hesaplanmıştır.
            </p>
            
            <h3>Tahmin Skoru Hesaplama Detayları</h3>
            <p>
                Her araç için tahmin skoru, modelin o aracın fiyatını ne kadar doğru tahmin edebildiğine göre hesaplanır:
            </p>
            <ol>
                <li><strong>Model Eğitimi:</strong>
                    <ul>
                        <li>Her araç için, diğer çekirdek araçları kullanılarak bir Karar Ağacı modeli eğitilir.</li>
                        <li>Hedef araç eğitim verisinden çıkarılır (leave-one-out yaklaşımı).</li>
                    </ul>
                </li>
                <li><strong>Fiyat Tahmini:</strong>
                    <ul>
                        <li>Eğitilen model kullanılarak hedef aracın fiyatı tahmin edilir.</li>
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
    
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"Rapor başarıyla '{filename}' dosyasına kaydedildi.")
    except Exception as e:
        print(f"HATA: Rapor dosyası yazılırken sorun oluştu: {e}")

core_vehicle_indices = list(range(CORE_POOL_SIZE))
print(f"\nÇekirdek araçlar (ilk {CORE_POOL_SIZE}) belirlendi.")
print(f"   Bu araçlar kullanıcının baktığı ama ALMAYACAĞI araçlar (sadece referans).")

core_results_list = []

test_start_index = CORE_POOL_SIZE
test_end_index = CORE_POOL_SIZE + CORE_POOL_SIZE

if len(df_full) < test_end_index:
    print(f"HATA: Yeterli araç yok. {test_end_index} araca ihtiyaç var ama {len(df_full)} araç var.")
    raise Exception(f"Yeterli araç yok: {test_end_index} gerekli, {len(df_full)} mevcut")

test_vehicle_indices = list(range(test_start_index, test_end_index))
print(f"\n--- AŞAMA 2: Test Simülasyonu Başladı ---")
print(f"Toplam {len(test_vehicle_indices)} araç test edilecek (Araç ID: {test_start_index} - {test_end_index-1})")

# ⚡ PERFORMANS OPTİMİZASYONU: NumPy array'e çevir (bir kez, başlangıçta)
feature_cols = [col for col in df_processed.columns if col != 'price']
X_all = df_processed[feature_cols].values  # Tüm veriyi NumPy array'e çevir
y_all = df_processed['price'].values

# ⚡ Eğitim verisini önceden hazırla (her döngüde tekrar hesaplamayı önle)
X_core = X_all[core_vehicle_indices]  # Bir kez hazırla
y_core = y_all[core_vehicle_indices]

tested_vehicle_centralities = []

for i, test_vehicle_id in enumerate(test_vehicle_indices):
    if (i + 1) % 100 == 0 or i == 0 or i == len(test_vehicle_indices) - 1:
        print(f"  İşleniyor: {i + 1}/{len(test_vehicle_indices)} (Test Aracı: {test_vehicle_id})")
    
    try:
        if len(core_vehicle_indices) < 2:
            tested_vehicle_centralities.append((test_vehicle_id, float('-inf'), "Yetersiz veri"))
            continue
        
        # ⚡ NumPy array indeksleme (DataFrame.loc'dan çok daha hızlı)
        X_target = X_all[test_vehicle_id:test_vehicle_id+1]  # Shape: (1, n_features)
        y_actual = y_all[test_vehicle_id]
        
        # Model parametrelerini çok daha kısıtlayıcı yap (overfitting'i önlemek için)
        # Diğer modellerle aynı mantıkta çalışması için daha basit model
        model = DecisionTreeRegressor(
            max_depth=5,  # Çok daha sığ ağaç (overfitting'i önlemek için)
            min_samples_split=50,  # Çok daha fazla örnek gereksinimi
            min_samples_leaf=20,  # Yaprak düğümlerinde en az 20 örnek
            max_features='sqrt',  # Her split'te sqrt(n_features) kadar özellik kullan
            random_state=42
        )
        model.fit(X_core, y_core)  # ⚡ X_core zaten hazır, çok hızlı!
        
        y_pred = model.predict(X_target)
        prediction_error = abs(float(y_pred[0]) - float(y_actual))
        score = -prediction_error
        
        # Debug: İlk 10 araç için detaylı bilgi göster
        if i < 10:
            print(f"    DEBUG - Arac {test_vehicle_id}: Gerçek={y_actual:.2f}, Tahmin={y_pred[0]:.2f}, Hata={prediction_error:.6f}, Skor={score:.6f}")
        
        vehicle_data = df_full.loc[test_vehicle_id]
        vehicle_name = f"{vehicle_data['make']} {vehicle_data['model']} (Yıl: {vehicle_data['year']})"
        
        tested_vehicle_centralities.append((test_vehicle_id, score, vehicle_name))
    except Exception as e:
        tested_vehicle_centralities.append((test_vehicle_id, float('-inf'), f"Hata: {e}"))

print("\n--- AŞAMA 2 TAMAMLANDI ---")

tested_vehicle_centralities.sort(key=lambda x: x[1], reverse=True)

print("Test Edilen Araçların Model Tahmin Skorlarına Göre Sıralaması (En İyiden En Kötüye):")
print(f"{'Sıra':<5} | {'Araç ID':<8} | {'Tahmin Skoru':<20} | {'Araç Bilgisi':<40}")
print("-" * 80)
for idx, (arac_id, skor, ad) in enumerate(tested_vehicle_centralities):
    print(f"{idx + 1:<5} | {arac_id:<8} | {skor:<20.4f} | {ad:<40}")

if core_results_list or tested_vehicle_centralities:
    generate_html_report_dt(
        "Karar Ağacı (Decision Tree)",
        core_results_list,
        tested_vehicle_centralities,
        df_full,
        CORE_POOL_SIZE
    )
else:
    print("Rapor oluşturulamadı, hiç veri üretilmedi.")

print("\n--- İşlem Tamamlandı ---")

# Raporu indir
report_file = f"decision_tree/KARAR_AĞACI_(DECISION_TREE)_CEKIRDEK_TEST_RAPORU_{CORE_POOL_SIZE}.html"
if os.path.exists(report_file) and files is not None:
    files.download(report_file)
    print("✅ Decision Tree raporu indirildi!")
elif not os.path.exists(report_file):
    print(f"⚠️  Rapor dosyası bulunamadı: {report_file}")
elif files is None:
    print("⚠️  Google Colab files modülü bulunamadı. Rapor manuel olarak indirilebilir.")

# ============================================================================
# HÜCRE 5: RANDOM FOREST MODELİ
# ============================================================================
# Bu hücre random_forest.py dosyasıyla BİREBİR AYNI'dır

print("\n" + "="*80)
print("🚀 RANDOM FOREST MODELİ EĞİTİLİYOR")
print("="*80)

from sklearn.ensemble import RandomForestRegressor

def generate_html_report_rf(model_name, core_results_list, test_results_list, df_full_data, core_pool_size):
    """Model sonuçlarını HTML raporu olarak kaydeder."""
    report_dir = "random_forest"
    os.makedirs(report_dir, exist_ok=True)
    
    filename = os.path.join(report_dir, f"{model_name.upper().replace(' ', '_')}_CEKIRDEK_TEST_RAPORU_{core_pool_size}.html")
    print(f"'{filename}' raporu oluşturuluyor...")
    
    top_n_table = get_top_n_for_table(core_pool_size)
    core_results_display = core_results_list[:top_n_table]
    test_results_display = test_results_list[:top_n_table]
    
    html_content = f"""
    <html>
    <head>
        <title>{model_name} Çekirdek Test Raporu</title>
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
            
            <h3>Model Açıklaması</h3>
            <p>
                Bu rapor, araç fiyat tahmini için Rastgele Orman modeli kullanılarak oluşturulmuştur.
                Rastgele orman yöntemi, birden fazla karar ağacı kullanan bir yöntem olduğundan,
                karar ağacının yanması ve doğru çalışmaması durumunda daha doğru sonuçlar üreten bir modeldir.
                Çekirdek grup içindeki her araç için, diğer çekirdek araçları kullanarak model eğitilmiş
                ve her aracın tahmin doğruluğu hesaplanmıştır.
            </p>
            
            <h3>Tahmin Skoru Hesaplama Detayları</h3>
            <p>
                Her araç için tahmin skoru, modelin o aracın fiyatını ne kadar doğru tahmin edebildiğine göre hesaplanır:
            </p>
            <ol>
                <li><strong>Model Eğitimi:</strong>
                    <ul>
                        <li>Her araç için, diğer çekirdek araçları kullanılarak bir Rastgele Orman modeli eğitilir.</li>
                        <li>Hedef araç eğitim verisinden çıkarılır (leave-one-out yaklaşımı).</li>
                    </ul>
                </li>
                <li><strong>Fiyat Tahmini:</strong>
                    <ul>
                        <li>Eğitilen model kullanılarak hedef aracın fiyatı tahmin edilir.</li>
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
    
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"Rapor başarıyla '{filename}' dosyasına kaydedildi.")
    except Exception as e:
        print(f"HATA: Rapor dosyası yazılırken sorun oluştu: {e}")

# ⚠️ ÖNEMLİ: Random Forest için veri ön işlemeyi yeniden yap
# (Yerel dosyayla aynı sonuçları almak için - her model kendi veri ön işlemesini yapmalı)
print("\n--- Random Forest için Veri Ön İşleme Başladı ---")
# ⚠️ Deterministik sonuçlar için NumPy random seed'ini ayarla
np.random.seed(42)
df_processed_rf, label_encoders_rf = preprocess_data(df_full)
print("Random Forest veri ön işleme tamamlandı.")

core_vehicle_indices = list(range(CORE_POOL_SIZE))
print(f"\nÇekirdek araçlar (ilk {CORE_POOL_SIZE}) belirlendi.")
print(f"   Bu araçlar kullanıcının baktığı ama ALMAYACAĞI araçlar (sadece referans).")

core_results_list = []

test_start_index = CORE_POOL_SIZE
test_end_index = CORE_POOL_SIZE + CORE_POOL_SIZE

if len(df_full) < test_end_index:
    print(f"HATA: Yeterli araç yok. {test_end_index} araca ihtiyaç var ama {len(df_full)} araç var.")
    raise Exception(f"Yeterli araç yok: {test_end_index} gerekli, {len(df_full)} mevcut")

test_vehicle_indices = list(range(test_start_index, test_end_index))
print(f"\n--- AŞAMA 2: Test Simülasyonu Başladı ---")
print(f"Toplam {len(test_vehicle_indices)} araç test edilecek (Araç ID: {test_start_index} - {test_end_index-1})")

# ⚡ PERFORMANS OPTİMİZASYONU: NumPy array'e çevir (bir kez, başlangıçta)
# ⚠️ ÖNEMLİ: Random Forest için kendi df_processed'ini kullan (yerel dosyayla aynı sonuçlar için)
feature_cols = [col for col in df_processed_rf.columns if col != 'price']
X_all = df_processed_rf[feature_cols].values  # Tüm veriyi NumPy array'e çevir
y_all = df_processed_rf['price'].values

# ⚡ Eğitim verisini önceden hazırla (her döngüde tekrar hesaplamayı önle)
X_core = X_all[core_vehicle_indices]  # Bir kez hazırla
y_core = y_all[core_vehicle_indices]

tested_vehicle_centralities = []

for i, test_vehicle_id in enumerate(test_vehicle_indices):
    if (i + 1) % 100 == 0 or i == 0 or i == len(test_vehicle_indices) - 1:
        print(f"  İşleniyor: {i + 1}/{len(test_vehicle_indices)} (Test Aracı: {test_vehicle_id})")
    
    try:
        if len(core_vehicle_indices) < 2:
            tested_vehicle_centralities.append((test_vehicle_id, float('-inf'), "Yetersiz veri"))
            continue
        
        # ⚡ NumPy array indeksleme (DataFrame.loc'dan çok daha hızlı)
        X_target = X_all[test_vehicle_id:test_vehicle_id+1]  # Shape: (1, n_features)
        y_actual = y_all[test_vehicle_id]
        
        model = RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_split=3, min_samples_leaf=2, random_state=42, n_jobs=1)
        model.fit(X_core, y_core)  # ⚡ X_core zaten hazır, çok hızlı!
        
        y_pred = model.predict(X_target)
        prediction_error = abs(y_pred[0] - y_actual)
        score = -prediction_error
        
        vehicle_data = df_full.loc[test_vehicle_id]
        vehicle_name = f"{vehicle_data['make']} {vehicle_data['model']} (Yıl: {vehicle_data['year']})"
        
        tested_vehicle_centralities.append((test_vehicle_id, score, vehicle_name))
    except Exception as e:
        tested_vehicle_centralities.append((test_vehicle_id, float('-inf'), f"Hata: {e}"))

print("\n--- AŞAMA 2 TAMAMLANDI ---")

tested_vehicle_centralities.sort(key=lambda x: x[1], reverse=True)

print("Test Edilen Araçların Model Tahmin Skorlarına Göre Sıralaması (En İyiden En Kötüye):")
print(f"{'Sıra':<5} | {'Araç ID':<8} | {'Tahmin Skoru':<20} | {'Araç Bilgisi':<40}")
print("-" * 80)
for idx, (arac_id, skor, ad) in enumerate(tested_vehicle_centralities):
    print(f"{idx + 1:<5} | {arac_id:<8} | {skor:<20.4f} | {ad:<40}")

if core_results_list or tested_vehicle_centralities:
    generate_html_report_rf(
        "Rastgele Orman (Random Forest)",
        core_results_list,
        tested_vehicle_centralities,
        df_full,
        CORE_POOL_SIZE
    )
else:
    print("Rapor oluşturulamadı, hiç veri üretilmedi.")

print("\n--- İşlem Tamamlandı ---")

# Raporu indir
report_file = f"random_forest/RASTGELE_ORMAN_(RANDOM_FOREST)_CEKIRDEK_TEST_RAPORU_{CORE_POOL_SIZE}.html"
if os.path.exists(report_file) and files is not None:
    files.download(report_file)
    print("✅ Random Forest raporu indirildi!")
elif not os.path.exists(report_file):
    print(f"⚠️  Rapor dosyası bulunamadı: {report_file}")
elif files is None:
    print("⚠️  Google Colab files modülü bulunamadı. Rapor manuel olarak indirilebilir.")

# ============================================================================
# HÜCRE 6: XGBOOST MODELİ
# ============================================================================
# Bu hücre xgboost_model.py dosyasıyla BİREBİR AYNI'dır

print("\n" + "="*80)
print("🚀 XGBOOST MODELİ EĞİTİLİYOR")
print("="*80)

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("UYARI: XGBoost kütüphanesi yüklü değil. 'pip install xgboost' komutu ile yükleyebilirsiniz.")

if not XGBOOST_AVAILABLE:
    print("HATA: XGBoost kütüphanesi bulunamadı. Lütfen 'pip install xgboost' komutu ile yükleyin.")
else:
    def generate_html_report_xgb(model_name, core_results_list, test_results_list, df_full_data, core_pool_size):
        """Model sonuçlarını HTML raporu olarak kaydeder."""
        report_dir = "xgboost"
        os.makedirs(report_dir, exist_ok=True)
        
        filename = os.path.join(report_dir, f"{model_name.upper().replace(' ', '_')}_CEKIRDEK_TEST_RAPORU_{core_pool_size}.html")
        print(f"'{filename}' raporu oluşturuluyor...")
        
        top_n_table = get_top_n_for_table(core_pool_size)
        core_results_display = core_results_list[:top_n_table]
        test_results_display = test_results_list[:top_n_table]
        
        html_content = f"""
        <html>
        <head>
            <title>{model_name} Çekirdek Test Raporu</title>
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
                
                <h3>Model Açıklaması</h3>
                <p>
                    Bu rapor, araç fiyat tahmini için XGBoost modeli kullanılarak oluşturulmuştur.
                    XGBoost yöntemi, rastgele orman gibi tüm detayları değerlendirmek için kullanılan
                    gelişmiş bir gradient boosting yöntemidir. Çekirdek grup içindeki her araç için,
                    diğer çekirdek araçları kullanarak model eğitilmiş ve her aracın tahmin doğruluğu
                    hesaplanmıştır.
                </p>
                
                <h3>Tahmin Skoru Hesaplama Detayları</h3>
                <p>
                    Her araç için tahmin skoru, modelin o aracın fiyatını ne kadar doğru tahmin edebildiğine göre hesaplanır:
                </p>
                <ol>
                    <li><strong>Model Eğitimi:</strong>
                        <ul>
                            <li>Her araç için, diğer çekirdek araçları kullanılarak bir XGBoost modeli eğitilir.</li>
                            <li>Hedef araç eğitim verisinden çıkarılır (leave-one-out yaklaşımı).</li>
                        </ul>
                    </li>
                    <li><strong>Fiyat Tahmini:</strong>
                        <ul>
                            <li>Eğitilen model kullanılarak hedef aracın fiyatı tahmin edilir.</li>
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
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"Rapor başarıyla '{filename}' dosyasına kaydedildi.")
        except Exception as e:
            print(f"HATA: Rapor dosyası yazılırken sorun oluştu: {e}")

    core_vehicle_indices = list(range(CORE_POOL_SIZE))
    print(f"\nÇekirdek araçlar (ilk {CORE_POOL_SIZE}) belirlendi.")
    print(f"   Bu araçlar kullanıcının baktığı ama ALMAYACAĞI araçlar (sadece referans).")

    core_results_list = []

    test_start_index = CORE_POOL_SIZE
    test_end_index = CORE_POOL_SIZE + CORE_POOL_SIZE

    if len(df_full) < test_end_index:
        print(f"HATA: Yeterli araç yok. {test_end_index} araca ihtiyaç var ama {len(df_full)} araç var.")
        raise Exception(f"Yeterli araç yok: {test_end_index} gerekli, {len(df_full)} mevcut")

    test_vehicle_indices = list(range(test_start_index, test_end_index))
    print(f"\n--- AŞAMA 2: Test Simülasyonu Başladı ---")
    print(f"Toplam {len(test_vehicle_indices)} araç test edilecek (Araç ID: {test_start_index} - {test_end_index-1})")

    # ⚡ PERFORMANS OPTİMİZASYONU: NumPy array'e çevir (bir kez, başlangıçta)
    feature_cols = [col for col in df_processed.columns if col != 'price']
    X_all = df_processed[feature_cols].values  # Tüm veriyi NumPy array'e çevir
    y_all = df_processed['price'].values

    # ⚡ Eğitim verisini önceden hazırla (her döngüde tekrar hesaplamayı önle)
    X_core = X_all[core_vehicle_indices]  # Bir kez hazırla
    y_core = y_all[core_vehicle_indices]

    tested_vehicle_centralities = []

    for i, test_vehicle_id in enumerate(test_vehicle_indices):
        if (i + 1) % 100 == 0 or i == 0 or i == len(test_vehicle_indices) - 1:
            print(f"  İşleniyor: {i + 1}/{len(test_vehicle_indices)} (Test Aracı: {test_vehicle_id})")
        
        try:
            if len(core_vehicle_indices) < 2:
                tested_vehicle_centralities.append((test_vehicle_id, float('-inf'), "Yetersiz veri"))
                continue
            
            # ⚡ NumPy array indeksleme (DataFrame.loc'dan çok daha hızlı)
            X_target = X_all[test_vehicle_id:test_vehicle_id+1]  # Shape: (1, n_features)
            y_actual = y_all[test_vehicle_id]
            
            try:
                import xgboost as xgb
            except ImportError:
                tested_vehicle_centralities.append((test_vehicle_id, float('-inf'), "XGBoost bulunamadı"))
                continue
            
            model = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=1)
            model.fit(X_core, y_core)  # ⚡ X_core zaten hazır, çok hızlı!
            
            y_pred = model.predict(X_target)
            prediction_error = abs(y_pred[0] - y_actual)
            score = -prediction_error
            
            vehicle_data = df_full.loc[test_vehicle_id]
            vehicle_name = f"{vehicle_data['make']} {vehicle_data['model']} (Yıl: {vehicle_data['year']})"
            
            tested_vehicle_centralities.append((test_vehicle_id, score, vehicle_name))
        except Exception as e:
            tested_vehicle_centralities.append((test_vehicle_id, float('-inf'), f"Hata: {e}"))

    print("\n--- AŞAMA 2 TAMAMLANDI ---")

    tested_vehicle_centralities.sort(key=lambda x: x[1], reverse=True)

    print("Test Edilen Araçların Model Tahmin Skorlarına Göre Sıralaması (En İyiden En Kötüye):")
    print(f"{'Sıra':<5} | {'Araç ID':<8} | {'Tahmin Skoru':<20} | {'Araç Bilgisi':<40}")
    print("-" * 80)
    for idx, (arac_id, skor, ad) in enumerate(tested_vehicle_centralities):
        print(f"{idx + 1:<5} | {arac_id:<8} | {skor:<20.4f} | {ad:<40}")

    if core_results_list or tested_vehicle_centralities:
        generate_html_report_xgb(
            "XGBoost",
            core_results_list,
            tested_vehicle_centralities,
            df_full,
            CORE_POOL_SIZE
        )
    else:
        print("Rapor oluşturulamadı, hiç veri üretilmedi.")

    print("\n--- İşlem Tamamlandı ---")

    # Raporu indir
    report_file = f"xgboost/XGBOOST_CEKIRDEK_TEST_RAPORU_{CORE_POOL_SIZE}.html"
    if os.path.exists(report_file) and files is not None:
        files.download(report_file)
        print("✅ XGBoost raporu indirildi!")
    elif not os.path.exists(report_file):
        print(f"⚠️  Rapor dosyası bulunamadı: {report_file}")
    elif files is None:
        print("⚠️  Google Colab files modülü bulunamadı. Rapor manuel olarak indirilebilir.")

# ============================================================================
# HÜCRE 7: MALATYA MERKEZİLİK MODELİ
# ============================================================================
# Bu hücre main.py dosyasıyla BİREBİR AYNI'dır

print("\n" + "="*80)
print("🚀 MALATYA MERKEZİLİK MODELİ EĞİTİLİYOR")
print("="*80)

import networkx as nx
import matplotlib.pyplot as plt
import random
import io
import base64

MINIMUM_SIMILARITY_WEIGHT = 4
TOP_N_FOR_GRAPH = 20

SAYISAL_TOLERANS = {
    'price': 2500,
    'mileage': 12000,
    'engine_hp': 25,
    'mileage_per_year': 2500,
    'brand_popularity': 0.001,
    'year': 2,
    'owner_count': 1,
    'vehicle_age': 2
}

def calculate_similarity_weight(arac1_data, arac2_data):
    """İki araç arasındaki benzerlik ağırlığını hesaplar."""
    agirlik = 0
    
    for kolon in KATEGORIK_KOLONLAR:
        val1 = arac1_data.get(kolon)
        val2 = arac2_data.get(kolon)

        if pd.isna(val1) or pd.isna(val2):
            continue

        if val1 == val2:
            agirlik += 1
    
    for kolon in SAYISAL_YUZDE_KOLONLAR + SAYISAL_FARK_KOLONLAR:
        val1 = arac1_data.get(kolon)
        val2 = arac2_data.get(kolon)

        if pd.isna(val1) or pd.isna(val2):
            continue

        try:
            num1 = float(val1)
            num2 = float(val2)
        except (ValueError, TypeError):
            continue

        tolerans = SAYISAL_TOLERANS.get(kolon, 0)
        
        if tolerans == 0:
            if num1 == num2:
                agirlik += 1
        else:
            fark = abs(num1 - num2)
            if fark <= tolerans:
                agirlik += 1

    return agirlik

def build_graph_from_indices(df_full, vehicle_indices, min_weight, vehicle_data_cache=None):
    """
    Graf oluşturur. vehicle_data_cache kullanılırsa daha hızlı çalışır.
    """
    G = nx.Graph()
    
    # ⚡ PERFORMANS OPTİMİZASYONU: Eğer cache varsa kullan, yoksa oluştur
    if vehicle_data_cache is None:
        vehicle_data_cache = {}
        for index in vehicle_indices:
            vehicle_data_cache[index] = df_full.loc[index].to_dict()
    else:
        # Cache'de olmayan araçları ekle
        for index in vehicle_indices:
            if index not in vehicle_data_cache:
                vehicle_data_cache[index] = df_full.loc[index].to_dict()

    for index in vehicle_indices:
        G.add_node(index, **vehicle_data_cache[index])

    indices_list = list(vehicle_indices)
    for i in range(len(indices_list)):
        for j in range(i + 1, len(indices_list)):
            idx1 = indices_list[i]
            idx2 = indices_list[j]
            arac1_data = G.nodes[idx1]
            arac2_data = G.nodes[idx2]

            weight = calculate_similarity_weight(arac1_data, arac2_data)

            if weight >= min_weight:
                G.add_edge(idx1, idx2, weight=weight)

    return G


def add_node_to_existing_graph(G, df_full, new_node_index, existing_node_indices, min_weight, vehicle_data_cache=None):
    """
    Mevcut grafa yeni bir düğüm ekler (optimize edilmiş - sadece yeni düğümün kenarlarını hesaplar).
    Bu fonksiyon, her test aracı için grafı sıfırdan oluşturmak yerine mevcut grafa ekleme yapar.
    """
    # ⚡ PERFORMANS OPTİMİZASYONU: Cache kullan
    if vehicle_data_cache is not None and new_node_index in vehicle_data_cache:
        node_data = vehicle_data_cache[new_node_index]
    else:
        node_data = df_full.loc[new_node_index].to_dict()
        if vehicle_data_cache is not None:
            vehicle_data_cache[new_node_index] = node_data
    
    # Yeni düğümü ekle
    G.add_node(new_node_index, **node_data)
    
    # Sadece yeni düğümün mevcut düğümlerle olan kenarlarını hesapla
    new_node_data = G.nodes[new_node_index]
    for existing_idx in existing_node_indices:
        existing_node_data = G.nodes[existing_idx]
        weight = calculate_similarity_weight(new_node_data, existing_node_data)
        
        if weight >= min_weight:
            G.add_edge(new_node_index, existing_idx, weight=weight)
    
    return G


def calculate_malatya_centrality(G):
    """
    Malatya Merkezilik skorunu hesaplar.
    Her düğümün derecesi, o düğümün tüm komşularına olan kenar ağırlıklarının toplamıdır (ağırlıklı derece).
    Oran: (düğümün ağırlıklı derecesi) / (komşunun ağırlıklı derecesi)
    """
    mc_scores = {}
    weighted_degrees = dict(G.degree(weight='weight'))

    for vi in G.nodes():
        d_vi = weighted_degrees.get(vi, 0.0)
        if d_vi == 0:
            mc_scores[vi] = 0.0
            continue

        total_ratio_sum = 0.0
        for vj in G.neighbors(vi):
            d_vj = weighted_degrees.get(vj, 0.0)
            if d_vj > 0:
                total_ratio_sum += (d_vi / d_vj)

        mc_scores[vi] = total_ratio_sum

    return mc_scores



def draw_graph_for_top_vehicles(G, top_vehicle_ids, df_full_data, title, make_color_map):
    """
    Sadece en yüksek skorlu araçlar için graf çizer.
    
    Args:
        G: Tüm graf (tüm araçları içeren)
        top_vehicle_ids: Çizilecek araç ID'leri listesi
        df_full_data: Veri seti
        title: Graf başlığı
        make_color_map: Marka renk haritası
    
    Returns:
        Base64 encoded image string
    """
    # Sadece top araçlar için alt graf oluştur
    G_subgraph = G.subgraph(top_vehicle_ids).copy()
    
    if G_subgraph.number_of_nodes() == 0:
        return None
    
    node_colors = [make_color_map.get(G_subgraph.nodes[node].get('make', 'N/A'), 'grey') 
                   for node in G_subgraph.nodes()]
    node_labels = {node: f"{G_subgraph.nodes[node].get('make', 'N/A')}\n{node}" 
                  for node in G_subgraph.nodes()}
    
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(1, 1, 1)
    pos = nx.spring_layout(G_subgraph, k=0.8, iterations=50, seed=42)
    
    nx.draw_networkx(
        G_subgraph,
        pos,
        ax=ax,
        node_color=node_colors,
        labels=node_labels,
        width=1.0,
        with_labels=True,
        font_size=8,
        font_color='black',
        edge_color='gray',
        alpha=0.8
    )
    
    try:
        edge_labels = nx.get_edge_attributes(G_subgraph, 'weight')
        nx.draw_networkx_edge_labels(
            G_subgraph,
            pos,
            edge_labels=edge_labels,
            font_size=7,
            font_color='#d9534f',
            ax=ax
        )
    except Exception as e:
        print(f"Uyarı: Kenar etiketleri çizilemedi: {e}")
    
    ax.set_title(title, fontsize=16)
    ax.axis('off')
    plt.tight_layout()
    
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', dpi=100)
    img_buffer.seek(0)
    plt.close(fig)
    
    img_base64 = base64.b64encode(img_buffer.read()).decode('utf-8')
    return f"data:image/png;base64,{img_base64}"


def get_top_n_for_table_mc(core_pool_size):
    """
    Tabloda gösterilecek araç sayısını belirler.
    10 araç ile çalışırsa → top 10
    20 ve üzeri ile çalışırsa → top 20
    """
    if core_pool_size < 20:
        return core_pool_size
    else:
        return 20


def generate_static_html_report(core_results_list, test_results_list, final_graph, top_core_ids, 
                                top_test_ids, df_full_data, core_pool_size):
    report_dir = "malatya_merkezilik"
    os.makedirs(report_dir, exist_ok=True)
    
    filename = os.path.join(report_dir, f"MALATYA_CEKIRDEK_TEST_RAPORU_{core_pool_size}.html")
    print(f"'{filename}' raporu oluşturuluyor...")

    unique_makes = df_full_data['make'].unique()
    renk_listesi = ['#FF5733', '#33FF57', '#3357FF', '#FF33A1', '#A133FF', '#33FFA1', '#FF9F33', '#33FFDA']
    random.shuffle(renk_listesi)
    make_color_map = {make: renk_listesi[i % len(renk_listesi)] for i, make in enumerate(unique_makes)}
    
    top_n_table = get_top_n_for_table_mc(core_pool_size)
    core_results_display = core_results_list[:top_n_table]
    test_results_display = test_results_list[:top_n_table]

    html_content = f"""
    <html>
    <head>
        <title>Malatya Merkezilik (Çekirdek Test) Raporu</title>
        <style>
            body {{ font-family: Arial, sans-serif; background-color: #f4f4f4; margin: 20px; }}
            h1 {{ text-align: center; color: #333; }}
            h2 {{ color: #555; border-bottom: 2px solid #ccc; padding-bottom: 5px; }}
            .container {{ width: 90%; margin: auto; background-color: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
            .graph-container {{ text-align: center; margin-bottom: 40px; }}
            .graph-container img {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
            th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
            th {{ background-color: #f0f0f0; }}
            tr:nth-child(even) {{ background-color: #f9f9f9; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Malatya Merkezilik (Çekirdek Test) Raporu</h1>

            <h2>Aşama 1: İlk {core_pool_size} Çekirdek Aracın Kendi Arasındaki MC Sıralaması (En Yüksek {top_n_table})</h2>
            <p>İlk {core_pool_size} aracın (sadece kendi aralarındayken) aldıkları Malatya Merkezilik skorları (En yüksek {top_n_table} araç gösteriliyor):</p>
            <table>
                <tr>
                    <th>Sıra</th>
                    <th>Çekirdek Araç ID</th>
                    <th>MC Skoru</th>
                    <th>Araç Bilgisi</th>
                </tr>
    """

    for idx, (arac_id, skor, ad) in enumerate(core_results_display):
        html_content += f"""
                <tr>
                    <td>{idx + 1}</td>
                    <td>{arac_id}</td>
                    <td>{skor:.4f}</td>
                    <td>{ad}</td>
                </tr>
        """

    html_content += f"""
            </table>

            <h2>Aşama 2: Test Edilen {core_pool_size} Aracın MC Sıralaması</h2>
            <p>Çekirdek {core_pool_size} araca eklendiğinde aldıkları Malatya Merkezilik skoruna göre sıralama (en yüksek {top_n_table} araç gösteriliyor):</p>
            <table>
                <tr>
                    <th>Sıra</th>
                    <th>Test Edilen Araç ID</th>
                    <th>Aldığı MC Skoru</th>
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
    """
    
    if final_graph and (top_core_ids or top_test_ids):
        html_content += """
            <h2>Grafik Görselleştirmeleri (En Yüksek Skorlu Araçlar)</h2>
        """
        if top_core_ids and len(top_core_ids) > 0:
            print(f"En yüksek {len(top_core_ids)} çekirdek araç için graf çiziliyor...")
            graph_img = draw_graph_for_top_vehicles(
                final_graph, 
                top_core_ids, 
                df_full_data,
                f"Aşama 1: En Yüksek {len(top_core_ids)} Çekirdek Aracın Grafı",
                make_color_map
            )
            if graph_img:
                html_content += f"""
            <div class="graph-container">
                <h3>Aşama 1: En Yüksek {len(top_core_ids)} Çekirdek Aracın Grafı</h3>
                <img src="{graph_img}" alt="En Yüksek Çekirdek Araçlar Grafı">
            </div>
        """
        if top_test_ids and len(top_test_ids) > 0:
            print(f"En yüksek {len(top_test_ids)} test aracı için graf çiziliyor...")
            graph_img = draw_graph_for_top_vehicles(
                final_graph,
                top_test_ids,
                df_full_data,
                f"Aşama 2: En Yüksek {len(top_test_ids)} Test Aracının Grafı",
                make_color_map
            )
            if graph_img:
                html_content += f"""
            <div class="graph-container">
                <h3>Aşama 2: En Yüksek {len(top_test_ids)} Test Aracının Grafı</h3>
                <img src="{graph_img}" alt="En Yüksek Test Araçları Grafı">
            </div>
        """
    
    html_content += """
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

# Yerel main.py'den aynen kopyalanmış kod
core_vehicle_indices = list(range(CORE_POOL_SIZE))
print(f"Çekirdek araçlar (ilk {CORE_POOL_SIZE}) belirlendi: {core_vehicle_indices}")

# ⚡ PERFORMANS OPTİMİZASYONU: Araç verilerini önceden cache'le
print("Araç verileri cache'leniyor...")
vehicle_data_cache = {}
for idx in core_vehicle_indices:
    vehicle_data_cache[idx] = df_full.loc[idx].to_dict()

print("\n--- AŞAMA 1: Çekirdek Graf Analizi Başladı ---")
G_core = build_graph_from_indices(df_full, core_vehicle_indices, MINIMUM_SIMILARITY_WEIGHT, vehicle_data_cache)

core_results_list = []
if G_core.number_of_edges() == 0:
    print(f"UYARI: Çekirdek grafikte hiç bağlantı (kenar) yok (Eşik: {MINIMUM_SIMILARITY_WEIGHT}).")
else:
    core_mc_scores = calculate_malatya_centrality(G_core)
    print("Çekirdek araçların MC skorları hesaplandı.")

    for arac_id, skor in core_mc_scores.items():
        vehicle_data = vehicle_data_cache[arac_id]  # ⚡ Cache'den al
        vehicle_name = f"{vehicle_data['make']} {vehicle_data['model']} (Yıl: {vehicle_data['year']})"
        core_results_list.append((arac_id, skor, vehicle_name))

core_results_list.sort(key=lambda x: x[1], reverse=True)

print("Aşama 1 tamamlandı. Çekirdek MC Skorları (Sıralı):")
print(f"{'Sıra':<5} | {'Araç ID':<8} | {'Malatya Skoru':<15} | {'Araç Bilgisi':<40}")
print("-" * 75)
for idx, (arac_id, skor, ad) in enumerate(core_results_list):
    print(f"{idx + 1:<5} | {arac_id:<8} | {skor:<15.4f} | {ad:<40}")

test_start_index = CORE_POOL_SIZE
test_end_index = CORE_POOL_SIZE + CORE_POOL_SIZE

if len(df_full) < test_end_index:
    print(f"HATA: Yeterli araç yok. {test_end_index} araca ihtiyaç var ama {len(df_full)} araç var.")
    raise Exception(f"Yeterli araç yok: {test_end_index} gerekli, {len(df_full)} mevcut")

test_vehicle_indices = list(range(test_start_index, test_end_index))
print(f"\n--- AŞAMA 2: Test Simülasyonu Başladı ---")
print(f"Toplam {len(test_vehicle_indices)} araç test edilecek (Araç ID: {test_start_index} - {test_end_index-1})")

tested_vehicle_centralities = []

# OPTİMİZASYON: Çekirdek grafı bir kez oluştur ve kopyala (her test için yeni kopya)
# Bu sayede her test aracı için grafı sıfırdan oluşturmak yerine mevcut grafa ekleme yapılır
print("Optimizasyon: Çekirdek graf kopyalanıyor...")
G_base = G_core.copy()  # Çekirdek grafın bir kopyası

# ⚡ PERFORMANS OPTİMİZASYONU: Test araçlarının verilerini de cache'le
for test_vehicle_id in test_vehicle_indices:
    if test_vehicle_id not in vehicle_data_cache:
        vehicle_data_cache[test_vehicle_id] = df_full.loc[test_vehicle_id].to_dict()

for i, test_vehicle_id in enumerate(test_vehicle_indices):
    if (i + 1) % 100 == 0 or i == 0 or i == len(test_vehicle_indices) - 1:
        print(f"  İşleniyor: {i + 1}/{len(test_vehicle_indices)} (Test Aracı: {test_vehicle_id})")

    # OPTİMİZASYON: Mevcut grafa sadece yeni düğümü ekle (grafı sıfırdan oluşturma)
    G_current = G_base.copy()  # Çekirdek grafın kopyası
    G_current = add_node_to_existing_graph(
        G_current, 
        df_full, 
        test_vehicle_id, 
        core_vehicle_indices, 
        MINIMUM_SIMILARITY_WEIGHT,
        vehicle_data_cache  # ⚡ Cache'i geçir
    )

    if G_current.number_of_edges() == 0:
        test_vehicle_mc = 0.0
    else:
        # MC skorunu hesapla (sadece test aracı için gerekli, ama tüm grafı hesaplamak daha doğru)
        mc_scores = calculate_malatya_centrality(G_current)
        test_vehicle_mc = mc_scores.get(test_vehicle_id, 0.0)

    vehicle_data = vehicle_data_cache[test_vehicle_id]  # ⚡ Cache'den al
    vehicle_name = f"{vehicle_data['make']} {vehicle_data['model']} (Yıl: {vehicle_data['year']})"
    tested_vehicle_centralities.append((test_vehicle_id, test_vehicle_mc, vehicle_name))

print("\n--- AŞAMA 2 TAMAMLANDI ---")

tested_vehicle_centralities.sort(key=lambda x: x[1], reverse=True)

print("Test Edilen Araçların Çekirdek Grafikteki MC Skorlarına Göre Sıralaması:")
print(f"{'Sıra':<5} | {'Araç ID':<8} | {'Malatya Skoru':<15} | {'Araç Bilgisi':<40}")
print("-" * 75)
for idx, (arac_id, skor, ad) in enumerate(tested_vehicle_centralities):
    print(f"{idx + 1:<5} | {arac_id:<8} | {skor:<15.4f} | {ad:<40}")

# En yüksek skorlu araçları belirle (graf çizimi için)
top_core_ids = [arac_id for arac_id, _, _ in core_results_list[:TOP_N_FOR_GRAPH]]
top_test_ids = [arac_id for arac_id, _, _ in tested_vehicle_centralities[:TOP_N_FOR_GRAPH]]

# Son durum grafi: Tüm çekirdek araçlar + tüm test araçları
print(f"\n--- Son Durum Grafı Oluşturuluyor (Sadece en yüksek {TOP_N_FOR_GRAPH} araç için) ---")
all_vehicle_indices = core_vehicle_indices + test_vehicle_indices
G_final = build_graph_from_indices(df_full, all_vehicle_indices, MINIMUM_SIMILARITY_WEIGHT, vehicle_data_cache)  # ⚡ Cache kullan
print(f"Son durum grafı oluşturuldu: {G_final.number_of_nodes()} düğüm, {G_final.number_of_edges()} kenar")

if core_results_list:
    generate_static_html_report(
        core_results_list,
        tested_vehicle_centralities,
        G_final,
        top_core_ids,
        top_test_ids,
        df_full,
        CORE_POOL_SIZE
    )
else:
    print("Rapor oluşturulamadı, hiç veri üretilmedi.")

# Raporu indir
report_file = f"malatya_merkezilik/MALATYA_CEKIRDEK_TEST_RAPORU_{CORE_POOL_SIZE}.html"
if os.path.exists(report_file) and files is not None:
    files.download(report_file)
    print("✅ Malatya Merkezilik raporu indirildi!")
elif not os.path.exists(report_file):
    print(f"⚠️  Rapor dosyası bulunamadı: {report_file}")
elif files is None:
    print("⚠️  Google Colab files modülü bulunamadı. Rapor manuel olarak indirilebilir.")

# ============================================================================
# HÜCRE 8: TÜM RAPORLARI ZIP'LE VE İNDİR
# ============================================================================
print("\n" + "="*80)
print("📦 TÜM RAPORLARI ZIP'LİYORUM")
print("="*80)

# Tüm rapor klasörlerini zip'le
!zip -r all_reports.zip linear_regression decision_tree random_forest xgboost malatya_merkezilik 2>/dev/null || echo "Zip oluşturuluyor..."

if files is not None:
    files.download('all_reports.zip')
    print("✅ Tüm raporlar 'all_reports.zip' olarak indirildi!")
else:
    print("⚠️  Google Colab files modülü bulunamadı. Zip dosyası manuel olarak indirilebilir.")

print("\n🎉 TÜM MODELLER TAMAMLANDI!")
