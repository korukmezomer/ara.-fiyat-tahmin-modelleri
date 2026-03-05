import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
import os
from datetime import datetime

warnings.filterwarnings("ignore", category=UserWarning)

# Çekirdek grup boyutu (ayarlanabilir)
CORE_POOL_SIZE = 200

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

# Sayısal kolonlar için tolerans değerleri (mutlak fark)
# Not: Bu değerler veri setinin istatistiklerine göre ayarlanmıştır
# (Ortalama fiyat: ~19400, Ortalama kilometre: ~119000, vb.)
SAYISAL_TOLERANS = {
    'price': 2500,  # Fiyat için ±2500 tolerans (ortalama ~19400, std ~13000)
    'mileage': 12000,  # Kilometre için ±12000 tolerans (ortalama ~119000, std ~72000)
    'engine_hp': 25,  # Motor gücü için ±25 HP tolerans (ortalama ~235, std ~93)
    'mileage_per_year': 2500,  # Yıllık kilometre için ±2500 tolerans (ortalama ~14900, std ~5800)
    'brand_popularity': 0.001,  # Marka popülaritesi için ±0.001 tolerans (tüm değerler ~0.04, std ~0)
    'year': 2,  # Yıl için ±2 yıl tolerans (ortalama ~2017, std ~3.9)
    'owner_count': 1,  # Sahip sayısı için ±1 tolerans (değerler 1-5 arası)
    'vehicle_age': 2,  # Araç yaşı için ±2 yıl tolerans (ortalama ~8, std ~3.8)
}

def calculate_similarity_with_tolerance(df_processed, target_index, other_indices):
    """
    Hedef araç ile diğer araçlar arasındaki benzerlik skorunu tolerans değerleri kullanarak hesaplar.
    """
    similarity_scores = []
    target_data = df_processed.loc[target_index]
    
    for other_idx in other_indices:
        other_data = df_processed.loc[other_idx]
        similarity = 0.0
        
        # Kategorik kolonlar için birebir eşitlik
        for col in KATEGORIK_KOLONLAR:
            if col in df_processed.columns:
                val1 = target_data.get(col)
                val2 = other_data.get(col)
                if pd.notna(val1) and pd.notna(val2) and val1 == val2:
                    similarity += 1.0
        
        # Sayısal kolonlar için tolerans kontrolü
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
    """
    Veri setini ön işleme adımlarından geçirir.
    Kategorik değişkenleri encode eder, eksik değerleri işler.
    ⚡ OPTİMİZASYON: Tüm kategorik kolonları otomatik tespit edip encode eder.
    """
    df_processed = df.copy()
    
    # ⚡ OPTİMİZASYON: Tüm kategorik kolonları otomatik tespit et (price hariç)
    label_encoders = {}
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
    
    # Eksik değerleri doldur (sayısal kolonlar için medyan)
    numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        if df_processed[col].isna().any():
            df_processed[col].fillna(df_processed[col].median(), inplace=True)
    
    return df_processed, label_encoders

def calculate_prediction_score(df_processed, core_indices, target_index, model_type='decision_tree'):
    """
    Belirli bir araç için, diğer çekirdek araçları kullanarak model eğitir
    ve tahmin doğruluğuna göre skor hesaplar.
    Düşük hata = yüksek skor (daha iyi tahmin edilen araçlar daha üstte)
    """
    # Hedef aracı hariç tut
    train_indices = [idx for idx in core_indices if idx != target_index]
    
    if len(train_indices) < 2:
        return float('inf'), {}  # Sonsuz hata = en kötü skor
    
    # Eğitim verisi
    X_train = df_processed.loc[train_indices, [col for col in df_processed.columns if col != 'price']]
    y_train = df_processed.loc[train_indices, 'price']
    
    # Hedef aracın özellikleri
    X_target = df_processed.loc[[target_index], [col for col in df_processed.columns if col != 'price']]
    
    # Model eğitimi
    if model_type == 'decision_tree':
        model = DecisionTreeRegressor(
            max_depth=15,
            min_samples_split=3,
            min_samples_leaf=2,
            random_state=42
        )
    else:
        model = DecisionTreeRegressor(random_state=42)
    
    model.fit(X_train, y_train)
    
    # Tahmin yap ve hata hesapla
    y_pred = model.predict(X_target)
    y_actual = df_processed.loc[target_index, 'price']
    prediction_error = abs(y_pred[0] - y_actual)
    
    # Düşük hata = iyi skor (sıralama için kullanılacak)
    score = -prediction_error  # Negatif hata: düşük hata = yüksek skor
    
    return score, {}

def get_top_n_for_table(core_pool_size):
    """
    Tabloda gösterilecek araç sayısını belirler.
    10 araç ile çalışırsa → top 10
    20 ve üzeri ile çalışırsa → top 20
    """
    if core_pool_size < 20:
        return core_pool_size  # 10 araç için top 10
    else:
        return 20  # 20 ve üzeri için top 20


def generate_html_report(model_name, core_results_list, test_results_list, df_full_data, core_pool_size):
    """
    Model sonuçlarını HTML raporu olarak kaydeder.
    """
    # Klasör oluştur
    report_dir = "decision_tree"
    os.makedirs(report_dir, exist_ok=True)
    
    filename = os.path.join(report_dir, f"{model_name.upper().replace(' ', '_')}_CEKIRDEK_TEST_RAPORU_{core_pool_size}.html")
    print(f"'{filename}' raporu oluşturuluyor...")
    
    # Tabloda gösterilecek araç sayısı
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

if __name__ == "__main__":
    try:
        file_path = '/Users/omerkorukmez/Desktop/veri madenciliği/malatyamerkeziliködevi/dataset/vehicle_price_prediction.csv'
        df_full = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"HATA: '{file_path}' dosyası bulunamadı.")
        exit()
    except Exception as e:
        print(f"Veri yüklenirken bir hata oluştu: {e}")
        exit()
    
    missing_cols = [col for col in ALL_COLS if col not in df_full.columns]
    if missing_cols:
        print(f"HATA: Şu kolonlar CSV dosyanızda bulunamadı: {missing_cols}")
        exit()
    print("Veri seti ve tüm kolonlar başarıyla yüklendi.")
    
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
        exit()
    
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
    
    # ⚡⚡⚡ AGRESİF OPTİMİZASYON: Tek bir model eğit, tüm test verisi için toplu tahmin yap
    print("🌲 Decision Tree modeli eğitiliyor (TEK MODEL)...")
    if len(core_vehicle_indices) < 2:
        print("❌ HATA: Yetersiz eğitim verisi.")
        exit(1)
    
    # Model eğitimi - Parametreler overfitting'i önlemek için çok kısıtlayıcı
    model = DecisionTreeRegressor(
        max_depth=5,  # Çok daha sığ ağaç (overfitting'i önlemek için)
        min_samples_split=50,  # Çok daha fazla örnek gereksinimi
        min_samples_leaf=20,  # Yaprak düğümlerinde en az 20 örnek
        max_features='sqrt',  # Her split'te sqrt(n_features) kadar özellik kullan
        random_state=42
    )
    model.fit(X_core, y_core)
    print("✅ Model eğitimi tamamlandı.")
    
    # ⚡⚡⚡ Test verisini hazırla ve toplu tahmin yap
    print("🔮 Test verisi için toplu tahmin yapılıyor...")
    X_test = X_all[test_vehicle_indices]  # Tüm test verisi
    y_test = y_all[test_vehicle_indices]  # Gerçek değerler
    
    # Toplu tahmin (çok daha hızlı!)
    y_pred_all = model.predict(X_test)
    
    # Hataları hesapla
    errors = np.abs(y_pred_all - y_test)
    scores = -errors  # düşük hata = yüksek skor
    
    # Debug: İlk 10 araç için detaylı bilgi göster
    print("📊 İlk 10 araç için detaylı bilgi:")
    for i in range(min(10, len(test_vehicle_indices))):
        test_vehicle_id = test_vehicle_indices[i]
        print(f"    DEBUG - Arac {test_vehicle_id}: Gerçek={y_test[i]:.2f}, Tahmin={y_pred_all[i]:.2f}, Hata={errors[i]:.6f}, Skor={scores[i]:.6f}")
    
    # Sonuçları hazırla
    tested_vehicle_centralities = []
    for i, test_vehicle_id in enumerate(test_vehicle_indices):
        vehicle_data = df_full.loc[test_vehicle_id]
        vehicle_name = f"{vehicle_data['make']} {vehicle_data['model']} (Yıl: {vehicle_data['year']})"
        tested_vehicle_centralities.append((test_vehicle_id, scores[i], vehicle_name))
    
    print("\n--- AŞAMA 2 TAMAMLANDI ---")
    
    tested_vehicle_centralities.sort(key=lambda x: x[1], reverse=True)
    
    print("Test Edilen Araçların Model Tahmin Skorlarına Göre Sıralaması (En İyiden En Kötüye):")
    print(f"{'Sıra':<5} | {'Araç ID':<8} | {'Tahmin Skoru':<20} | {'Araç Bilgisi':<40}")
    print("-" * 80)
    for idx, (arac_id, skor, ad) in enumerate(tested_vehicle_centralities):
        print(f"{idx + 1:<5} | {arac_id:<8} | {skor:<20.4f} | {ad:<40}")
    
    if core_results_list or tested_vehicle_centralities:
        generate_html_report(
            "Karar Ağacı (Decision Tree)",
            core_results_list,
            tested_vehicle_centralities,
            df_full,
            CORE_POOL_SIZE
        )
    else:
        print("Rapor oluşturulamadı, hiç veri üretilmedi.")
    
    print("\n--- İşlem Tamamlandı ---")
