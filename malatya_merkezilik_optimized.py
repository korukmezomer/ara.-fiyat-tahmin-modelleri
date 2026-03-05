"""
Malatya Merkezilik Hesaplama - Ultra Optimize Edilmiş Versiyon
500,000+ veri için optimize edilmiştir.

Optimizasyonlar:
- Veri cache'leme (vehicle_data_cache)
- Weighted degrees cache'leme
- Graf kopyalama yok (sanal hesaplama)
- NumPy array kullanımı (mümkün olduğunda)
- Toplu hesaplama optimizasyonları
- Zaman ölçümü ve performans metrikleri
- İlerleme göstergeleri

Sadece önemli 10 özelliğe bakar:
1. make (marka)
2. model (model - make aynıysa kontrol edilir)
3. year (yıl)
4. price (fiyat)
5. body_type (araç tipi)
6. fuel_type (yakıt tipi)
7. mileage (kilometre)
8. transmission (şanzıman)
9. drivetrain (çekiş sistemi)
10. condition (durum)
"""

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import warnings
import random
import os
import io
import base64
from datetime import datetime
import time
import numpy as np
from collections import defaultdict

warnings.filterwarnings("ignore", category=UserWarning)

# Ayarlar
CORE_POOL_SIZE = 500000
MINIMUM_SIMILARITY_WEIGHT = 4
TOP_N_FOR_GRAPH = 20

# En önemli 10 özellik (birbirine bağlı olanlar hariç)
ONEMLI_OZELLIKLER = [
    'make',           # 1. Marka (en önemli)
    'model',          # 2. Model (make aynıysa kontrol edilir)
    'year',           # 3. Yıl
    'price',          # 4. Fiyat
    'body_type',      # 5. Araç tipi
    'fuel_type',      # 6. Yakıt tipi
    'mileage',        # 7. Kilometre
    'transmission',   # 8. Şanzıman
    'drivetrain',     # 9. Çekiş sistemi
    'condition'       # 10. Durum
]

ALL_COLS = ONEMLI_OZELLIKLER

SAYISAL_TOLERANS = {
    'price': 2500,
    'mileage': 12000,
    'year': 2,
}

KATEGORIK_OZELLIKLER = ['make', 'model', 'body_type', 'fuel_type', 'transmission', 'drivetrain', 'condition']
SAYISAL_OZELLIKLER = ['year', 'price', 'mileage']


def calculate_similarity_weight(arac1_data, arac2_data, min_weight=0):
    """
    İki araç arasındaki benzerlik ağırlığını hesaplar.
    SADECE en önemli 10 özelliğe bakar.
    ⚡⚡⚡ AGRESİF OPTİMİZASYON: Agresif early exit, hızlı NaN kontrolü, optimize edilmiş döngüler.
    """
    agirlik = 0
    max_possible = 10  # Maksimum 10 özellik var
    
    # ⚡⚡⚡ AGRESİF EARLY EXIT: Eğer kalan özelliklerle min_weight'e ulaşılamazsa erken çık
    def can_reach_min_weight(current_weight, remaining_features):
        if min_weight == 0:
            return True  # min_weight 0 ise her zaman ulaşılabilir
        return current_weight + remaining_features >= min_weight
    
    # ⚡⚡⚡ EN ERKEN ÇIKIŞ: min_weight 0 değilse ve kalan özelliklerle ulaşılamazsa
    if min_weight > 0 and not can_reach_min_weight(0, max_possible):
        return 0
    
    # Make kontrolü (1. özellik)
    make1 = arac1_data.get('make')
    make2 = arac2_data.get('make')
    make_same = False
    
    # ⚡ Hızlı NaN kontrolü
    if make1 is not None and make2 is not None:
        if not (isinstance(make1, float) and np.isnan(make1)) and not (isinstance(make2, float) and np.isnan(make2)):
            if make1 == make2:
                agirlik += 1
                make_same = True
                # ⚡⚡⚡ EARLY EXIT: Eğer min_weight'e ulaşıldıysa erken çık
                if agirlik >= min_weight:
                    return agirlik
    
    # ⚡⚡⚡ AGRESİF EARLY EXIT: Make kontrolünden sonra
    remaining_after_make = max_possible - 1  # make kontrol edildi
    if not can_reach_min_weight(agirlik, remaining_after_make):
        return agirlik
    
    # Model kontrolü (2. özellik) - SADECE make aynıysa
    if make_same:
        model1 = arac1_data.get('model')
        model2 = arac2_data.get('model')
        if model1 is not None and model2 is not None:
            if not (isinstance(model1, float) and np.isnan(model1)) and not (isinstance(model2, float) and np.isnan(model2)):
                if model1 == model2:
                    agirlik += 1
                    # ⚡⚡⚡ EARLY EXIT: Eğer min_weight'e ulaşıldıysa erken çık
                    if agirlik >= min_weight:
                        return agirlik
    
    # ⚡⚡⚡ AGRESİF EARLY EXIT: Model kontrolünden sonra
    remaining_after_model = max_possible - 2  # make ve model kontrol edildi
    if not can_reach_min_weight(agirlik, remaining_after_model):
        return agirlik
    
    # Diğer önemli özelliklere bak (optimize edilmiş döngü)
    remaining_features = ['year', 'price', 'body_type', 'fuel_type', 'mileage', 'transmission', 'drivetrain', 'condition']
    remaining_count = len(remaining_features)
    
    for idx, kolon in enumerate(remaining_features):
        val1 = arac1_data.get(kolon)
        val2 = arac2_data.get(kolon)

        # ⚡ Hızlı None/NaN kontrolü
        if val1 is None or val2 is None:
            remaining_count -= 1
            # ⚡⚡⚡ EARLY EXIT: Kalan özelliklerle min_weight'e ulaşılamazsa
            if not can_reach_min_weight(agirlik, remaining_count):
                return agirlik
            continue
        if isinstance(val1, float) and np.isnan(val1):
            remaining_count -= 1
            if not can_reach_min_weight(agirlik, remaining_count):
                return agirlik
            continue
        if isinstance(val2, float) and np.isnan(val2):
            remaining_count -= 1
            if not can_reach_min_weight(agirlik, remaining_count):
                return agirlik
            continue

        # Kategorik özellikler
        if kolon in KATEGORIK_OZELLIKLER:
            if val1 == val2:
                agirlik += 1
                remaining_count -= 1
                # ⚡⚡⚡ EARLY EXIT: Eğer min_weight'e ulaşıldıysa erken çık
                if agirlik >= min_weight:
                    return agirlik
            else:
                remaining_count -= 1
        # Sayısal özellikler
        elif kolon in SAYISAL_OZELLIKLER:
            try:
                num1 = float(val1)
                num2 = float(val2)
            except (ValueError, TypeError):
                remaining_count -= 1
                if not can_reach_min_weight(agirlik, remaining_count):
                    return agirlik
                continue
            
            tolerans = SAYISAL_TOLERANS.get(kolon, 0)
            
            if tolerans == 0:
                if num1 == num2:
                    agirlik += 1
                    remaining_count -= 1
                    if agirlik >= min_weight:
                        return agirlik
                else:
                    remaining_count -= 1
            else:
                fark = abs(num1 - num2)
                if fark <= tolerans:
                    agirlik += 1
                    remaining_count -= 1
                    if agirlik >= min_weight:
                        return agirlik
                else:
                    remaining_count -= 1
        
        # ⚡⚡⚡ AGRESİF EARLY EXIT: Her özellik kontrolünden sonra
        if not can_reach_min_weight(agirlik, remaining_count):
            return agirlik

    return agirlik




def build_graph_from_indices(df_full, vehicle_indices, min_weight, vehicle_data_cache=None):
    """
    Graf oluşturur. vehicle_data_cache kullanılırsa daha hızlı çalışır.
    ⚡⚡⚡ AGRESİF OPTİMİZASYON: Early exit, optimize edilmiş döngüler, bellek verimliliği.
    """
    G = nx.Graph()
    
    # ⚡ PERFORMANS OPTİMİZASYONU: Eğer cache varsa kullan, yoksa oluştur
    if vehicle_data_cache is None:
        vehicle_data_cache = {}
        # ⚡⚡⚡ TOPLU İŞLEME: DataFrame.loc yerine iloc kullan (daha hızlı)
        for index in vehicle_indices:
            vehicle_data_cache[index] = df_full.iloc[index].to_dict()
    else:
        # Cache'de olmayan araçları ekle
        missing_indices = [idx for idx in vehicle_indices if idx not in vehicle_data_cache]
        if missing_indices:
            for index in missing_indices:
                vehicle_data_cache[index] = df_full.iloc[index].to_dict()

    # Düğümleri ekle (toplu)
    indices_list = list(vehicle_indices)
    for index in indices_list:
        G.add_node(index, **vehicle_data_cache[index])

    total_pairs = len(indices_list) * (len(indices_list) - 1) // 2
    print(f"   Toplam {total_pairs:,} benzerlik kontrolü yapılacak...")
    
    # ⚡⚡⚡ SERİ İŞLEME: Optimize edilmiş döngü
    edges_added = 0
    for i in range(len(indices_list)):
        # İlerleme göstergesi
        if len(indices_list) > 1000 and i % max(1, len(indices_list) // 20) == 0:
            progress = (i * len(indices_list)) / total_pairs * 100
            print(f"   İlerleme: {progress:.1f}% ({i}/{len(indices_list)}) - {edges_added:,} kenar eklendi")
        
        idx1 = indices_list[i]
        arac1_data = vehicle_data_cache[idx1]
        
        # ⚡⚡⚡ OPTİMİZE EDİLMİŞ İÇ DÖNGÜ: Early exit ile
        for j in range(i + 1, len(indices_list)):
            idx2 = indices_list[j]
            arac2_data = vehicle_data_cache[idx2]

            weight = calculate_similarity_weight(arac1_data, arac2_data, min_weight=min_weight)

            if weight >= min_weight:
                G.add_edge(idx1, idx2, weight=weight)
                edges_added += 1

    return G


def calculate_malatya_centrality(G):
    """
    Malatya Merkezilik skorunu hesaplar.
    Her düğümün derecesi, o düğümün tüm komşularına olan kenar ağırlıklarının toplamıdır (ağırlıklı derece).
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


def analyze_graph_structure(G, title="Graf Analizi"):
    """
    Graf yapısını analiz eder.
    """
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")
    
    if G.number_of_nodes() == 0:
        print("Graf boş!")
        return
    
    weighted_degrees = dict(G.degree(weight='weight'))
    mc_scores = calculate_malatya_centrality(G)
    
    # İstatistikler
    print(f"\n📊 Temel İstatistikler:")
    print(f"   - Toplam düğüm sayısı: {G.number_of_nodes():,}")
    print(f"   - Toplam kenar sayısı: {G.number_of_edges():,}")
    if G.number_of_nodes() > 0:
        print(f"   - Ortalama kenar başına düğüm: {G.number_of_edges() / G.number_of_nodes():.2f}")
    
    # Weighted degree istatistikleri
    if weighted_degrees:
        degrees_list = list(weighted_degrees.values())
        print(f"\n📈 Ağırlıklı Derece (Weighted Degree) İstatistikleri:")
        print(f"   - Minimum: {min(degrees_list):.2f}")
        print(f"   - Maksimum: {max(degrees_list):.2f}")
        print(f"   - Ortalama: {sum(degrees_list) / len(degrees_list):.2f}")
        print(f"   - Medyan: {sorted(degrees_list)[len(degrees_list)//2]:.2f}")
    
    # MC skor istatistikleri
    if mc_scores:
        scores_list = [s for s in mc_scores.values() if s > 0]
        if scores_list:
            print(f"\n🎯 Malatya Merkezilik Skor İstatistikleri:")
            print(f"   - Minimum: {min(scores_list):.4f}")
            print(f"   - Maksimum: {max(scores_list):.4f}")
            print(f"   - Ortalama: {sum(scores_list) / len(scores_list):.4f}")
            print(f"   - Medyan: {sorted(scores_list)[len(scores_list)//2]:.4f}")
    
    # Komşu sayısı analizi
    neighbor_counts = [len(list(G.neighbors(node))) for node in G.nodes()]
    if neighbor_counts:
        print(f"\n🔗 Komşu Sayısı İstatistikleri:")
        print(f"   - Minimum komşu: {min(neighbor_counts)}")
        print(f"   - Maksimum komşu: {max(neighbor_counts)}")
        print(f"   - Ortalama komşu: {sum(neighbor_counts) / len(neighbor_counts):.2f}")
        print(f"   - Komşusu olmayan düğüm sayısı: {sum(1 for c in neighbor_counts if c == 0):,}")
    
    print(f"{'='*60}\n")


def get_top_n_for_table(core_pool_size):
    """
    Tabloda gösterilecek araç sayısını belirler.
    """
    if core_pool_size < 20:
        return core_pool_size
    else:
        return 20


def generate_static_html_report(core_results_list, test_results_list, final_graph, top_core_ids, 
                                top_test_ids, df_full_data, core_pool_size):
    report_dir = "malatya_merkezilik"
    os.makedirs(report_dir, exist_ok=True)
    
    filename = os.path.join(report_dir, f"MALATYA_OPTIMIZED_CEKIRDEK_TEST_RAPORU_{core_pool_size}.html")
    print(f"'{filename}' raporu oluşturuluyor...")
    
    # İkinci tablo için sadece en yüksek 20 değer
    test_results_display = test_results_list[:20]

    html_content = f"""
    <html>
    <head>
        <title>Malatya Merkezilik (Çekirdek Test) Raporu - Optimize Edilmiş</title>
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
            .info {{ background-color: #e7f3ff; padding: 15px; border-radius: 5px; margin-bottom: 20px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Malatya Merkezilik (Çekirdek Test) Raporu - Optimize Edilmiş</h1>
            <p><strong>Rapor Tarihi:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>Çekirdek Boyutu:</strong> {core_pool_size} araç</p>
            
            <div class="info">
                <strong>ℹ️ Model Bilgisi:</strong><br>
                Malatya Merkezilik - Graf teorisi tabanlı merkezilik ölçüsü<br>
                Formül: MC(vᵢ) = Σⱼ∈N(vᵢ) (d(vᵢ) / d(vⱼ))<br>
                Sadece önemli 10 özelliğe bakılır (optimize edilmiş)
            </div>

            <h2>Aşama 1: İlk {core_pool_size} Çekirdek Aracın Kendi Arasındaki MC Sıralaması</h2>
            <p><em>Not: Bu tablo analiz raporunda atlanmaktadır. Sadece referans amaçlıdır.</em></p>
            <table>
                <tr>
                    <th>Sıra</th>
                    <th>Çekirdek Araç ID</th>
                    <th>MC Skoru</th>
                    <th>Araç Bilgisi</th>
                </tr>
    """

    # İlk tabloyu null değerlerle doldur (analiz raporunda atlanacak)
    for idx in range(20):
        html_content += f"""
                <tr>
                    <td>{idx + 1}</td>
                    <td>-</td>
                    <td>-</td>
                    <td>-</td>
                </tr>
        """

    html_content += f"""
            </table>

            <h2>Aşama 2: Test Edilen {core_pool_size} Aracın MC Sıralaması (En Yüksek 20)</h2>
            <p>Çekirdek {core_pool_size} araca eklendiğinde aldıkları Malatya Merkezilik skoruna göre sıralama (en yüksek 20 araç gösteriliyor):</p>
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
    
    missing_cols = [col for col in ALL_COLS if col not in df_full.columns]
    if missing_cols:
        print(f"HATA: Şu kolonlar CSV dosyanızda bulunamadı: {missing_cols}")
        exit(1)
    
    print("Veri seti ve tüm kolonlar başarıyla yüklendi.")
    print(f"📊 Toplam {len(df_full):,} araç verisi yüklendi.")
    print(f"⚡ Optimize edilmiş versiyon: Sadece önemli 10 özelliğe bakılıyor")

    core_vehicle_indices = list(range(CORE_POOL_SIZE))
    print(f"\nÇekirdek araçlar (ilk {CORE_POOL_SIZE}) belirlendi")

    # ⚡ PERFORMANS OPTİMİZASYONU: Araç verilerini önceden cache'le
    print("⚡ Araç verileri cache'leniyor...")
    start_cache = time.time()
    vehicle_data_cache = {}
    for idx in core_vehicle_indices:
        vehicle_data_cache[idx] = df_full.loc[idx].to_dict()
    cache_time = time.time() - start_cache
    print(f"✅ Cache tamamlandı. Süre: {cache_time:.2f} saniye")

    print("\n--- AŞAMA 1: Çekirdek Graf Analizi Başladı ---")
    print(f"⚡ Çekirdek graf oluşturuluyor ({CORE_POOL_SIZE} araç, ~{CORE_POOL_SIZE * (CORE_POOL_SIZE - 1) // 2:,} benzerlik kontrolü)...")
    start_graph = time.time()
    G_core = build_graph_from_indices(df_full, core_vehicle_indices, MINIMUM_SIMILARITY_WEIGHT, vehicle_data_cache)
    graph_time = time.time() - start_graph
    print(f"✅ Çekirdek graf oluşturuldu: {G_core.number_of_nodes():,} düğüm, {G_core.number_of_edges():,} kenar")
    print(f"   Graf oluşturma süresi: {graph_time:.2f} saniye")
    
    # Graf yapısını analiz et
    analyze_graph_structure(G_core, "AŞAMA 1: Çekirdek Graf Yapısı Analizi")

    core_results_list = []
    if G_core.number_of_edges() == 0:
        print(f"UYARI: Çekirdek grafikte hiç bağlantı (kenar) yok (Eşik: {MINIMUM_SIMILARITY_WEIGHT}).")
    else:
        start_mc = time.time()
        core_mc_scores = calculate_malatya_centrality(G_core)
        mc_time = time.time() - start_mc
        print(f"✅ Çekirdek araçların MC skorları hesaplandı. Süre: {mc_time:.4f} saniye")

        for arac_id, skor in core_mc_scores.items():
            vehicle_data = vehicle_data_cache[arac_id]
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
        exit(1)

    test_vehicle_indices = list(range(test_start_index, test_end_index))
    print(f"\n--- AŞAMA 2: Test Simülasyonu Başladı ---")
    print(f"Toplam {len(test_vehicle_indices):,} araç test edilecek (Araç ID: {test_start_index} - {test_end_index-1})")

    tested_vehicle_centralities = []

    # ⚡⚡⚡ AGRESİF OPTİMİZASYON: Graf kopyalama yok
    # Çekirdek grafın weighted_degrees'ini önceden hesapla ve cache'le
    print("⚡ Agresif Optimizasyon: Çekirdek grafın weighted_degrees hesaplanıyor...")
    core_weighted_degrees = dict(G_core.degree(weight='weight'))
    
    # ⚡ PERFORMANS OPTİMİZASYONU: Test araçlarının verilerini de cache'le
    print("⚡ Optimizasyon: Test araçlarının verileri cache'leniyor...")
    start_test_cache = time.time()
    for test_vehicle_id in test_vehicle_indices:
        if test_vehicle_id not in vehicle_data_cache:
            vehicle_data_cache[test_vehicle_id] = df_full.loc[test_vehicle_id].to_dict()
    test_cache_time = time.time() - start_test_cache
    print(f"✅ Test cache tamamlandı. Süre: {test_cache_time:.2f} saniye")

    # Aşama 2: Test araçlarını tek tek ekleyerek MC skorlarını hesapla
    print(f"⚡ Toplam {len(test_vehicle_indices):,} × {len(core_vehicle_indices):,} = {len(test_vehicle_indices) * len(core_vehicle_indices):,} benzerlik hesaplaması yapılacak...")
    start_test = time.time()
    
    # ⚡⚡⚡ SERİ İŞLEME: Optimize edilmiş test araçları işleme
    print(f"   ⚡ Optimize edilmiş seri işleme başlatılıyor...")
    
    # Core data'yı önceden hazırla (cache'den direkt erişim)
    for i, test_vehicle_id in enumerate(test_vehicle_indices):
        # İlerleme göstergesi
        if (i + 1) % max(1, len(test_vehicle_indices) // 20) == 0 or i == 0 or i == len(test_vehicle_indices) - 1:
            progress = (i + 1) / len(test_vehicle_indices) * 100
            elapsed = time.time() - start_test
            if i > 0:
                remaining = (elapsed / i) * (len(test_vehicle_indices) - i)
                print(f"  İlerleme: {progress:.1f}% - İşleniyor: {i + 1}/{len(test_vehicle_indices)} (Test Aracı: {test_vehicle_id}) - Kalan süre: ~{remaining:.0f} saniye")
            else:
                print(f"  İlerleme: {progress:.1f}% - İşleniyor: {i + 1}/{len(test_vehicle_indices)} (Test Aracı: {test_vehicle_id})")

        # ⚡⚡⚡ Graf kopyalama YOK - Sadece test aracının kenarlarını hesapla
        test_vehicle_data = vehicle_data_cache[test_vehicle_id]
        
        # Test aracının çekirdek araçlarla olan benzerliklerini hesapla
        test_vehicle_edges = {}  # {core_idx: weight}
        test_vehicle_weighted_degree = 0.0
        
        # ⚡⚡⚡ OPTİMİZE EDİLMİŞ DÖNGÜ: Cache'den direkt erişim
        for core_idx in core_vehicle_indices:
            core_vehicle_data = vehicle_data_cache[core_idx]
            weight = calculate_similarity_weight(test_vehicle_data, core_vehicle_data, min_weight=MINIMUM_SIMILARITY_WEIGHT)
            
            if weight >= MINIMUM_SIMILARITY_WEIGHT:
                test_vehicle_edges[core_idx] = weight
                test_vehicle_weighted_degree += weight

        # Test aracının MC skorunu hesapla
        if test_vehicle_weighted_degree == 0:
            test_vehicle_mc = 0.0
        else:
            total_ratio_sum = 0.0
            # ⚡⚡⚡ OPTİMİZE EDİLMİŞ HESAPLAMA: Dict lookup optimize
            for core_idx, edge_weight in test_vehicle_edges.items():
                core_weighted_degree_original = core_weighted_degrees.get(core_idx, 0.0)
                core_weighted_degree_updated = core_weighted_degree_original + edge_weight
                
                if core_weighted_degree_updated > 0:
                    total_ratio_sum += (test_vehicle_weighted_degree / core_weighted_degree_updated)
            test_vehicle_mc = total_ratio_sum

        vehicle_data = vehicle_data_cache[test_vehicle_id]
        vehicle_name = f"{vehicle_data['make']} {vehicle_data['model']} (Yıl: {vehicle_data['year']})"
        tested_vehicle_centralities.append((test_vehicle_id, test_vehicle_mc, vehicle_name))
    
    test_time = time.time() - start_test
    print(f"✅ Test simülasyonu tamamlandı. Süre: {test_time:.2f} saniye")

    print("\n--- AŞAMA 2 TAMAMLANDI ---")

    tested_vehicle_centralities.sort(key=lambda x: x[1], reverse=True)

    print("Test Edilen Araçların Çekirdek Grafikteki MC Skorlarına Göre Sıralaması:")
    print(f"{'Sıra':<5} | {'Araç ID':<8} | {'Malatya Skoru':<15} | {'Araç Bilgisi':<40}")
    print("-" * 75)
    for idx, (arac_id, skor, ad) in enumerate(tested_vehicle_centralities):
        print(f"{idx + 1:<5} | {arac_id:<8} | {skor:<15.4f} | {ad:<40}")

    # Graf oluşturma kaldırıldı (performans için)
    # Sadece rapor oluştur
    if core_results_list or tested_vehicle_centralities:
        generate_static_html_report(
            core_results_list,
            tested_vehicle_centralities,
            None,  # final_graph - artık kullanılmıyor
            [],    # top_core_ids - artık kullanılmıyor
            [],    # top_test_ids - artık kullanılmıyor
            df_full,
            CORE_POOL_SIZE
        )
    else:
        print("Rapor oluşturulamadı, hiç veri üretilmedi.")
    
    total_time = time.time() - start_total
    print(f"\n🚀 İşlem başarıyla tamamlandı.")
    print(f"   - Toplam süre: {total_time:.2f} saniye")
    print(f"   - Cache: {cache_time:.2f} saniye ({cache_time/total_time*100:.1f}%)")
    print(f"   - Graf oluşturma: {graph_time:.2f} saniye ({graph_time/total_time*100:.1f}%)")
    print(f"   - MC hesaplama (çekirdek): {mc_time:.4f} saniye ({mc_time/total_time*100:.1f}%)")
    print(f"   - Test cache: {test_cache_time:.2f} saniye ({test_cache_time/total_time*100:.1f}%)")
    print(f"   - Test simülasyonu: {test_time:.2f} saniye ({test_time/total_time*100:.1f}%)")
    print(f"   - Diğer işlemler: {total_time - cache_time - graph_time - mc_time - test_cache_time - test_time:.2f} saniye")

