import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import warnings
import random
import os
import io
import base64
from datetime import datetime

warnings.filterwarnings("ignore", category=UserWarning)

CORE_POOL_SIZE = 20
MINIMUM_SIMILARITY_WEIGHT = 4
TOP_N_FOR_GRAPH = 20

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


def calculate_similarity_weight(arac1_data, arac2_data, min_weight=0):
    """
    İki araç arasındaki benzerlik ağırlığını hesaplar.
    TÜM özellikleri kontrol eder ve gerçek benzerlik ağırlığını döndürür.
    Örnek: 8 özellik benziyorsa ağırlık 8, 5 özellik benziyorsa ağırlık 5 olur.
    
    Mantık: 
    - Make farklıysa modele bakmaz (çünkü zaten farklı olur)
    - Ama yıl, fiyat, body_type gibi diğer özelliklere bakmaya devam eder
    - Tüm özellikler kontrol edilir, erken çıkış yapılmaz
    """
    agirlik = 0
    
    # Make kontrolü
    make1 = arac1_data.get('make')
    make2 = arac2_data.get('make')
    make_same = False
    if make1 is not None and make2 is not None and not (isinstance(make1, float) and (make1 != make1)) and not (isinstance(make2, float) and (make2 != make2)):
        if make1 == make2:
            agirlik += 1
            make_same = True
    
    # Model kontrolü - SADECE make aynıysa yapılır
    # Çünkü make farklıysa model de farklı olur, kontrol etmeye gerek yok
    if make_same:
        model1 = arac1_data.get('model')
        model2 = arac2_data.get('model')
        if model1 is not None and model2 is not None and not (isinstance(model1, float) and (model1 != model1)) and not (isinstance(model2, float) and (model2 != model2)):
            if model1 == model2:
                agirlik += 1
    
    # Diğer kategorik kolonlar (make ve model zaten kontrol edildi)
    for kolon in KATEGORIK_KOLONLAR:
        if kolon in ['make', 'model']:  # Zaten kontrol edildi
            continue
            
        val1 = arac1_data.get(kolon)
        val2 = arac2_data.get(kolon)

        # None veya NaN kontrolü
        if val1 is None or val2 is None or (isinstance(val1, float) and (val1 != val1)) or (isinstance(val2, float) and (val2 != val2)):
            continue

        if val1 == val2:
            agirlik += 1
            # ERKEN ÇIKIŞ KALDIRILDI: Tüm özellikleri kontrol etmek için
            # Eğer min_weight'e ulaştıysak bile diğer özelliklere bakmaya devam et
    
    # Sayısal kolonlar (price dahil - fiyat benzerliği de kontrol edilir)
    remaining_numeric = len(SAYISAL_YUZDE_KOLONLAR) + len(SAYISAL_FARK_KOLONLAR)
    checked_numeric = 0
    
    for kolon in SAYISAL_YUZDE_KOLONLAR + SAYISAL_FARK_KOLONLAR:
        # price artık atlanmıyor - fiyat benzerliği de kontrol ediliyor
            
        val1 = arac1_data.get(kolon)
        val2 = arac2_data.get(kolon)

        # None veya NaN kontrolü
        if val1 is None or val2 is None or (isinstance(val1, float) and (val1 != val1)) or (isinstance(val2, float) and (val2 != val2)):
            checked_numeric += 1
            continue

        try:
            num1 = float(val1)
            num2 = float(val2)
        except (ValueError, TypeError):
            checked_numeric += 1
            continue

        tolerans = SAYISAL_TOLERANS.get(kolon, 0)
        
        if tolerans == 0:
            if num1 == num2:
                agirlik += 1
        else:
            fark = abs(num1 - num2)
            if fark <= tolerans:
                agirlik += 1
        
        checked_numeric += 1
        
        # ERKEN ÇIKIŞ KALDIRILDI: Tüm özellikleri kontrol etmek için
        # Eğer min_weight'e ulaştıysak bile diğer özelliklere bakmaya devam et
        # Böylece gerçek benzerlik ağırlığı (4, 5, 6, 7, 8, vs.) doğru hesaplanır

    return agirlik

def build_graph_from_indices(df_full, vehicle_indices, min_weight, vehicle_data_cache=None):
    """
    Graf oluşturur. vehicle_data_cache kullanılırsa daha hızlı çalışır.
    ⚡ OPTİMİZASYON: İlerleme göstergesi ve bellek optimizasyonları eklendi.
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

    # Düğümleri ekle (cache'den direkt kullan)
    for index in vehicle_indices:
        G.add_node(index, **vehicle_data_cache[index])

    # ⚡ OPTİMİZASYON: İlerleme göstergesi için
    indices_list = list(vehicle_indices)
    total_pairs = len(indices_list) * (len(indices_list) - 1) // 2
    print_interval = max(1, total_pairs // 20)  # 20 adımda bir yazdır
    
    # Kenarları hesapla
    for i in range(len(indices_list)):
        # İlerleme göstergesi (büyük graflar için)
        if len(indices_list) > 1000 and i % (len(indices_list) // 20) == 0:
            progress = (i * len(indices_list)) / total_pairs * 100
            print(f"   İlerleme: {progress:.1f}% ({i}/{len(indices_list)})")
        
        idx1 = indices_list[i]
        arac1_data = vehicle_data_cache[idx1]  # ⚡ Cache'den direkt al (G.nodes yerine)
        
        for j in range(i + 1, len(indices_list)):
            idx2 = indices_list[j]
            arac2_data = vehicle_data_cache[idx2]  # ⚡ Cache'den direkt al

            weight = calculate_similarity_weight(arac1_data, arac2_data, min_weight=min_weight)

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
        weight = calculate_similarity_weight(new_node_data, existing_node_data, min_weight=min_weight)
        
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
    # Ağırlıklı derece kullan: her düğümün tüm komşularına olan kenar ağırlıklarının toplamı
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
    Graf yapısını analiz eder ve neden skorların düşük olduğunu açıklar.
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
    print(f"   - Toplam düğüm sayısı: {G.number_of_nodes()}")
    print(f"   - Toplam kenar sayısı: {G.number_of_edges()}")
    print(f"   - Ortalama kenar başına düğüm: {G.number_of_edges() / G.number_of_nodes():.2f}" if G.number_of_nodes() > 0 else "   - Ortalama kenar başına düğüm: 0")
    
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
        print(f"   - Komşusu olmayan düğüm sayısı: {sum(1 for c in neighbor_counts if c == 0)}")
    
    # En yüksek skorlu düğümlerin detaylı analizi
    if mc_scores:
        top_nodes = sorted(mc_scores.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"\n🏆 En Yüksek 5 Skorlu Düğüm Detayları:")
        for node_id, mc_score in top_nodes:
            degree = weighted_degrees.get(node_id, 0)
            neighbors = list(G.neighbors(node_id))
            neighbor_count = len(neighbors)
            print(f"   Düğüm {node_id}:")
            print(f"      - MC Skoru: {mc_score:.4f}")
            print(f"      - Weighted Degree: {degree:.2f}")
            print(f"      - Komşu Sayısı: {neighbor_count}")
            if neighbors:
                neighbor_degrees = [weighted_degrees.get(n, 0) for n in neighbors]
                avg_neighbor_degree = sum(neighbor_degrees) / len(neighbor_degrees) if neighbor_degrees else 0
                print(f"      - Ortalama Komşu Derecesi: {avg_neighbor_degree:.2f}")
                print(f"      - Oran (d_vi/d_vj ortalaması): {mc_score / neighbor_count:.4f}" if neighbor_count > 0 else "")
    
    # Sorun analizi
    print(f"\n🔍 Sorun Analizi:")
    if G.number_of_edges() == 0:
        print(f"   ⚠️  KRİTİK: Grafikte hiç kenar yok!")
        print(f"      → MINIMUM_SIMILARITY_WEIGHT={MINIMUM_SIMILARITY_WEIGHT} çok yüksek olabilir")
        print(f"      → Araçlar arasında yeterli benzerlik bulunamıyor")
    elif G.number_of_edges() / G.number_of_nodes() < 1:
        print(f"   ⚠️  UYARI: Grafik seyrek (düğüm başına <1 kenar)")
        print(f"      → Bu, düğümlerin az komşusu olduğu anlamına gelir")
        print(f"      → MC skorları düşük çıkar çünkü: MC = Σ(d_vi/d_vj) formülünde toplanacak terim sayısı az")
    else:
        avg_neighbors = sum(neighbor_counts) / len(neighbor_counts) if neighbor_counts else 0
        if avg_neighbors < 3:
            print(f"   ⚠️  UYARI: Ortalama komşu sayısı düşük ({avg_neighbors:.2f})")
            print(f"      → MC skorları düşük çıkar çünkü formül: MC = Σ(d_vi/d_vj)")
            print(f"      → Az komşu = az toplanacak terim = düşük skor")
        
        # Weighted degree benzerliği kontrolü
        if weighted_degrees:
            degrees_list = list(weighted_degrees.values())
            degree_variance = sum((d - sum(degrees_list)/len(degrees_list))**2 for d in degrees_list) / len(degrees_list)
            if degree_variance < 10:
                print(f"   ⚠️  UYARI: Tüm düğümlerin weighted_degree'leri birbirine çok yakın")
                print(f"      → Bu durumda d_vi/d_vj oranları ~1 civarında olur")
                print(f"      → MC skoru ≈ komşu sayısı olur (düşük kalır)")
    
    print(f"{'='*60}\n")


def calculate_single_node_mc(G, target_node, weighted_degrees_cache=None):
    """
    ⚡ OPTİMİZASYON: Sadece bir düğümün MC skorunu hesaplar (tüm grafı hesaplamak yerine).
    weighted_degrees_cache kullanılırsa daha da hızlı çalışır.
    """
    if weighted_degrees_cache is None:
        weighted_degrees_cache = dict(G.degree(weight='weight'))
    
    d_vi = weighted_degrees_cache.get(target_node, 0.0)
    if d_vi == 0:
        return 0.0
    
    total_ratio_sum = 0.0
    for vj in G.neighbors(target_node):
        d_vj = weighted_degrees_cache.get(vj, 0.0)
        if d_vj > 0:
            total_ratio_sum += (d_vi / d_vj)
    
    return total_ratio_sum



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
        # Kenar ağırlıklarını al - gerçek değerleri göster
        edge_labels = {}
        for (u, v) in G_subgraph.edges():
            weight = G_subgraph[u][v].get('weight', 1.0)
            edge_labels[(u, v)] = f"{weight:.1f}" if isinstance(weight, float) else str(weight)
        
        # Debug: Kenar ağırlıklarını yazdır
        if edge_labels:
            unique_weights = set(edge_labels.values())
            print(f"   Graf kenar ağırlıkları: {sorted([float(w) for w in unique_weights])}")
        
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
    
    top_n_table = get_top_n_for_table(core_pool_size)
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

    core_vehicle_indices = list(range(CORE_POOL_SIZE))
    print(f"Çekirdek araçlar (ilk {CORE_POOL_SIZE}) belirlendi: {core_vehicle_indices}")

    # ⚡ PERFORMANS OPTİMİZASYONU: Araç verilerini önceden cache'le
    print("Araç verileri cache'leniyor...")
    vehicle_data_cache = {}
    for idx in core_vehicle_indices:
        vehicle_data_cache[idx] = df_full.loc[idx].to_dict()

    print("\n--- AŞAMA 1: Çekirdek Graf Analizi Başladı ---")
    print(f"⚡ Çekirdek graf oluşturuluyor ({CORE_POOL_SIZE} araç, ~{CORE_POOL_SIZE * (CORE_POOL_SIZE - 1) // 2} benzerlik kontrolü)...")
    print("   Bu işlem biraz zaman alabilir, lütfen bekleyin...")
    G_core = build_graph_from_indices(df_full, core_vehicle_indices, MINIMUM_SIMILARITY_WEIGHT, vehicle_data_cache)
    print(f"✅ Çekirdek graf oluşturuldu: {G_core.number_of_nodes()} düğüm, {G_core.number_of_edges()} kenar")
    
    # Graf yapısını analiz et - neden skorlar düşük?
    analyze_graph_structure(G_core, "AŞAMA 1: Çekirdek Graf Yapısı Analizi")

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
        exit()

    test_vehicle_indices = list(range(test_start_index, test_end_index))
    print(f"\n--- AŞAMA 2: Test Simülasyonu Başladı ---")
    print(f"Toplam {len(test_vehicle_indices)} araç test edilecek (Araç ID: {test_start_index} - {test_end_index-1})")

    tested_vehicle_centralities = []

    # ⚡⚡⚡ AGRESİF OPTİMİZASYON: Graf kopyalama ve NetworkX kullanımını kaldır
    # Çekirdek grafın weighted_degrees'ini önceden hesapla ve cache'le
    print("⚡ Agresif Optimizasyon: Çekirdek grafın weighted_degrees hesaplanıyor...")
    core_weighted_degrees = dict(G_core.degree(weight='weight'))
    
    # ⚡ PERFORMANS OPTİMİZASYONU: Test araçlarının verilerini de cache'le
    print("Optimizasyon: Test araçlarının verileri cache'leniyor...")
    for test_vehicle_id in test_vehicle_indices:
        if test_vehicle_id not in vehicle_data_cache:
            vehicle_data_cache[test_vehicle_id] = df_full.loc[test_vehicle_id].to_dict()

    # Aşama 2: Test araçlarını tek tek ekleyerek MC skorlarını hesapla
    # ⚡⚡⚡ Graf kopyalama YOK - Sadece gerekli hesaplamalar
    print(f"⚡ Toplam {len(test_vehicle_indices)} × {len(core_vehicle_indices)} = {len(test_vehicle_indices) * len(core_vehicle_indices):,} benzerlik hesaplaması yapılacak...")
    for i, test_vehicle_id in enumerate(test_vehicle_indices):
        # İlerleme göstergesi: 100'de bir veya ilk/son araç
        if (i + 1) % max(1, len(test_vehicle_indices) // 20) == 0 or i == 0 or i == len(test_vehicle_indices) - 1:
            progress = (i + 1) / len(test_vehicle_indices) * 100
            print(f"  İlerleme: {progress:.1f}% - İşleniyor: {i + 1}/{len(test_vehicle_indices)} (Test Aracı: {test_vehicle_id})")

        # ⚡⚡⚡ Graf kopyalama YOK - Sadece test aracının kenarlarını hesapla
        test_vehicle_data = vehicle_data_cache[test_vehicle_id]
        
        # Test aracının çekirdek araçlarla olan benzerliklerini hesapla
        test_vehicle_edges = {}  # {core_idx: weight}
        test_vehicle_weighted_degree = 0.0
        
        for core_idx in core_vehicle_indices:
            core_vehicle_data = vehicle_data_cache[core_idx]
            weight = calculate_similarity_weight(test_vehicle_data, core_vehicle_data, min_weight=MINIMUM_SIMILARITY_WEIGHT)
            
            if weight >= MINIMUM_SIMILARITY_WEIGHT:
                test_vehicle_edges[core_idx] = weight
                test_vehicle_weighted_degree += weight

        # Test aracının MC skorunu hesapla
        # MC(test) = Σ (d_test / d_core_updated)
        # d_test = test aracının weighted_degree
        # d_core_updated = çekirdek aracın orijinal weighted_degree + test aracıyla olan kenar ağırlığı
        if test_vehicle_weighted_degree == 0:
            test_vehicle_mc = 0.0
        else:
            total_ratio_sum = 0.0
            for core_idx, edge_weight in test_vehicle_edges.items():
                # Çekirdek aracın orijinal weighted_degree'si + test aracıyla olan kenar ağırlığı
                core_weighted_degree_original = core_weighted_degrees.get(core_idx, 0.0)
                core_weighted_degree_updated = core_weighted_degree_original + edge_weight
                
                if core_weighted_degree_updated > 0:
                    total_ratio_sum += (test_vehicle_weighted_degree / core_weighted_degree_updated)
            test_vehicle_mc = total_ratio_sum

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
    
    # ⚡⚡⚡ BELLEK OPTİMİZASYONU: Son durum grafını SADECE top araçlar için oluştur
    # Tüm araçlar için graf oluşturmak 100,000 düğüm = çok fazla bellek!
    print(f"\n--- Son Durum Grafı Oluşturuluyor (Sadece en yüksek {TOP_N_FOR_GRAPH} araç için) ---")
    top_vehicle_indices = list(set(top_core_ids + top_test_ids))  # Top araçların birleşimi
    G_final = build_graph_from_indices(df_full, top_vehicle_indices, MINIMUM_SIMILARITY_WEIGHT, vehicle_data_cache)  # ⚡ Cache kullan
    print(f"Son durum grafı oluşturuldu: {G_final.number_of_nodes()} düğüm, {G_final.number_of_edges()} kenar")

    if core_results_list:
        generate_static_html_report(
            core_results_list,
            tested_vehicle_centralities,
            G_final,  # Son durum grafı
            top_core_ids,  # En yüksek N çekirdek araç ID'leri
            top_test_ids,  # En yüksek N test araç ID'leri
            df_full,
            CORE_POOL_SIZE
        )
    else:
        print("Rapor oluşturulamadı, hiç veri üretilmedi.")