import os
import re
from bs4 import BeautifulSoup
from datetime import datetime
import pandas as pd

# ============================================================================
# AYARLAR - Buradan çekirdek boyutunu değiştirebilirsiniz
# ============================================================================
# Çekirdek grup boyutu (komut satırından parametre verilmezse bu değer kullanılır)
DEFAULT_CORE_POOL_SIZE =500000  # Buraya istediğiniz değeri yazın (10, 20, 40, 50, vb.)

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
# ============================================================================

# Model klasörleri ve dosya isimleri
MODEL_CONFIGS = {
    'Malatya Merkezilik': {
        'folder': 'malatya_merkezilik',
        'filename_patterns': [
            'MALATYA_CEKIRDEK_TEST_RAPORU_{size}.html',
            'MALATYA_CEKIRDEK_TEST_RAPORU {size}.html'
        ],
        'score_column': 'MC Skoru'
    },
    'Karar Ağacı': {
        'folder': 'decision_tree',
        'filename_patterns': [
            'KARAR_AĞACI_(DECISION_TREE)_CEKIRDEK_TEST_RAPORU_{size}.html',
            'KARAR_AGACI_DECISION_TREE_CEKIRDEK_TEST_RAPORU_{size}.html',
            'KARAR_AĞACI_DECISION_TREE_CEKIRDEK_TEST_RAPORU_{size}.html'
        ],
        'score_column': 'Merkezilik Skoru'
    },
    'Rastgele Orman': {
        'folder': 'random_forest',
        'filename_patterns': [
            'RASTGELE_ORMAN_(RANDOM_FOREST)_CEKIRDEK_TEST_RAPORU_{size}.html',
            'RASTGELE_ORMAN_RANDOM_FOREST_CEKIRDEK_TEST_RAPORU_{size}.html',
            'RASTGELE_ORMAN_RANDOM_FOREST_CEKIRDEK_TEST_RAPORU_{size}.html'
        ],
        'score_column': 'Merkezilik Skoru'
    },
    'Doğrusal Regresyon': {
        'folder': 'linear_regression',
        'filename_patterns': [
            'DOĞRUSAL_REGRESYON_(LINEAR_REGRESSION)_CEKIRDEK_TEST_RAPORU_{size}.html',
            'DOGRUSAL_REGRESYON_LINEAR_REGRESSION_CEKIRDEK_TEST_RAPORU_{size}.html',
            'DOĞRUSAL_REGRESYON_LINEAR_REGRESSION_CEKIRDEK_TEST_RAPORU_{size}.html'
        ],
        'score_column': 'Merkezilik Skoru'
    },
    'XGBoost': {
        'folder': 'xgboost',
        'filename_patterns': [
            'XGBOOST_CEKIRDEK_TEST_RAPORU_{size}.html'
        ],
        'score_column': 'Merkezilik Skoru'
    }
}

def find_report_file(folder, filename_patterns, size):
    """
    Rapor dosyasını bulur, farklı isim formatlarını dener.
    """
    for pattern in filename_patterns:
        filename = pattern.format(size=size)
        file_path = os.path.join(folder, filename)
        if os.path.exists(file_path):
            return file_path
    
    # Eğer tam eşleşme bulunamazsa, klasördeki tüm HTML dosyalarını kontrol et
    if os.path.exists(folder):
        for file in os.listdir(folder):
            if file.endswith('.html') and str(size) in file:
                # Çekirdek boyutunu içeren dosyayı bul
                return os.path.join(folder, file)
    
    return None

def parse_html_report(file_path, model_name, score_column_name):
    """
    HTML raporunu parse eder ve çekirdek araçların sıralamasını döndürür.
    """
    if not os.path.exists(file_path):
        return None, f"Rapor dosyası bulunamadı: {file_path}"
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Tabloları bul
        tables = soup.find_all('table')
        if len(tables) < 1:
            return None, "Tablo bulunamadı"
        
        # Malatya Merkezilik için: Aşama 2 tablosunu kullan (test araçları)
        # Diğer modeller için: Tek tablo var (test araçları)
        if model_name == 'Malatya Merkezilik':
            # Aşama 2 başlığını bul
            h2_tags = soup.find_all('h2')
            asama2_index = -1
            for i, h2 in enumerate(h2_tags):
                if 'Aşama 2' in h2.get_text() or 'Test Edilen' in h2.get_text():
                    asama2_index = i
                    break
            
            if asama2_index >= 0 and len(tables) > 1:
                # Aşama 2 tablosu (ikinci tablo)
                core_table = tables[1]  # İkinci tablo Aşama 2 (test araçları)
            else:
                # Eğer Aşama 2 bulunamazsa, son tabloyu kullan
                core_table = tables[-1]
        else:
            # Diğer modeller için: Tek tablo var (test araçları)
            core_table = tables[0]
        
        results = []
        rows = core_table.find_all('tr')[1:]  # İlk satır header, atla
        
        for row in rows:
            cells = row.find_all('td')
            if len(cells) >= 4:
                sira = int(cells[0].get_text(strip=True))
                arac_id = int(cells[1].get_text(strip=True))
                skor = float(cells[2].get_text(strip=True))
                arac_bilgisi = cells[3].get_text(strip=True)
                
                results.append({
                    'sira': sira,
                    'arac_id': arac_id,
                    'skor': skor,
                    'arac_bilgisi': arac_bilgisi
                })
        
        return results, None
    
    except Exception as e:
        return None, f"Hata: {str(e)}"

def generate_comparison_report(core_pool_size):
    """
    Tüm modellerin raporlarını okuyup karşılaştırmalı analiz raporu oluşturur.
    """
    print(f"\n{'='*80}")
    print(f"Model Karşılaştırma Analizi - Çekirdek Boyut: {core_pool_size}")
    print(f"{'='*80}\n")
    
    all_results = {}
    missing_reports = []
    
    # Her model için raporu oku
    for model_name, config in MODEL_CONFIGS.items():
        folder = config['folder']
        filename_patterns = config['filename_patterns']
        file_path = find_report_file(folder, filename_patterns, core_pool_size)
        score_column = config['score_column']
        
        print(f"📊 {model_name} raporu okunuyor...")
        if file_path:
            results, error = parse_html_report(file_path, model_name, score_column)
        else:
            results, error = None, f"Rapor dosyası bulunamadı: {folder} klasöründe {core_pool_size} çekirdek boyutlu rapor yok"
        
        if error:
            print(f"   ⚠️  {error}")
            missing_reports.append((model_name, error))
            all_results[model_name] = None
        else:
            print(f"   ✅ {len(results)} araç bulundu")
            all_results[model_name] = results
    
    # Analiz raporu oluştur
    report_dir = "analiz_raporlari"
    os.makedirs(report_dir, exist_ok=True)
    
    filename = os.path.join(report_dir, f"MODEL_KARSILASTIRMA_ANALIZI_{core_pool_size}.html")
    
    # Tabloda gösterilecek araç sayısı
    top_n_table = get_top_n_for_table(core_pool_size)
    
    # İlk N aracı karşılaştırma tablosu
    comparison_data = []
    for rank in range(1, min(top_n_table + 1, core_pool_size + 1)):  # İlk N araç
        row = {'Sıra': rank}
        for model_name in MODEL_CONFIGS.keys():
            if all_results[model_name] and len(all_results[model_name]) >= rank:
                vehicle = all_results[model_name][rank - 1]
                row[f'{model_name} - Araç ID'] = vehicle['arac_id']
                row[f'{model_name} - Skor'] = f"{vehicle['skor']:.4f}"
                row[f'{model_name} - Araç'] = vehicle['arac_bilgisi']
            else:
                row[f'{model_name} - Araç ID'] = '-'
                row[f'{model_name} - Skor'] = '-'
                row[f'{model_name} - Araç'] = '-'
        comparison_data.append(row)
    
    # Her modelin 1. sıradaki aracı
    top_vehicles = {}
    for model_name in MODEL_CONFIGS.keys():
        if all_results[model_name] and len(all_results[model_name]) > 0:
            top_vehicles[model_name] = all_results[model_name][0]
        else:
            top_vehicles[model_name] = None
    
    # HTML raporu oluştur
    html_content = f"""
    <html>
    <head>
        <title>Model Karşılaştırma Analizi - Çekirdek Boyut: {core_pool_size}</title>
        <style>
            body {{ font-family: Arial, sans-serif; background-color: #f4f4f4; margin: 20px; }}
            h1 {{ text-align: center; color: #333; }}
            h2 {{ color: #555; border-bottom: 2px solid #ccc; padding-bottom: 5px; margin-top: 30px; }}
            h3 {{ color: #666; margin-top: 20px; }}
            .container {{ width: 95%; margin: auto; background-color: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 20px; font-size: 12px; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #4CAF50; color: white; font-weight: bold; }}
            tr:nth-child(even) {{ background-color: #f9f9f9; }}
            tr:hover {{ background-color: #f5f5f5; }}
            .top-vehicle {{ background-color: #e8f5e9; padding: 15px; margin: 10px 0; border-left: 4px solid #4CAF50; }}
            .missing {{ color: #d32f2f; font-weight: bold; }}
            .summary-box {{ background-color: #e3f2fd; padding: 15px; margin: 20px 0; border-radius: 5px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Model Karşılaştırma Analizi</h1>
            <p><strong>Rapor Tarihi:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>Çekirdek Grup Boyutu:</strong> {core_pool_size}</p>
            
            <h2>📊 Her Modelin 1. Sıradaki Aracı</h2>
    """
    
    for model_name, vehicle in top_vehicles.items():
        if vehicle:
            html_content += f"""
            <div class="top-vehicle">
                <h3>{model_name}</h3>
                <p><strong>Araç ID:</strong> {vehicle['arac_id']}</p>
                <p><strong>Merkezilik Skoru:</strong> {vehicle['skor']:.4f}</p>
                <p><strong>Araç Bilgisi:</strong> {vehicle['arac_bilgisi']}</p>
            </div>
            """
        else:
            html_content += f"""
            <div class="top-vehicle">
                <h3>{model_name}</h3>
                <p class="missing">⚠️ Rapor bulunamadı veya okunamadı</p>
            </div>
            """
    
    html_content += f"""
            <h2>📋 İlk {top_n_table} Aracın Karşılaştırması</h2>
            <table>
                <tr>
                    <th>Sıra</th>
    """
    
    for model_name in MODEL_CONFIGS.keys():
        html_content += f"""
                    <th colspan="3">{model_name}</th>
        """
    
    html_content += """
                </tr>
                <tr>
                    <th></th>
    """
    
    for model_name in MODEL_CONFIGS.keys():
        html_content += f"""
                    <th>Araç ID</th>
                    <th>Skor</th>
                    <th>Araç Bilgisi</th>
        """
    
    html_content += """
                </tr>
    """
    
    for row in comparison_data:
        html_content += "<tr>"
        html_content += f"<td><strong>{row['Sıra']}</strong></td>"
        for model_name in MODEL_CONFIGS.keys():
            arac_id = row.get(f'{model_name} - Araç ID', '-')
            skor = row.get(f'{model_name} - Skor', '-')
            arac = row.get(f'{model_name} - Araç', '-')
            html_content += f"""
                    <td>{arac_id}</td>
                    <td>{skor}</td>
                    <td>{arac}</td>
            """
        html_content += "</tr>"
    
    html_content += """
            </table>
            
            <h2>📈 Model Uyumu Analizi</h2>
            <div class="summary-box">
    """
    
    # Hangi araçların kaç modelde ilk N'de olduğunu hesapla
    vehicle_counts = {}
    for model_name, results in all_results.items():
        if results:
            for i, vehicle in enumerate(results[:top_n_table]):  # İlk N araç
                arac_id = vehicle['arac_id']
                if arac_id not in vehicle_counts:
                    vehicle_counts[arac_id] = {
                        'count': 0,
                        'models': [],
                        'info': vehicle['arac_bilgisi'],
                        'scores': {}
                    }
                vehicle_counts[arac_id]['count'] += 1
                vehicle_counts[arac_id]['models'].append(model_name)
                vehicle_counts[arac_id]['scores'][model_name] = vehicle['skor']
    
    # En çok modelde görünen araçlar
    sorted_vehicles = sorted(vehicle_counts.items(), key=lambda x: x[1]['count'], reverse=True)
    
    html_content += f"""
                <h3>En Çok Modelde Görünen Araçlar (İlk {top_n_table}'de)</h3>
                <table>
                    <tr>
                        <th>Araç ID</th>
                        <th>Kaç Modelde Göründü</th>
                        <th>Hangi Modeller</th>
                        <th>Araç Bilgisi</th>
                        <th>Ortalama Skor</th>
                    </tr>
    """
    
    for arac_id, data in sorted_vehicles[:top_n_table]:  # İlk N araç
        avg_score = sum(data['scores'].values()) / len(data['scores'])
        models_str = ', '.join(data['models'])
        html_content += f"""
                    <tr>
                        <td><strong>{arac_id}</strong></td>
                        <td>{data['count']}/{len(MODEL_CONFIGS)}</td>
                        <td>{models_str}</td>
                        <td>{data['info']}</td>
                        <td>{avg_score:.4f}</td>
                    </tr>
        """
    
    html_content += """
                </table>
            </div>
    """
    
    # Eksik raporlar
    if missing_reports:
        html_content += """
            <h2>⚠️ Eksik Raporlar</h2>
            <div class="summary-box">
                <ul>
        """
        for model_name, error in missing_reports:
            html_content += f"""
                    <li><strong>{model_name}:</strong> {error}</li>
            """
        html_content += """
                </ul>
            </div>
        """
    
    html_content += """
            <h2>📝 Açıklama</h2>
            <div class="summary-box">
                <p>
                    Bu rapor, farklı makine öğrenmesi modellerinin çekirdek grup içindeki en merkezi araçları
                    nasıl belirlediğini karşılaştırmaktadır. Her model, aynı çekirdek grup için analiz yapmış
                    ve araçları merkezilik skorlarına göre sıralamıştır.
                </p>
                <p>
                    <strong>Analiz Metrikleri:</strong>
                </p>
                <ul>
                    <li><strong>1. Sıradaki Araç:</strong> Her modelin en merkezi bulduğu araç</li>
                    <li><strong>İlk {top_n_table} Karşılaştırması:</strong> Her modelin ilk {top_n_table} sıradaki araçları</li>
                    <li><strong>Model Uyumu:</strong> Hangi araçların birden fazla modelde üst sıralarda yer aldığı</li>
                </ul>
            </div>
        </div>
    </body>
    </html>
    """
    
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"\n✅ Analiz raporu başarıyla oluşturuldu: {filename}")
        return filename
    except Exception as e:
        print(f"\n❌ Rapor oluşturulurken hata: {e}")
        return None

if __name__ == "__main__":
    import sys
    
    # Çekirdek boyutunu komut satırından al veya kod içindeki DEFAULT_CORE_POOL_SIZE değerini kullan
    if len(sys.argv) > 1:
        try:
            core_size = int(sys.argv[1])
            print(f"📌 Komut satırından alınan çekirdek boyutu: {core_size}")
        except ValueError:
            print("HATA: Çekirdek boyutu bir sayı olmalıdır.")
            print("Kullanım: python model_analiz_raporu.py [çekirdek_boyutu]")
            print("Örnek: python model_analiz_raporu.py 20")
            print(f"\nVeya kod içindeki DEFAULT_CORE_POOL_SIZE değişkenini değiştirin (şu an: {DEFAULT_CORE_POOL_SIZE})")
            sys.exit(1)
    else:
        # Kod içindeki DEFAULT_CORE_POOL_SIZE değerini kullan
        core_size = DEFAULT_CORE_POOL_SIZE
        print(f"📌 Kod içindeki çekirdek boyutu kullanılıyor: {core_size}")
        print(f"💡 Farklı bir boyut için:")
        print(f"   1. Komut satırından: python model_analiz_raporu.py [çekirdek_boyutu]")
        print(f"   2. Kod içinde: Dosyanın başındaki DEFAULT_CORE_POOL_SIZE değişkenini değiştirin")
    
    generate_comparison_report(core_size)
    
    print(f"\n{'='*80}")
    print("Analiz tamamlandı!")
    print(f"{'='*80}\n")

