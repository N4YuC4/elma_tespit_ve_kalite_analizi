"""
# stats_manager.py

Bu modül, analiz süreci sonucunda ortaya çıkan verilerin bir araya getirilmesini,
sayılmasını ve analiz edilmesini (istatistik/raporlanması) yönetir. Kaç tane Yüksek, 
Orta, Düşük kalite elma olduğunu tutar, bunların kendi sınıfları içerisindeki renksel homojenlik 
(sapma oranları) istatistiklerini formüle eder ve bu sayısal verileri hem kullanıcı arayüzü 
için HTML olarak dışarı sunar hem de .txt formatında dosyaya dökülme işlemleri sırasında 
tabanlı bir depo görevi görür.
"""

from datetime import datetime
import numpy as np
from typing import Optional, List, Dict, Any, Tuple

class StatsManager:
    """
    Analiz sistemi için istatistiksel toplama ve rapor oluşturma işlemlerini yönetir.
    
    Nesne sayılarını, kalite dağılımlarını takip eder ve endüstriyel standartlarda 
    işlenebilir raporlar oluşturmak için gelişmiş metrikleri 
    (standart sapma, homojenlik, LAB ortalamaları) hesaplar.
    """
    def __init__(self) -> None:
        """Yöneticiyi başlatır ve tüm sayaçları sıfırlar."""
        self.logs: List[str] = []
        self.reset_stats()

    def reset_stats(self) -> None:
        """
        Tüm sayaçları sıfırlar ve birikmiş sınıf metriklerini temizler.
        
        Raporların güncelliğini sağlamak ve farklı partiler arasında veri sızıntısını 
        önlemek için her görsel analizinin başında çağrılır.
        """
        self.current_stats: Dict[str, int] = {
            'total_apples': 0,
            'total_crates': 0,
            'Yüksek': 0,
            'Orta': 0,
            'Düşük': 0,
            'unclassified': 0
        }
        self.metrics: Dict[str, Dict[str, Any]] = {
            'Yüksek': {'scores': [], 'labs': [], 'refs': 0},
            'Orta': {'scores': [], 'labs': [], 'refs': 0},
            'Düşük': {'scores': [], 'labs': [], 'refs': 0}
        }

    def update_detections(self, detections: List[Dict[str, Any]], ref_counts: Optional[Dict[str, int]] = None) -> None:
        """
        Son tahmin ve analiz geçişinden elde edilen sonuçları toplar.
        
        Elma ve kasa sayılarını günceller ve ayrıntılı görsel istatistikler için 
        kalite sınıflandırma sonuçlarını gruplandırır.
        
        Args:
            detections (List[Dict[str, Any]]): Tahmin motorundan gelen tespit sözlükleri listesi.
            ref_counts (Dict[str, int], optional): Kalite etiketlerinin havuzdaki mevcut 
                referans örnek sayılarıyla eşleşmesi.
        """
        self.reset_stats()
        if ref_counts:
            for cls in self.metrics:
                self.metrics[cls]['refs'] = ref_counts.get(cls, 0)

        for det in detections:
            name: str = det.get('name', 'elma').lower()
            if 'elma' in name or 'apple' in name:
                self.current_stats['total_apples'] += 1
                quality: str = det.get('quality', 'unclassified')
                if quality in self.current_stats:
                    self.current_stats[quality] += 1
                    
                    # Accumulate metrics for scientific deep dive
                    if quality in self.metrics:
                        if 'score' in det: self.metrics[quality]['scores'].append(det['score'])
                        if 'feature' in det: self.metrics[quality]['labs'].append(det['feature'])
                        
            elif 'kasa' in name or 'crate' in name:
                self.current_stats['total_crates'] += 1

    def add_log(self, message: str) -> None:
        """
        Oturum günlüğüne zaman damgalı bir ileti ekler.
        
        Args:
            message (str): Günlüğe kaydedilecek metin iletisi.
        """
        time_str: str = datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"[{time_str}] {message}")

    def get_log_html(self) -> str:
        """
        Oturum günlüğünü HTML güvenli bir dizeye dönüştürür.
        
        Returns:
            str: Satır sonu ile ayrılmış günlük metni.
        """
        return "<br>".join(self.logs)

    def get_detailed_report_html(self) -> str:
        """
        Profesyonel, stilize edilmiş bir endüstriyel rapor oluşturur.
        
        Hesaplanan Metrikler:
        - Sınıf yüzdesi dağılımı.
        - Medyan CIEDE2000 mesafesi (Hata).
        - İstatistiksel Homojenlik (1 - Değişim Katsayısı).
        - Ortalama LAB renk öznitelikleri.
        
        Returns:
            str: QTextBrowser'da görüntülenmek üzere tam stilize HTML içeriği.
        """
        total: int = self.current_stats['total_apples']
        if total == 0:
            return "<div style='text-align: center; color: #888; padding-top: 40px;'>Analiz Bekleniyor...</div>"
            
        def calculate_advanced_metrics(class_name: str) -> Dict[str, Any]:
            data: Dict[str, Any] = self.metrics[class_name]
            count: int = self.current_stats.get(class_name, 0)
            if not data['scores']:
                return {"err": "---", "lab": "---", "std": "---", "hom": "---", "ref": data['refs'], "perc": 0.0}
            
            # Bilimsel Formüller
            avg_score: float = sum(data['scores']) / len(data['scores'])
            
            # Gerçek dünya doğruluğu için Örnek Standart Sapma (ddof=1) kullan
            if len(data['scores']) > 1:
                std_score: float = float(np.std(data['scores'], ddof=1))
                # Homojenlik: 100 * (1 - CV) burada CV = std / ortalama
                # Maksimum %100 ile sınırlandırılmıştır, sınıfın ne kadar "tekdüze" olduğunu temsil eder
                cv: float = std_score / avg_score if avg_score > 0 else 0
                homogeneity: float = max(0.0, float(100.0 * (1.0 - cv)))
                std_str: str = f"{std_score:.2f}"
                hom_str: str = f"%{homogeneity:.1f}"
            else:
                std_str = "Solo" # Single item has no variation
                hom_str = "%100" 
            
            avg_lab: np.ndarray = np.mean(data['labs'], axis=0) if data['labs'] else np.array([0,0,0])
            
            return {
                "err": f"{avg_score:.2f}",
                "std": std_str,
                "hom": hom_str,
                "lab": f"L:{avg_lab[0]:.0f} a:{avg_lab[1]:.0f} b:{avg_lab[2]:.0f}",
                "ref": data['refs'],
                "perc": (count / total) * 100 if total > 0 else 0
            }

        # Özet Göstergeler Bölümü
        summary_html: str = f"""
        <table width="100%" cellpadding="5">
            <tr>
                <td style="color: #888; font-size: 11px;">TOPLAM ELMA</td>
                <td style="color: #888; font-size: 11px;">KASA SAYISI</td>
            </tr>
            <tr>
                <td style="color: #3498DB; font-size: 20px; font-weight: bold;">{total}</td>
                <td style="color: #FFF; font-size: 20px; font-weight: bold;">{self.current_stats['total_crates']}</td>
            </tr>
        </table>
        <div style="height: 1px; background: #333; margin: 10px 0;"></div>
        """

        # Kalite Detayları Bölümü
        class_html: str = ""
        for cls, color in [('Yüksek', '#2ECC71'), ('Orta', '#F1C40F'), ('Düşük', '#E74C3C')]:
            m: Dict[str, Any] = calculate_advanced_metrics(cls)
            class_html += f"""
            <div style="margin-bottom: 12px;">
                <div style="font-size: 12px; color: {color}; font-weight: bold;">{cls.upper()} <span style="color: #FFF;">%{m.get('perc',0):.1f}</span></div>
                <table width="100%" cellpadding="2">
                    <tr style="font-size: 10px; color: #888;">
                        <td>ΔE₀₀ (Hata/σ)</td>
                        <td align="center">Homojenlik</td>
                        <td align="right">LAB (Ortalama)</td>
                    </tr>
                    <tr style="font-size: 11px; color: #FFF;">
                        <td>{m['err']} <span style="color: #555;">({m['std']})</span></td>
                        <td align="center" style="color: #F1C40F;">{m['hom']}</td>
                        <td align="right">{m['lab']}</td>
                    </tr>
                </table>
            </div>
            """

        # Endüstriyel İçgörü Bölümü
        # En iyi standart sapmayı güvenli bir şekilde hesapla
        std_list = [float(calculate_advanced_metrics(c)['std']) for c in self.metrics if self.metrics[c]['scores'] and calculate_advanced_metrics(c)['std'] != "Solo"]
        best_std_str = f"{min(std_list):.2f}" if std_list else "0.00"

        insight_html: str = f"""
        <div style="background: #111; padding: 10px; border-radius: 5px; border-left: 3px solid #3498DB; margin-top: 10px;">
            <div style="color: #3498DB; font-size: 10px; font-weight: bold; margin-bottom: 5px;">BİLİMSEL KARAR METRİKLERİ</div>
            <table width="100%" style="font-size: 10px; color: #AAA;">
                <tr>
                    <td>Referans Havuzu Gücü:</td>
                    <td align="right" style="color: #FFF;">{sum(v['refs'] for v in self.metrics.values())} Örnek</td>
                </tr>
                <tr>
                    <td>Sınıf Kararlılığı (En İyi σ):</td>
                    <td align="right" style="color: #2ECC71;">
                        {best_std_str}
                    </td>
                </tr>
            </table>
        </div>
        """

        return f"""
        <div style="font-family: 'Segoe UI', Arial; color: #FFF; background-color: #1A1A1A; border: 1px solid #3498DB; border-radius: 8px; padding: 15px;">
            <div style="color: #3498DB; font-size: 16px; font-weight: bold; margin-bottom: 15px; border-bottom: 1px solid #333; padding-bottom: 5px;">📊 ENDÜSTRİYEL ANALİZ MERKEZİ</div>
            {summary_html}
            {class_html}
            {insight_html}
        </div>
        """

def get_manager() -> StatsManager:
    """
    StatsManager için fabrika fonksiyonu.
    
    Returns:
        StatsManager: Yeni bir örnek.
    """
    return StatsManager()
