from datetime import datetime
import numpy as np

class StatsManager:
    def __init__(self):
        self.logs = []
        self.reset_stats()

    def reset_stats(self):
        """Zero out counters and metrics (v8.5)."""
        self.current_stats = {
            'total_apples': 0,
            'total_crates': 0,
            'Yüksek': 0,
            'Orta': 0,
            'Düşük': 0,
            'unclassified': 0
        }
        self.metrics = {
            'Yüksek': {'scores': [], 'labs': [], 'refs': 0},
            'Orta': {'scores': [], 'labs': [], 'refs': 0},
            'Düşük': {'scores': [], 'labs': [], 'refs': 0}
        }

    def update_detections(self, detections, ref_counts=None):
        """Update counts and scientific metrics (v8.5)."""
        self.reset_stats()
        if ref_counts:
            for cls in self.metrics:
                self.metrics[cls]['refs'] = ref_counts.get(cls, 0)

        for det in detections:
            name = det.get('name', 'elma').lower()
            if 'elma' in name or 'apple' in name:
                self.current_stats['total_apples'] += 1
                quality = det.get('quality', 'unclassified')
                if quality in self.current_stats:
                    self.current_stats[quality] += 1
                    
                    # Accumulate metrics for scientific deep dive
                    if quality in self.metrics:
                        if 'score' in det: self.metrics[quality]['scores'].append(det['score'])
                        if 'feature' in det: self.metrics[quality]['labs'].append(det['feature'])
                        
            elif 'kasa' in name or 'crate' in name:
                self.current_stats['total_crates'] += 1

    def add_log(self, message):
        """Add a timestamped log entry."""
        time_str = datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"[{time_str}] {message}")

    def get_log_html(self):
        """Return logs as formatted HTML."""
        return "<br>".join(self.logs)

    def get_detailed_report_html(self):
        """Generate an Industrial Data Analysis Station report (v8.5)."""
        total = self.current_stats['total_apples']
        if total == 0:
            return "<div style='text-align: center; color: #888; padding-top: 40px;'>Analiz Bekleniyor...</div>"
            
        def calculate_advanced_metrics(class_name):
            data = self.metrics[class_name]
            count = self.current_stats.get(class_name, 0)
            if not data['scores']:
                return {"err": "---", "lab": "---", "std": "---", "hom": "---", "ref": data['refs']}
            
            # 📉 Scientific Formulas (v8.6.1)
            avg_score = sum(data['scores']) / len(data['scores'])
            
            # Use Sample Standard Deviation (ddof=1) for real-world accuracy if N > 1
            if len(data['scores']) > 1:
                std_score = np.std(data['scores'], ddof=1)
                # Homogeneity: 100 * (1 - CV) where CV = std / mean
                # Clamped to 100% max, represent how "uniform" the class is
                cv = std_score / avg_score if avg_score > 0 else 0
                homogeneity = max(0, 100 * (1 - cv))
                std_str = f"{std_score:.2f}"
                hom_str = f"%{homogeneity:.1f}"
            else:
                std_str = "Solo" # Single item has no variation
                hom_str = "%100" 
            
            avg_lab = np.mean(data['labs'], axis=0) if data['labs'] else [0,0,0]
            
            return {
                "err": f"{avg_score:.2f}",
                "std": std_str,
                "hom": hom_str,
                "lab": f"L:{avg_lab[0]:.0f} a:{avg_lab[1]:.0f} b:{avg_lab[2]:.0f}",
                "ref": data['refs'],
                "perc": (count / total) * 100 if total > 0 else 0
            }

        # Bulley 1: Summary Top Indicators
        summary_html = f"""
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

        # Bulletin 2: Quality Class Details
        class_html = ""
        for cls, color in [('Yüksek', '#2ECC71'), ('Orta', '#F1C40F'), ('Düşük', '#E74C3C')]:
            m = calculate_advanced_metrics(cls)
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

        # Bulletin 3: Industrial Insights
        insight_html = f"""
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
                        {min([float(calculate_advanced_metrics(c)['std']) for c in self.metrics if self.metrics[c]['scores'] and calculate_advanced_metrics(c)['std'] != "Solo"] or [0.0]):.2f}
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

def get_manager():
    return StatsManager()
