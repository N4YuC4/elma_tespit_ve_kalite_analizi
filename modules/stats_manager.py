from datetime import datetime

class StatsManager:
    def __init__(self):
        self.logs = []
        self.current_stats = {
            'total_apples': 0,
            'total_crates': 0,
            'Yüksek': 0,
            'Orta': 0,
            'Düşük': 0,
            'unclassified': 0
        }

    def update_detections(self, detections):
        """Update detection counts (Apples vs Crates)."""
        self.reset_stats()
        for det in detections:
            name = det.get('name', 'elma').lower()
            if 'elma' in name or 'apple' in name:
                self.current_stats['total_apples'] += 1
                quality = det.get('quality', 'unclassified')
                if quality in self.current_stats:
                    self.current_stats[quality] += 1
            elif 'kasa' in name or 'crate' in name:
                self.current_stats['total_crates'] += 1

    def reset_stats(self):
        """Zero out counters."""
        for key in self.current_stats:
            self.current_stats[key] = 0

    def add_log(self, message):
        """Add a timestamped log entry."""
        time_str = datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"[{time_str}] {message}")

    def get_log_html(self):
        """Return logs as formatted HTML."""
        return "<br>".join(self.logs[-15:]) # Show last 15 logs

    def get_stats_report(self):
        """Generate a user-friendly report in HTML."""
        total = self.current_stats['total_apples']
        if total == 0:
            return "<b>Henüz analiz edilmedi.</b>"
            
        # Quality distribution percentages
        high_p = (self.current_stats['Yüksek'] / total) * 100 if total > 0 else 0
        mid_p = (self.current_stats['Orta'] / total) * 100 if total > 0 else 0
        low_p = (self.current_stats['Düşük'] / total) * 100 if total > 0 else 0
        
        report = f"""
        <div style='line-height: 1.6;'>
            <h3 style='color: #2ECC71;'>Tespit Özeti</h3>
            <b>Toplam Elma:</b> {total}<br>
            <b>Toplam Kasa:</b> {self.current_stats['total_crates']}<br>
            <hr>
            <h3 style='color: #2ECC71;'>Kalite Analizi (%)</h3><br>
            <span style='color: #2ECC71;'>Yüksek:</span> {high_p:.1f}% ({self.current_stats['Yüksek']})<br>
            <span style='color: #F1C40F;'>Orta:</span> {mid_p:.1f}% ({self.current_stats['Orta']})<br>
            <span style='color: #E74C3C;'>Düşük:</span> {low_p:.1f}% ({self.current_stats['Düşük']})<br>
        </div>
        """
        return report

def get_manager():
    return StatsManager()
