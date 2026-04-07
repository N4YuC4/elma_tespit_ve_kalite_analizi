import cv2
import numpy as np
from skimage.color import deltaE_ciede2000


# =========================================================
# RENK ÖZELLİĞİ ÇIKARMA FONKSİYONU
# =========================================================
# GİRDİ:
# roi   -> (numpy array) Elmanın görüntüsü (BGR formatında)
# mask  -> (numpy array, opsiyonel) Elma bölgesini gösteren binary maske (0-255)
#
# ÇIKTI:
# (L, a, b) -> Elmanın ortalama LAB renk vektörü (numpy array)
#
# AÇIKLAMA:
# - Görüntü LAB renk uzayına çevrilir
# - Sadece maskede kalan pikseller alınır (arka plan dışlanır)
# - Ortalama renk hesaplanır
def extract_color_feature(roi, mask=None):
    lab = cv2.cvtColor(roi.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    pixels = lab[mask > 0] if mask is not None else lab.reshape(-1, 3)

    if len(pixels) == 0:
        raise ValueError("Mask içinde geçerli piksel yok.")

    return np.mean(pixels, axis=0).astype(np.float32)


# =========================================================
# SINIF MESAFE HESABI (CIEDE2000)
# =========================================================
# GİRDİ:
# sample_lab -> (1x3 numpy array) Test elmasının LAB değeri
# ref_labs   -> (Nx3 numpy array) Referans elmaların LAB değerleri
#
# ÇIKTI:
# float -> Test elması ile referans sınıf arasındaki mesafe
#
# AÇIKLAMA:
# - CIEDE2000 formülü ile renk farkı hesaplanır
# - Tüm referanslara olan fark bulunur
# - Median (ortanca) değer alınır → daha stabil sonuç
def compute_class_distance(sample_lab, ref_labs):
    ref_labs = np.asarray(ref_labs, dtype=np.float32)
    distances = deltaE_ciede2000(
        np.repeat(sample_lab.reshape(1, 1, 3), len(ref_labs), axis=0),
        ref_labs.reshape(-1, 1, 3)
    ).flatten()
    return float(np.median(distances))


# =========================================================
# REFERANS SÖZLÜĞÜ OLUŞTURMA
# =========================================================
# GİRDİ:
# ref_list -> [(index, label), ...]
# Örnek: [(0, "premium"), (1, "orta"), (2, "dusuk")]
#
# ÇIKTI:
# dict -> {"premium": [0], "orta": [1], "dusuk": [2]}
#
# AÇIKLAMA:
# - Aynı sınıfa ait referansları gruplayarak dictionary oluşturur
def build_reference_dict(ref_list):
    ref_dict = {}
    for idx, label in ref_list:
        ref_dict.setdefault(label, []).append(idx)
    return ref_dict


# =========================================================
# GİRDİ DOĞRULAMA (HATA KONTROLLERİ)
# =========================================================
# GİRDİ:
# apples  -> [(id, image), ...]
# ref_list -> [(index, label), ...]
# masks   -> [mask1, mask2, ...] (opsiyonel)
#
# ÇIKTI:
# Hata yoksa None döner, hata varsa exception fırlatır
#
# AÇIKLAMA:
# - Mask sayısı doğru mu kontrol edilir
# - Referans listesi boş mu kontrol edilir
# - Indexler doğru mu kontrol edilir
# - Label'lar geçerli mi kontrol edilir
def validate_inputs(apples, ref_list, masks=None):
    if masks is not None and len(masks) != len(apples):
        raise ValueError("masks uzunluğu apples ile aynı olmalı.")
    if not ref_list:
        raise ValueError("En az bir referans elma verilmelidir.")

    valid_labels = {"premium", "orta", "dusuk"}
    used_indices = set()

    for idx, label in ref_list:
        if not isinstance(idx, int):
            raise TypeError(f"Referans index int olmalı: {idx}")
        if not (0 <= idx < len(apples)):
            raise IndexError(f"Referans index sınır dışında: {idx}")
        if label not in valid_labels:
            raise ValueError(f"Geçersiz sınıf etiketi: {label}")
        if idx in used_indices:
            raise ValueError(f"Aynı elma birden fazla kez referans verilmiş: {idx}")
        used_indices.add(idx)


# =========================================================
# ANA SINIFLANDIRMA FONKSİYONU
# =========================================================
# GİRDİ:
# apples -> [(id, image), ...]
#   Örnek:
#   [
#     (0, img1),
#     (1, img2),
#     (2, img3)
#   ]
#
# ref_list -> [(index, label), ...]
#   Örnek:
#   [
#     (0, "premium"),
#     (1, "orta"),
#     (2, "dusuk")
#   ]
#
# masks -> [mask1, mask2, ...] (opsiyonel)
#   - Her elma için ayrı maske
#   - ROI dışını kapatmak için kullanılır
#
# keep_reference_label -> bool
#   - True  → referanslar kendi label'ını korur
#   - False → referanslar "reference" olarak işaretlenir
#
# ÇIKTI:
# results -> [(id, label), ...]
#   Örnek:
#   [
#     (0, "reference"),
#     (1, "reference"),
#     (2, "reference"),
#     (3, "premium")
#   ]
#
# AÇIKLAMA:
# 1. Tüm elmaların renk özellikleri çıkarılır
# 2. Referanslar sınıflara ayrılır
# 3. Test elması → tüm sınıflarla karşılaştırılır
# 4. En düşük mesafeye sahip sınıf seçilir
def classify_apples_main(apples, ref_list, masks=None, keep_reference_label=False):
    if not apples:
        return []

    validate_inputs(apples, ref_list, masks)
    ref_dict = build_reference_dict(ref_list)

    # Tüm elmaların renk feature'larını çıkar
    apple_features = np.asarray([
        extract_color_feature(roi, masks[i] if masks is not None else None)
        for i, (_, roi) in enumerate(apples)
    ], dtype=np.float32)

    # Referansları sınıflara göre ayır
    class_refs = {label: apple_features[indices] for label, indices in ref_dict.items()}
    ref_index_to_label = dict(ref_list)

    results = []
    for i, (apple_id, _) in enumerate(apples):

        # Eğer referans elma ise
        if i in ref_index_to_label:
            label = ref_index_to_label[i] if keep_reference_label else "reference"

        # Test elması ise sınıflandır
        else:
            scores = {
                label: compute_class_distance(apple_features[i], ref_feats)
                for label, ref_feats in class_refs.items()
            }
            label = min(scores, key=lambda k: scores[k])

        results.append((apple_id, label))

    return results

# =========================================================
# 🔥 EKSTRA İSTATİSTİK FONKSİYONLARI (YENİ EKLENDİ)
# =========================================================


# ---------------------------------------------------------
# 1. RENK İSTATİSTİĞİ
# ---------------------------------------------------------
# GİRDİ:
# roi, mask
#
# ÇIKTI:
# Ortalama + standart sapma
#
# AÇIKLAMA:
# - std düşük → homojen renk (iyi kalite)
# - std yüksek → lekeli / karışık
def compute_color_statistics(roi, mask=None):
    lab = cv2.cvtColor(roi.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    pixels = lab[mask > 0] if mask is not None else lab.reshape(-1, 3)

    if len(pixels) == 0:
        return None

    mean = np.mean(pixels, axis=0)
    std = np.std(pixels, axis=0)

    return {
        "mean_L": float(mean[0]),
        "mean_a": float(mean[1]),
        "mean_b": float(mean[2]),
        "std_L": float(std[0]),
        "std_a": float(std[1]),
        "std_b": float(std[2]),
    }


# ---------------------------------------------------------
# 2. TÜM SINIF MESAFELERİ
# ---------------------------------------------------------
# GİRDİ:
# sample_lab -> test elma feature
# class_refs -> referans feature'lar
#
# ÇIKTI:
# Her sınıfa olan mesafe
#
# AÇIKLAMA:
# - Modelin neden o kararı verdiğini gösterir
def get_distance_scores(sample_lab, class_refs):
    scores = {
        label: compute_class_distance(sample_lab, ref_feats)
        for label, ref_feats in class_refs.items()
    }
    return scores

