/** Kamus label bahasa Indonesia yang ramah agar pengguna awam maupun tim operasional mudah memahami fitur ML. */

export const FEATURE_LABELS_ID: Record<string, string> = {
  promised_days: 'Janji Estimasi Kirim (SLA)',
  is_promised_anomaly: 'Anomali Tanggal SLA',
  approval_delay_hours: 'Lama Proses Persetujuan (Jam)',
  shipping_limit_days: 'Batas Kirim Penjual (Hari)',
  item_count: 'Jumlah Barang dalam Order',
  unique_sellers: 'Jumlah Penjual dalam Order',
  unique_products: 'Jumlah Jenis Produk',
  total_price: 'Total Harga Barang',
  total_freight_value: 'Total Biaya Ongkir',
  freight_ratio: 'Rasio Ongkir vs Harga',
  total_weight_g: 'Berat Total Paket (gram)',
  max_weight_g: 'Berat Barang Terberat (gram)',
  total_volume_cm3: 'Volume Paket (cm³)',
  total_payment_value: 'Total Nilai Pembayaran',
  max_payment_installments: 'Jumlah Cicilan Maksimal',
  payment_count: 'Jumlah Transaksi Bayar',
  haversine_distance_km: 'Jarak Kirim (km)',
  is_geo_missing: 'Koordinat Tidak Tersedia',
  is_cross_state: 'Pengiriman Lintas Provinsi',
  approved_hour: 'Jam Persetujuan Order',
  approved_dayofweek: 'Hari Persetujuan Order',
  is_weekend_approved: 'Disetujui di Akhir Pekan',
  approved_month: 'Bulan Persetujuan Order',
  seller_hist_late_rate: 'Riwayat Telat Penjual',
  seller_hist_order_count: 'Pengalaman Order Penjual',
  route_hist_late_rate: 'Riwayat Telat Rute Ini',
  seller_state: 'Provinsi Asal (Penjual)',
  customer_state: 'Provinsi Tujuan (Pembeli)',
  primary_category_english: 'Kategori Produk Utama',
  primary_payment_type: 'Metode Pembayaran',
};

export const PAYMENT_LABELS_ID: Record<string, string> = {
  credit_card: 'Kartu Kredit',
  boleto: 'Transfer / Boleto',
  voucher: 'Voucher',
  debit_card: 'Kartu Debit',
  unknown: 'Tidak Diketahui',
};

export const MONTH_LABELS_ID: Record<number, string> = {
  1: 'Januari',
  2: 'Februari',
  3: 'Maret',
  4: 'April',
  5: 'Mei',
  6: 'Juni',
  7: 'Juli',
  8: 'Agustus',
  9: 'September',
  10: 'Oktober',
  11: 'November',
  12: 'Desember',
};

export const TIER_LABELS_ID: Record<string, string> = {
  'High Risk': 'Risiko Tinggi',
  'Medium Risk': 'Perlu Dipantau',
  'Low Risk': 'Risiko Rendah',
};

export const LEAKAGE_REASON_ID: Record<string, string> = {
  order_delivered_carrier_date:
    'Terjadi beberapa hari setelah order disetujui (saat paket diserahkan ke kurir), sehingga membocorkan keterlambatan pengiriman.',
  order_delivered_customer_date:
    'Tanggal paket benar-benar sampai ke pembeli; ini rumus pembuat target terlambat itu sendiri (100% bocor).',
  order_status:
    'Status akhir order (selesai/batal) baru diketahui di akhir siklus, belum ada saat order disetujui.',
  review_score:
    'Rating pembeli baru muncul setelah paket sampai; pembeli memberi bintang rendah karena paketnya sudah terlanjur telat.',
  'review_comment_title / review_comment_message':
    'Komentar pembeli pasca-pengiriman sering secara langsung menyebut keterlambatan paket.',
  'review_creation_date / review_answer_timestamp':
    'Waktu pembuatan ulasan yang baru tercatat setelah pengiriman selesai.',
  'all columns':
    'Tabel funnel pemasaran akuisisi penjual (B2B), tidak relevan dengan proses pengiriman paket.',
};

export function getFeatureLabel(code: string): string {
  return FEATURE_LABELS_ID[code] ?? code;
}

export function getTierLabel(tier: string): string {
  return TIER_LABELS_ID[tier] ?? tier;
}

export function getPaymentLabel(code: string): string {
  return PAYMENT_LABELS_ID[code] ?? code;
}

export function formatCategoryLabel(code: string): string {
  return code
    .split('_')
    .map((w) => (w ? w[0].toUpperCase() + w.slice(1) : ''))
    .join(' ');
}

export function formatFeatureValue(feature: string, val: string | number | null): string {
  if (val === null || val === undefined) return 'Tidak tersedia';
  if (typeof val === 'number') {
    if (feature.endsWith('_rate') || feature === 'freight_ratio') {
      return `${(val * 100).toFixed(1)}%`;
    }
    if (feature === 'haversine_distance_km') {
      return `${Math.round(val).toLocaleString('id-ID')} km`;
    }
    if (feature === 'promised_days' || feature === 'shipping_limit_days') {
      return `${val.toFixed(1)} hari`;
    }
    if (feature === 'approved_month') {
      return MONTH_LABELS_ID[val] ?? `Bulan ${val}`;
    }
    if (feature === 'is_cross_state' || feature === 'is_weekend_approved') {
      return val === 1 ? 'Ya' : 'Tidak';
    }
    return val.toLocaleString('id-ID');
  }
  if (feature === 'primary_payment_type') return getPaymentLabel(val);
  if (feature === 'primary_category_english') return formatCategoryLabel(val);
  return String(val);
}
