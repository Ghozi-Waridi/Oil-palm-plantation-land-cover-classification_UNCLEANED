from errors.app_error import AppError  # Ambil kelas dasar kesalahan aplikasi.


class FeatureExtractionError(AppError):  # Menandai kegagalan ekstraksi fitur gambar.
    """Exception untuk feature extraction errors"""
    pass  # Mewarisi perilaku Exception tanpa menambah implementasi.

