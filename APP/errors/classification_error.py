from errors.app_error import AppError  # Ambil kelas dasar kesalahan aplikasi.


class ClassificationError(AppError):  # Menandai kegagalan proses klasifikasi piksel.
    """Exception untuk classification errors"""
    pass  # Mewarisi perilaku Exception tanpa menambah implementasi.

