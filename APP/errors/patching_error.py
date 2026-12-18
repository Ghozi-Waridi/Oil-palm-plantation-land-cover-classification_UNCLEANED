from errors.app_error import AppError  # Ambil kelas dasar kesalahan aplikasi.


class PatchingError(AppError):  # Tandai masalah saat membagi atau menyusun patch gambar.
    """Exception untuk patching errors"""
    pass  # Pewarisan AppError sudah cukup; tidak ada logika tambahan.

