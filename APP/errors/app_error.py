# Exception bawaan menerima *args; lazimnya satu pesan kesalahan yang bisa dibaca lewat str(error).
class AppError(Exception):  # Kelas induk untuk mengelompokkan kesalahan khusus aplikasi.
    """Base exception untuk aplikasi"""
    pass  # Tidak menambah perilaku; memakai konstruktor dan mekanisme Exception.

