"""Error saat checkpoint model tidak dapat digunakan."""


class ModelLoadError(RuntimeError):  # Gunakan RuntimeError untuk kegagalan saat aplikasi sedang berjalan.
    """Checkpoint tidak tersedia atau tidak cocok dengan pipeline."""
