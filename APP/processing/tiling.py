"""Pembagian tile 128×128 dan penyusunan kembali tanpa kehilangan tepi."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TileGrid:
    tiles: tuple[np.ndarray, ...]
    positions: tuple[tuple[int, int], ...]
    original_shape: tuple[int, int]
    tile_size: int


def split_tiles(image: np.ndarray, tile_size: int = 128) -> TileGrid:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Gambar harus RGB uint8 dengan tiga channel")
    height, width = image.shape[:2]
    if height == 0 or width == 0 or tile_size <= 0:
        raise ValueError("Ukuran gambar atau tile tidak valid")

    if (height, width) == (tile_size, tile_size):
        return TileGrid((image,), ((0, 0),), (height, width), tile_size)

    pad_h = (-height) % tile_size
    pad_w = (-width) % tile_size
    padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    positions = tuple(
        (y, x)
        for y in range(0, padded.shape[0], tile_size)
        for x in range(0, padded.shape[1], tile_size)
    )
    tiles = tuple(padded[y:y + tile_size, x:x + tile_size] for y, x in positions)
    return TileGrid(tiles, positions, (height, width), tile_size)


def join_tiles(maps: list[np.ndarray], grid: TileGrid) -> np.ndarray:
    if len(maps) != len(grid.tiles):
        raise ValueError("Jumlah prediksi tidak sesuai jumlah tile")
    height, width = grid.original_shape
    padded_height = ((height + grid.tile_size - 1) // grid.tile_size) * grid.tile_size
    padded_width = ((width + grid.tile_size - 1) // grid.tile_size) * grid.tile_size
    result = np.empty((padded_height, padded_width), dtype=np.uint8)
    for labels, (y, x) in zip(maps, grid.positions):
        if labels.shape != (grid.tile_size, grid.tile_size):
            raise ValueError("Ukuran prediksi tile tidak valid")
        result[y:y + grid.tile_size, x:x + grid.tile_size] = labels
    return result[:height, :width]
