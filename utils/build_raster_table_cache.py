"""Build unchanged modality tables using integer sorting for large raster cells.

The ordinary cache builder sorts structured (latitude, longitude) cell records.
Packing two int32 fields into one sortable int64 preserves exactly its cell
order and inverse indices while avoiding slow structured-record comparisons.
This optimization is confined to this cache-building process.
"""
from pathlib import Path
import runpy

import numpy as np

ORIGINAL_UNIQUE = np.unique
CELL_DTYPE = np.dtype([('lat','<i4'),('lon','<i4')])


def raster_unique(values, *args, **kwargs):
    if (isinstance(values,np.ndarray) and values.dtype == CELL_DTYPE and
            values.ndim == 1 and not args and kwargs == {'return_inverse':True}):
        packed = (values['lat'].astype(np.int64) << 32) + values['lon'].astype(np.int64) + 2**31
        unique, inverse = ORIGINAL_UNIQUE(packed,return_inverse=True)
        cells = np.empty(len(unique),dtype=CELL_DTYPE)
        cells['lat'] = unique >> 32
        cells['lon'] = (unique & (2**32-1)) - 2**31
        return cells,inverse
    return ORIGINAL_UNIQUE(values,*args,**kwargs)


if __name__ == '__main__':
    np.unique = raster_unique
    try:
        runpy.run_path(str(Path(__file__).with_name('build_table_cache.py')),run_name='__main__')
    finally:
        np.unique = ORIGINAL_UNIQUE
