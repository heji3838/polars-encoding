"""Read and write CSV files that are not UTF-8 with Polars."""

from polars_encoding._compressed import scan_csv_compressed, sink_csv_compressed
from polars_encoding._scan import scan_csv_encoding
from polars_encoding._sink import sink_csv_encoding

__all__ = [
    "scan_csv_compressed",
    "scan_csv_encoding",
    "sink_csv_compressed",
    "sink_csv_encoding",
]
