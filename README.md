# polars-encoding

A [Polars](https://pola.rs) plugin that lazily reads CSV files that are not UTF-8.

- `scan_csv_encoding`: reads CSV files in any text encoding known to Python, with the same usage as `pl.scan_csv`
- `sink_csv_encoding`: writes CSV files, with the same usage as `LazyFrame.sink_csv`
- `scan_csv_compressed`: lazily reads compressed CSV files (zip, gzip, zlib and zstd), extracting them piece by piece
- `sink_csv_compressed`: writes compressed CSV files (zip, gzip and zstd)

## Installation

```bash
pip install git+https://github.com/heji3838/polars-encoding
```

Requires Python 3.10 or later and Polars 1.43.2 or later. Installing it this way also requires [Rust](https://rustup.rs).

## Usage

```python
import polars as pl
from polars_encoding import (
    scan_csv_compressed,
    scan_csv_encoding,
    sink_csv_compressed,
    sink_csv_encoding,
)

# Glob patterns and lists also work
lf = scan_csv_encoding("data_*.csv", encoding="cp932")
lf = scan_csv_encoding(["data_01.csv", "data_02.csv"], encoding="cp932")

# Read compressed files
lf = scan_csv_compressed("data.csv.gz", encoding="cp932")
lf = scan_csv_compressed("data.zip", encoding="cp932")
lf = scan_csv_compressed("*.zip", member="*.csv", encoding="cp932")

# Write
sink_csv_encoding(lf, "out.csv", encoding="cp932")
sink_csv_compressed(lf, "out.zip", encoding="cp932")
sink_csv_compressed(lf, "out.zip", member="data.csv", encoding="cp932")
```

## Behavior

- Text is converted with `encoding_rs`, on several threads.
- Encodings that `encoding_rs` does not support, such as `cp437`, `utf-16` and `iso2022_jp`, fall back to Python's built-in `codecs`. It runs on a single thread, so it becomes the bottleneck.
- Add `-lossy` to the encoding, as in `encoding="cp932-lossy"`, to replace characters that cannot be converted: with `U+FFFD` (�) when reading and `?` when writing.
- Column types are inferred when the function is called, not on `collect`.
- Files in cloud storage and the parameters `extra_columns` and `missing_columns` are not supported.
- `sink_csv_encoding` and `sink_csv_compressed` replace an existing file only after everything has been written. If it fails, the old file is kept.
- zstd requires Python 3.14 or later.
- Password-protected zip files are not supported.

## Performance

|                                       | Time  | Memory  |
| ------------------------------------- | ----- | ------- |
| `pl.scan_csv` (UTF-8)                 | 0.3 s | 1.0 GB  |
| `pl.read_csv(encoding="cp932")`       | 2.4 s | 2.0 GB  |
| `scan_csv_encoding(encoding="cp932")` | 0.7 s | 0.37 GB |
| `sink_csv` (UTF-8)                    | 0.3 s | 0.25 GB |
| `write_csv()`, then convert to cp932  | 2.8 s | 1.4 GB  |
| `sink_csv_encoding(encoding="cp932")` | 1.0 s | 0.26 GB |

|                                                | Time  | Memory  |
| ---------------------------------------------- | ----- | ------- |
| `pl.scan_csv` (UTF-8, gzip)                    | 0.5 s | 0.35 GB |
| Extract the zip, then `pl.scan_csv` (UTF-8)    | 1.6 s | 0.97 GB |
| `scan_csv_compressed(encoding="cp932")` (zip)  | 0.7 s | 0.40 GB |
| `scan_csv_compressed(encoding="cp932")` (gzip) | 0.8 s | 0.41 GB |
| `sink_csv(compression="gzip")` (UTF-8)         | 1.8 s | 0.26 GB |
| `sink_csv`, then zip the file (UTF-8)          | 3.0 s | 0.26 GB |
| `sink_csv_compressed(encoding="cp932")` (zip)  | 1.5 s | 0.26 GB |
| `sink_csv_compressed(encoding="cp932")` (gzip) | 1.5 s | 0.27 GB |

## License

Licensed under the MIT License
