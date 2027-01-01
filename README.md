# polars-encoding

Read and write CSV files that are not UTF-8 with [Polars](https://pola.rs), lazily and in little memory.

日本語の説明は [README.ja.md](README.ja.md) にあります。

`pl.scan_csv` only reads UTF-8, and `sink_csv` only writes it. This package adds:

- `scan_csv_encoding`: like `pl.scan_csv`, for any text encoding known to Python
- `scan_csv_compressed`: the same, for compressed CSV files (zip, gzip, zlib and zstd)
- `sink_csv_encoding`: like `LazyFrame.sink_csv`, for any text encoding known to Python

## Installation

```bash
pip install git+https://github.com/heji3838/polars-encoding
```

Requires Python 3.10 and Polars 1.43.2 or later. Installing it this way also requires [Rust](https://rustup.rs).

## Usage

```python
import polars as pl
from polars_encoding import scan_csv_encoding, scan_csv_compressed, sink_csv_encoding

# Read. Glob patterns and lists also work.
lf = scan_csv_encoding("data_*.csv", encoding="cp932")

# Read compressed files, without extracting them first.
lf = scan_csv_compressed("data.csv.gz", encoding="cp932")
lf = scan_csv_compressed("data.zip", encoding="cp932")
lf = scan_csv_compressed("*.zip", member="*.csv", encoding="cp932")

# Write.
sink_csv_encoding(lf, "out.csv", encoding="cp932")
```

All other options are those of `pl.scan_csv` and `sink_csv`, with the same names and defaults:

```python
scan_csv_encoding(
    "data.csv",
    encoding="cp1252",
    separator=";",
    schema_overrides={"a": pl.String},
)
```

## Characters that do not fit

By default, bytes that cannot be decoded and characters that cannot be encoded are errors:

```text
data.csv, line 701: cannot decode byte 81 as cp932. Check the encoding, or use encoding="cp932-lossy" to replace such bytes.
```

Add `-lossy` to the encoding to replace them instead, with `U+FFFD` when reading and `?` when writing.

A wrong encoding does not always cause an error, so look at the first rows with `lf.head().collect()`.

## Good to know

- Files saved by Excel on Japanese Windows are `cp932`, not `shift_jis`.
- Types are inferred when the function is called, not on `collect`.
- Cloud storage is not supported, and neither are `extra_columns` and `missing_columns`.
- `sink_csv_encoding` replaces an existing file only after everything has been written. If it fails, the old file is left as it was.
- Polars itself reads gzip, zlib and zstd files if they are UTF-8. `scan_csv_compressed` leaves those to Polars, so they are just as fast.
- zstd requires Python 3.14 or later, except for reading UTF-8 files as above.
- Encrypted zip archives cannot be read.

## Performance

A query with a filter and a group-by on a file of 8 million rows (627 MB in cp932, 763 MB in UTF-8), and writing a file of 8 million rows (431 MB in cp932, 567 MB in UTF-8):

| | Time | Peak memory |
|---|---|---|
| `pl.scan_csv` (UTF-8 file) | 0.3 s | 1.0 GB |
| `pl.read_csv(encoding="cp932")` | 2.4 s | 2.0 GB |
| `scan_csv_encoding(encoding="cp932")` | 0.7 s | 0.37 GB |
| `sink_csv` (writing UTF-8) | 0.3 s | 0.25 GB |
| `write_csv()`, then encode as cp932 | 2.8 s | 1.4 GB |
| `sink_csv_encoding(encoding="cp932")` | 1.0 s | 0.26 GB |

If you read the same file many times, converting it to UTF-8 or Parquet once is faster.

## How it works

The file is read in pieces. Each piece is decoded, cut at a row boundary and passed to `pl.scan_csv`, so parsing and type inference are done by Polars itself. For most encodings, the text is converted in parallel by [`encoding_rs`](https://github.com/hsivonen/encoding_rs), so a few characters are treated differently from Python. Encodings that it does not have, or that cannot be converted in parts, such as `cp437`, `utf-16` and `iso2022_jp`, use Python's `codecs`, which is slower. It uses the [IO plugins](https://docs.pola.rs/user-guide/plugins/io_plugins/) of Polars, which are marked as unstable. The tests compare the results with those of `pl.scan_csv` and `sink_csv` on the same data in UTF-8.

## License

MIT
