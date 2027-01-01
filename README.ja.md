# polars-encoding

UTF-8 以外の CSV を遅延読み込みする [Polars](https://pola.rs)  plugin です。

- `scan_csv_encoding`：`pl.scan_csv` と同じ使い方で、Python が扱える文字コードの CSV を読み込む
- `sink_csv_encoding`：`LazyFrame.sink_csv` と同じ使い方で CSV に書き込む
- `scan_csv_compressed`：圧縮された CSV（zip・gzip・zlib・zstd）を、部分的に展開しながら遅延読み込みする
- `sink_csv_compressed`：圧縮された CSV（zip・gzip・zstd）に書き込む

## インストール

```bash
pip install git+https://github.com/heji3838/polars-encoding
```

Python 3.10 以上、Polars 1.43.2 以上が必要です。上の方法でインストールするには [Rust](https://rustup.rs) も必要です。

## 使い方

```python
import polars as pl
from polars_encoding import (
    scan_csv_compressed,
    scan_csv_encoding,
    sink_csv_compressed,
    sink_csv_encoding,
)

# ワイルドカードやリストも使用できます
lf = scan_csv_encoding("data_*.csv", encoding="cp932")
lf = scan_csv_encoding(["data_01.csv", "data_02.csv"], encoding="cp932")

# 圧縮ファイルの読み込み
lf = scan_csv_compressed("data.csv.gz", encoding="cp932")
lf = scan_csv_compressed("data.zip", encoding="cp932")
lf = scan_csv_compressed("*.zip", member="*.csv", encoding="cp932")

# 書き込み
sink_csv_encoding(lf, "out.csv", encoding="cp932")
sink_csv_compressed(lf, "out.zip", encoding="cp932")
sink_csv_compressed(lf, "out.zip", member="data.csv", encoding="cp932")
```


## 挙動

- 文字コードの読み書きには `encoding_rs` を使用しています。マルチスレッドで動作します。
- `encoding_rs` が対応していない文字コード（`cp437`・`utf-16`・`iso2022_jp` など）は Python 標準の `codecs` にフォールバックします。`codecs` はシングルスレッドで動作するため律速になります。
- `encoding="cp932-lossy"` のように `-lossy` を付けると、読めない文字を読むときは `U+FFFD`（�）、書くときは `?` に置き換えます。
- 列の型は、`collect` のときではなく、関数を呼んだときに推定します。
- クラウド上のファイルと、引数 `extra_columns`、`missing_columns` には対応していません。
-  `sink_csv_encoding` と `sink_csv_compressed` は、最後まで書き込みに成功したときだけ、同じ名前の元のファイルと入れ替えます。失敗すれば元のファイルは残ります。
- zstd には Python 3.14 以上が必要です。
- パスワード付きの zip には対応していません。


## パフォーマンス


|                                         | 時間   | メモリ |
| --------------------------------------- | ------ | ------ |
| `pl.scan_csv`（UTF-8）                  | 0.3 秒 | 1.0GB  |
| `pl.read_csv(encoding="cp932")`         | 2.4 秒 | 2.0GB  |
| `scan_csv_encoding(encoding="cp932")`   | 0.7 秒 | 0.37GB |
| `sink_csv`（UTF-8）                     | 0.3 秒 | 0.25GB |
| `write_csv()` の結果を cp932 に変換する | 2.8 秒 | 1.4GB  |
| `sink_csv_encoding(encoding="cp932")`   | 1.0 秒 | 0.26GB |


|                                                 | 時間   | メモリ |
| ----------------------------------------------- | ------ | ------ |
| `pl.scan_csv`（UTF-8、gzip）                    | 0.5 秒 | 0.35GB |
| zip を展開して `pl.scan_csv`（UTF-8）           | 1.6 秒 | 0.97GB |
| `scan_csv_compressed(encoding="cp932")`（zip）  | 0.7 秒 | 0.40GB |
| `scan_csv_compressed(encoding="cp932")`（gzip） | 0.8 秒 | 0.41GB |
| `sink_csv(compression="gzip")`（UTF-8）         | 1.8 秒 | 0.26GB |
| `sink_csv` の結果を zip にする（UTF-8）         | 3.0 秒 | 0.26GB |
| `sink_csv_compressed(encoding="cp932")`（zip）  | 1.5 秒 | 0.26GB |
| `sink_csv_compressed(encoding="cp932")`（gzip） | 1.5 秒 | 0.27GB |


## ライセンス

Licensed under the MIT License
