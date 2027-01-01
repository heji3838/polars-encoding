# polars-encoding

UTF-8 でない CSV を、[Polars](https://pola.rs) で遅延評価のまま、少ないメモリで読み書きする道具です。

[English](README.md)

`pl.scan_csv` が読めるのも、`sink_csv` が書けるのも UTF-8 だけです。このパッケージは次の関数を加えます。

- `scan_csv_encoding`：`pl.scan_csv` と同じ使い方で、cp932 など Python が扱える文字コードの CSV を読む
- `scan_csv_compressed`：圧縮した CSV（zip・gzip・zlib・zstd）を、先に展開せずに読む
- `sink_csv_encoding`：`LazyFrame.sink_csv` と同じ使い方で、cp932 などの CSV を書く

## インストール

```bash
pip install git+https://github.com/heji3838/polars-encoding
```

Python 3.10 以上、Polars 1.43.2 以上が必要です。

## 使い方

```python
import polars as pl
from polars_encoding import scan_csv_encoding, scan_csv_compressed, sink_csv_encoding

# 読む。"*.csv" のような書き方や、リストも渡せる
lf = scan_csv_encoding("data_*.csv", encoding="cp932")

# 圧縮した CSV を、先に展開せずに読む
lf = scan_csv_compressed("data.csv.gz", encoding="cp932")
lf = scan_csv_compressed("data.zip", encoding="cp932")
lf = scan_csv_compressed("*.zip", member="*.csv", encoding="cp932")

# 書く
sink_csv_encoding(lf, "out.csv", encoding="cp932")
```

ほかの引数は `pl.scan_csv`・`sink_csv` と同じで、名前も標準の値も変わりません。

```python
scan_csv_encoding(
    "data.csv",
    encoding="cp932",
    skip_rows=2,
    schema_overrides={"a": pl.String},  # 001 の先頭の 0 を残す
)
```

## 読めない文字・書けない文字

標準ではエラーになり、場所を示します。

```text
data.csv, line 701: cannot decode byte 81 as cp932. Check the encoding, or use encoding="cp932-lossy" to replace such bytes.
（701 行目に、cp932 で読めないバイト 81 がある。文字コードを確かめるか、置き換えるなら "cp932-lossy" を使う）
```

```text
line 4 of the output: cp932 has no character 'é' (U+00E9), found after 'x\ny\nz'. Use encoding="cp932-lossy" to replace such characters with "?".
（書き出す CSV の 4 行目に、cp932 にない文字 é がある。found after は直前の文字で、\n は改行）
```

`encoding="cp932-lossy"` のように `-lossy` を付けると、読むときは `U+FFFD`（�）、書くときは `?` に置き換えます。

文字コードを間違えても、エラーにならずに文字化けすることがあります。最初に `lf.head().collect()` で中身を確かめてください。

## 知っておくとよいこと

- 日本語の Windows の Excel で保存した CSV は、`shift_jis` ではなく `cp932` です。`shift_jis` では「①」や「髙」がエラーになります。
- cp932 で書くと、「〜」（U+301C）は「～」（U+FF5E）になります。見た目は似ていますが、読み戻しても元の文字と一致しません。
- 列の型は、`collect` のときではなく、関数を呼んだときに推定します。
- クラウド上のファイルと、引数 `extra_columns`・`missing_columns` には対応していません。
- `sink_csv_encoding` は、最後まで書けたときだけ、同じ名前の元のファイルと入れ替えます。失敗しても元のファイルは残ります。
- UTF-8 の gzip・zlib・zstd は、Polars 本体でも読めます。`scan_csv_compressed` はこれらを本体に任せるので、速さは本体と同じです。
- zstd には Python 3.14 以上が必要です（上の、本体に任せて読む場合を除く）。
- パスワード付きの zip は読めません。

## 速さとメモリ

cp932 の 564MB のファイルの絞り込みと集計、415MB のファイルの書き出しで測りました。

| | 時間 | メモリの最大 |
|---|---|---|
| `pl.read_csv(encoding="cp932")` | 2.3 秒 | 1.9GB |
| `scan_csv_encoding` | 3.1 秒 | 0.55GB |
| `write_csv()` の結果を変換して書く | 2.7 秒 | 1.4GB |
| `sink_csv_encoding` | 1.6 秒 | 0.26GB |

同じファイルを何度も読むなら、一度 UTF-8 か Parquet に変換しておく方が速くなります。

## しくみ

ファイルを少しずつ読んで文字コードを直し、行の切れ目で区切って `pl.scan_csv` に渡します。CSV の解釈と型の推定は Polars が行います。Polars の [IO プラグイン](https://docs.pola.rs/user-guide/plugins/io_plugins/)を使っていますが、この機能は「不安定」（変わる可能性がある）とされています。テストでは、同じデータを UTF-8 にして `pl.scan_csv`・`sink_csv` で処理した結果と比べています。

## ライセンス

MIT
