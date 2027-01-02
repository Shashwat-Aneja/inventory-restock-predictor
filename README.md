# Inventory Restock Predictor AI

A machine learning tool that predicts when inventory levels will reach a restocking threshold using historical sales or usage data.  
This project demonstrates predictive analytics to support operational decision-making in business management.

---

## 📊 Features
- Predicts future inventory level using Linear Regression
- Flags restocking risk when the next-day forecast falls below the configured threshold
- Identifies low-inventory risk
- Reads data from CSV file

---

## 📉 Example CSV Format

```
day,stock_left
1,950
2,870
3,800
4,730
5,660
6,600
```

---

## 🚀 Usage

### 1. Clone Repo
```bash
git clone https://github.com/Shashwat-Aneja/inventory-restock-predictor
cd inventory-restock-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the script
```bash
python restock_predictor.py data.csv

# Override the default minimum safe stock level (500 units)
python restock_predictor.py data.csv --threshold 850
```

### 4. Run the test suite

Install the project dependencies above, then run:

```bash
python -m pytest -q
```

---

## 📁 Project Structure

```
inventory-restock-predictor/
├── restock_predictor.py
├── sample_inventory.csv
├── requirements.txt
├── README.md
└── tests/
    └── test_restock_predictor.py
```

---

## 📌 Future Enhancements
- Predict reorder point date
- Add seasonal trend logic
- Integration with XYLO inventory processing (future scope)

---

Developed by **Shashwat Aneja**


## Forecasting beyond the next day

By default, the predictor forecasts one day after the latest day in the CSV. Use `--days-ahead` to select a later forecast horizon while keeping the same fitted linear-regression model:

```bash
python restock_predictor.py sample_inventory.csv --days-ahead 7
```

The horizon must be a positive whole number. The default of `1` preserves the existing next-day output.


## Forecast bounds

Linear extrapolation can mathematically produce negative values even though physical inventory cannot be negative. The predictor floors the displayed forecast at `0.00`; restock-risk evaluation uses that bounded estimate.

Inventory regression uses day offsets relative to the first observation, avoiding large-intercept cancellation when valid day indexes are numerically large.

An estimated threshold crossing is at least one day when current stock is still above the threshold, even when floating-point tolerance places the positive crossing very close to zero.

`--json` prints only the structured forecast summary on success, including target day, stock risk and threshold-crossing estimate. Validation failures retain a nonzero exit status.

`--delimiter ";"`, `--delimiter tab` and `--delimiter "|"` support alternate input CSV separators, including quoted fields. Duplicate-header validation uses the selected separator. The default input and all CSV exports remain comma-separated.

`--lookback-points N` fits the most recent N distinct observed days after duplicate-day aggregation. The summary reports selected and available history counts. This is an observation window, not necessarily N consecutive calendar days; the default uses all history.

Seekable caller-owned text and UTF-8 binary CSV streams now receive the same duplicate-header checks as file paths, before pandas can rename ambiguous columns. Validation restores the starting position and leaves caller streams open; nonseekable stream objects are rejected explicitly.

Structured results and human reports include `historical_fit_mae` in stock units for the selected history window. It is explicitly an in-sample fit diagnostic, not an out-of-sample accuracy estimate or a guarantee of future inventory levels. Computation stays scaled to support large finite stock values.

CSV paths ending in `.gz`, `.bz2`, or `.xz` are supported without unpacking a separate file. Header validation reads the same compression format as pandas and still rejects duplicate columns, including BOM-prefixed quoted headers and alternate delimiters. Archive containers such as ZIP/TAR are outside this feature.

`--output forecast.json` atomically persists the complete structured inventory result. The output must differ from the source (including hard-link aliases). A failed write/replace preserves the previous report and cleans temporary files.

`--lead-time-days N` adds `reorder_before_delivery`, comparing projected days until the configured threshold with a non-negative supplier lead time. It is a trend-based planning flag; no order or hardware operation is performed. No declining crossing yields false; already-low stock has zero runway.

Corrupt compressed bodies, invalid DEFLATE blocks and header-parser limit failures use the normal validation-error path rather than escaping as EOFError, zlib.error or csv.Error. Header inspection restores caller stream position/ownership on these failures. No invalid input is exported.

### Optional raw CSV row budget

Use `--max-input-rows 100000` to reject an input file with more than that many data rows before modeling or export. The budget is per file, including comparison/training/scoring inputs, and applies before filtering or aggregation. The default remains unlimited. Values must be integers from 1 to 10,000,000. Only the budget plus one rows are loaded; oversized inputs fail rather than being silently truncated. This is a row limit, not a byte or field-size limit. Python callers can use `max_rows=`.

`--timeline-days 14` includes daily stock forecasts and risk statuses from one fitted trend (1..3660 days). Negative predictions clamp to zero. The main `--days-ahead` point forecast remains independent; timeline output is in the returned/JSON summary.

`--duplicate-days mean|last|error` controls repeated-day inventory observations. Default mean preserves equal day weighting; last uses the final source row per day before sorting; error rejects duplicates before fitting. Nondefault policy is recorded in JSON.

`--encoding utf-8|utf-8-sig|cp1252|latin-1` explicitly selects CSV input decoding, including compressed files and binary streams. Header validation and data parsing use the same encoding; comparison/training/scoring inputs share it. The default remains UTF-8, and export encoding is unchanged. Text streams are already decoded by their caller.

`--max-input-bytes N` snapshots each decompressed CSV input into a bounded byte buffer before parsing (1..64 MiB). Oversized input fails; gzip/bzip2/xz limits apply after decompression. Caller-owned seekable streams retain position and ownership. Text stream bytes use the selected encoding. This optional mode requires local regular files or seekable streams and composes with the raw row budget.

`--expect-input-sha256 HEX` requires the main CSV input to match a SHA-256 digest of its decompressed bytes, including any BOM, before header/data parsing. The verified byte snapshot is what gets parsed. It uses the explicit byte budget or a 64 MiB cap by default. For text streams, bytes use the selected encoding. This flag applies to the main/training file; comparison and separate scoring files are not implicitly required to have the same digest. Python readers accept `expected_sha256=` independently per file.

Embedded NUL characters in CSV headers are rejected explicitly before pandas parsing on every supported Python version. This prevents the C parser from truncating distinct source names into ambiguous generated columns. The policy applies equally to compressed paths and caller-owned streams; it does not claim to scan body fields for NULs.

`--skip-initial-space` explicitly ignores ASCII spaces immediately after delimiters, consistently in header validation and data parsing. Quoted field whitespace is preserved. Names that become duplicates are rejected. Defaults retain literal spaces; this does not strip trailing whitespace or arbitrary whitespace. The option applies to all inputs in the command.

Local CSV paths are opened once, checked as regular files on the opened descriptor and used for both header validation and parsing. Nonblocking open where available rejects FIFOs without a writer. Filename replacement after header inspection cannot switch the parsed inode. Caller-owned streams retain existing ownership semantics, and compressed paths remain supported. This prevents path replacement races; it does not freeze in-place writes to an already opened inode.

Repeat `--rename-column SupplierName=canonical_name` to adapt supplier schemas without editing source files. Mappings apply simultaneously after raw header validation and before business validation; missing sources and duplicate destinations fail. Identifier converters and per-column dtypes are redirected to the original source names before parsing, preserving literal IDs. Byte/digest admission still covers original input bytes. Comparison/scoring files use the same explicit mapping. Python callers accept `column_map={...}`.

`--safety-stock N` adds a finite non-negative planning buffer to the supplied restock threshold. Status, runway, timeline and lead-time comparisons use the same effective threshold. Nonzero buffers disclose base threshold and safety stock in JSON. This is a planning scenario; it does not place an order.

Input CSV dialects can use `--quotechar "'"` (single quote) or the default double quote; Python readers and processing APIs accept `quotechar`. Header validation, record-width checks and pandas share the selected dialect, including doubled quote escaping and quoted multiline fields. Every nonblank data record must match header width; missing fields and implicit-index shifts are rejected. Empty/whitespace-only source headers fail before generated pandas names. Existing row budgets also bound the structural scan; exports retain their existing dialect.

Local `.zip` CSV inputs now support exactly one non-directory member (optional directory entries are ignored), with no extraction. Header/record validation, byte limits and expected SHA-256 apply to the decompressed member. Empty/multi-file/encrypted archives fail explicitly; corrupt ZIP errors are controlled. Archive member names never become local output paths.

`--decimal ,` / `decimal=","` supports supplier numeric columns using comma decimals, commonly combined with `--delimiter ";"`. The default is a dot. Input bytes, column names and identifier converters remain literal; pandas performs numeric inference using the selected mark. Comparison/scoring files share the dialect. This does not parse thousands separators or rewrite output formatting.

`--strip-headers` / `strip_headers=True` trims surrounding supplier column-name whitespace before aliases, dtypes and identifier converters apply. Mapping source names refer to trimmed names. Collisions after trimming fail explicitly; default headers stay literal. Comparison/scoring inputs share the option. Raw byte/digest and structural checks still operate on the original input. Column mappings cannot introduce NUL characters.

Header trimming requires inspectable local file paths or seekable streams; URL inputs fail with a controlled error before pandas network I/O when this option is selected.

`--input-compression gzip|bz2|xz|none|infer` / `compression=...` overrides local file decompression when suffixes are absent or misleading. `infer` preserves existing behavior; `none` (or Python `None`) treats local bytes as plain CSV. Explicit decompression requires local paths; caller streams remain caller-owned and should already be decompressed. Byte/digest admission continues to cover decompressed input.

`--max-input-columns N` / `max_columns=N` admits raw headers with at most N columns (1..10000), before body scanning, aliases or pandas. Comparison/scoring inputs share the bound. URL inputs cannot provide this local admission check and fail explicitly. This is header-width admission after reading the header, not a byte/memory limit for the header itself; pair with byte budgets when needed.

UTF-16 supplier CSV inputs are supported through `--encoding utf-16` (BOM required for binary inputs), `utf-16-le` or `utf-16-be` (explicit byte order). Header validation, compressed local inputs and byte/SHA admission use the same selected encoding; outputs retain their existing encoding. Text-stream snapshots encode once with a single BOM.

`--expect-column NAME` (repeat in source order) / `expected_columns=[...]` requires the exact raw header names and order before body validation or model work. It catches missing, extra and reordered supplier columns. The check happens after BOM/dialect decoding and before header trimming, aliases or selected columns; names may contain delimiters when passed as a single argument. Main and comparison/scoring inputs share the contract. Local paths or seekable streams are required. This is an opt-in schema contract, not an input-memory limit.

`--input-compression zip` / `compression="zip"` reads extensionless or misleadingly named local ZIP supplier files. Exactly one non-directory member is required; no member is extracted to disk. Encrypted/unsupported/corrupt archives fail explicitly. Existing decompressed byte/digest and raw schema admission also apply.

`--max-header-chars N` / `max_header_chars=N` bounds decoded raw header characters, including any decoded BOM, line terminators and leading blank lines, before CSV field accumulation (1..16777216). Body characters do not count. Header reads use bounded blocks with at most one block of read-ahead; UTF-16 decoding can buffer additional bytes. This is not a total-memory cap; combine with decompressed byte budgets. Local paths/seekable streams are required.

`--keep-na-text` / `keep_na_text=True` disables pandas default missing-token conversion so literal `NA`, `N/A`, `NULL` and empty text survive ingestion. Numeric/domain validation still applies afterward; this does not make invalid numeric values valid. Existing missing-value inference remains the default. The option also reaches comparison/scoring inputs.

`--normalize-headers` / `normalize_headers=True` normalizes decoded column names to Unicode NFC after optional whitespace trimming and before aliases/dtypes. Canonically equivalent collisions fail before pandas; values and original byte digests are unchanged. Exact expected schemas still refer to raw decoded headers. Mapping source names refer to normalized names. Local paths or seekable streams are required; default spelling is preserved.

Repeat `--na-value TOKEN` / `na_values=[...]` to recognize supplier-specific missing tokens (1..100 strings, 1..256 characters each). By default these augment pandas missing markers; with `--keep-na-text`, only the requested tokens become missing. Existing converters and downstream domain validation still apply, so missing numeric values do not become valid amounts. Token lists are copied. Matching follows pandas NA semantics: numeric-looking tokens such as `0` also match equivalent numeric spellings such as `0.0`. Text markers are case-sensitive.

`--input-compression detect` / `compression="detect"` inspects the first six local file bytes for gzip, bzip2, XZ or ZIP signatures and otherwise treats input as plain CSV, independently of its filename. It rewinds the same opened regular-file descriptor before parsing and keeps decompressed byte/SHA/schema admission. It does not guess text encoding. Caller streams/URLs require the existing explicit policies.

--max-record-chars N / max_record_chars=N bounds each decoded raw data record (1..16777216), excluding its outside-quote CR/LF/CRLF terminator. Quotes, delimiters, whitespace and internal quoted newlines count. Header characters do not count. Oversized records fail during bounded-block admission before pandas/model work; caller streams rewind on failure. One block/decoder read-ahead remains; this is not a total-memory cap. Pair with byte/header budgets. Requires local paths or seekable streams.

--casefold-headers / casefold_headers=True opts into Unicode case folding after optional trimming and before optional NFC normalization and aliases/dtypes. Canonical-case collisions (including Straße/STRASSE) fail before pandas. Exact expected schemas and byte digests still use raw source data; mapping source names refer to transformed names. Values and default header spelling are unchanged. Requires local paths or seekable streams.

Repeat --input-column NAME / input_columns=[...] to materialize selected source columns after header trimming/casefold/NFC and before aliases. Names must be unique and present; output retains source order. Full raw header/record/row/byte/digest admission still runs, including unselected fields. Existing domain-required columns and ID checks still apply. Main and comparison/scoring inputs share projection; local paths or seekable streams are required. Default selection is unchanged.

Use --thousands CHAR / thousands=CHAR to parse grouped numeric supplier fields (comma, dot, ASCII space, or apostrophe); it must differ from decimal. CSV delimiters inside values still require quoting. Source schema/byte/record checks run first; IDs retain their existing converters. Defaults preserve unrecognized grouped values as text. Pandas numeric conversion remains responsible for types and downstream domain validation. No custom string replacement is performed.

--max-field-chars N / max_field_chars=N bounds each raw decoded data field (1..16777216), including quotes, doubled quotes, leading spaces and quoted newlines; outside-quote separators and record terminators do not count. Each field/record resets its own counter. Headers retain existing independent limits. Full-source checks include projected-out fields and run before pandas/model work in bounded blocks; one block of read-ahead remains. Local paths or seekable streams are required and caller streams rewind on failure. Defaults impose no new field cap.

ZIP CSV input rejects Unix symlink and special-file member types before opening them. Regular members and archives without stored Unix type metadata remain supported; DOS attributes are not interpreted as Unix modes. Exactly one nondirectory member is still required. The importer reads members in memory/streams and does not extract paths to disk.

--encoding detect / encoding="detect" inspects up to four decompressed bytes on the same opened descriptor: UTF-8 BOM selects UTF-8-sig, UTF-16 LE/BE BOM selects UTF-16, and no BOM defaults to UTF-8. It restores the inspected position and supports short binary reads. UTF-32 BOMs are rejected. This does not guess cp1252/Latin-1 or BOM-less UTF-16; select those encodings explicitly. Requires a local path or seekable binary stream; already-decoded text streams and URLs are rejected. Raw byte/digest budgets include the BOM and remain unchanged. Compression detection is a separate option.

--escapechar backslash / escapechar=chr(92) enables supplier backslash escapes in both headers and data. Escaped delimiters, quotes and physical newlines stay inside their field/record. Raw field/record budgets include escape syntax; dangling final escapes are rejected before pandas. The default has no escape character. Source schemas and aliases use decoded names.

--max-source-records N / max_records=N bounds all logical body records after the header, including blank records that pandas discards (1..10000000). CRLF is one terminator and quoted/escaped newlines stay inside a record. A nonempty unterminated tail counts once. This complements max_rows, which bounds nonblank data rows; it does not count the header or blank prefix before it. Requires a local path or seekable stream. Validation precedes pandas/model work and caller streams rewind on failure.

--require-record-terminator / require_record_terminator=True rejects any nonempty raw logical body record that reaches EOF without an outside-quote CR/LF/CRLF terminator, including whitespace-only tails. This supports feeds that promise complete terminated records; it is not proof that an entire transfer is complete. Header-only files have no body record to check. Defaults continue accepting unterminated CSV records. Requires a local path or seekable stream. Validation precedes pandas/model work and caller streams rewind on failure.

### Decoded input size

Use `max_decoded_chars` or `--max-decoded-chars` to cap text read by CSV validation after decompression and decoding. Includes the header, blank prefix and line endings as delivered by the decoder. This complements the byte limit. It does not bound decoder buffers or DataFrame memory. Disabled by default.

### Manifest reconciliation

Set `expected_records` or `--expected-records` to a nonnegative source record count to detect missing or extra records before pandas runs. Includes blank body records and unterminated tails, excludes the header and its blank prefix. Quoted newlines stay within their record. Omit to disable. Equal counts alone cannot verify content integrity.

### Multi-file ZIP inputs

Use `--zip-member reports/data.csv` or `zip_member="reports/data.csv"` to select one exact, case-sensitive entry in a local ZIP. No files are extracted. Missing, duplicate, directory and special-file selections fail. Existing byte limits and SHA-256 verification apply to the selected decompressed CSV. Without a selector the archive must still contain exactly one file.

### Required source columns

Use repeatable `--require-column` flags or `required_columns=["id", "amount"]` to require exact raw column names in any order, permitting extra columns. This check runs before data record validation, header transforms, projection and aliases. It does not select output columns. When combined with `expected_columns`, both conditions must hold. Requires a local path or seekable stream.

### Japanese Windows CSV exports

Use `--encoding cp932` or `encoding="cp932"` for Windows Japanese data. The reader decodes multibyte characters before interpreting delimiters. Byte limits and SHA-256 checks apply to decompressed encoded bytes. Detection remains BOM-based and does not guess CP932.

### Reject blank body records

Set `reject_blank_records=True` or pass `--reject-blank-records` to reject empty or space/tab-only logical body records, including a whitespace tail. Leading blank lines before the header remain allowed. Quoted empty fields, embedded line breaks and delimiter-only rows are data. The default still allows blank records. Requires a local path or seekable stream.

### One physical line per data record

For line-oriented feeds use `single_line_records=True` or `--single-line-records`. Quoted or escaped CR and LF inside data records fail before pandas runs. CR, LF and CRLF record separators are accepted. Header rules are unchanged. Multiline data remains supported by default. Requires a local path or seekable stream.

### Bare quotes in data fields

Use `--reject-bare-quotes` or `reject_bare_quotes=True` to reject an unescaped quote character inside an unquoted body field. Errors identify the logical record and field. Doubled quotes inside quoted fields and configured backslash escapes remain valid. Header handling and default permissive behavior are unchanged. Requires a local path or seekable stream.

### Allowed source columns

Use repeated `--allow-column` flags or `allowed_columns=["id", "amount", "memo"]` to permit any subset in any order. Combine with `required_columns` for mandatory fields. Extra raw headers fail before data validation, renaming or projection, even when excluded from the output. Omit to disable. Requires a local file or seekable stream.

### Partial feed detection

Use `--min-rows 10` (Python `min_rows=10`) to require at least ten loaded rows before domain filtering. Headers and skipped blank lines do not count. Pair with `--max-rows 10` for an exact batch size. Omit for no minimum.

### Duplicate feed checks

Use `--unique-by batch --unique-by item` (Python `unique_by=["batch", "item"]`) to require a unique pair on every parsed row before filtering. Use mapped names retained by projection. Missing and blank keys fail. Values compare after type inference, so numeric identifiers with leading zeros may coincide. Disabled by default.

Use `--text-column code` (Python `text_columns=["code"]`) to distinguish 001 from 1 during key checks. Repeat for multiple mapped columns. Missing-value rules still apply. Dedicated converters and explicit types cannot overlap these columns.

Use `--sorted-by batch --sorted-by sequence` (Python `sorted_by=["batch", "sequence"]`) to check nondecreasing order before filtering. Parsed numbers sort numerically and strings lexically. Equal keys pass. Missing or blank keys fail. Rows are never reordered.

Use `--nonblank-column region` (Python `nonblank_columns=["region"]`) to require populated fields before filtering. Repeat for more mapped names. Missing and whitespace-only values fail, while repeated values and numeric zero pass. The configured NA policy applies.

### Line-oriented headers

Use `--single-line-header` (Python `single_line_header=True`) to reject quoted or escaped newlines in the header. Leading blank lines and multiline data remain valid. Combine with `--single-line-records` to restrict both. The default permits multiline headers.

Use --encoding gb18030 (Python encoding="gb18030") for Chinese CSV exports. Byte limits and digest checks apply to the encoded bytes. Select this encoding explicitly because these files may have no signature.

Use --reject-controls (Python reject_controls=True) to reject C0 and C1 controls and DEL anywhere in a CSV, including quoted fields. Tabs, carriage returns and line feeds remain permitted. The default is unchanged.

Use --round-trip-floats (Python round_trip_floats). Ask the pandas C parser to round-trip floating-point values. This preserves exported binary64 precision, not arbitrary decimal precision. For identifiers or exact decimal strings use text columns instead.

Use --finite-column (Python finite_columns). Repeat for each mapped column that must contain real, finite numbers. Validation uses loaded values without changing column types. Blank, boolean, nonnumeric and infinite values fail.

Use --grouped-by (Python grouped_by). Repeat to form a composite key after column mapping. Each nonblank key must occupy one contiguous run. Groups may appear in any order. Memory scales with the number of distinct keys.

Use --iso-date (Python iso_dates). Repeat for mapped columns requiring a real Gregorian date in strict YYYY-MM-DD form. Values remain unchanged. Empty or missing fields fail.

Use --within-group-order (Python within_group_order). Combine with --grouped-by. Repeat for ascending composite sort fields within each group. Equal keys are allowed and the order resets between groups. Global --sorted-by checks still apply if supplied.

Use --offset-timestamp (Python offset_timestamps). Repeat for columns containing YYYY-MM-DDTHH:MM:SS, optional fractional seconds (1–6 digits), and Z or ±HH:MM. Local timestamps without offsets and invalid dates fail. Original strings are preserved.

Use --max-group-rows (Python max_group_rows). Use with --grouped-by to reject any contiguous batch exceeding this positive number of loaded rows. Composite keys reset the counter whenever the key changes. The overall row limit remains independent.
