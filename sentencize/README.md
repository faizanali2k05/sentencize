# sentencize

[![crates.io](https://img.shields.io/crates/v/sentencize.svg)](https://crates.io/crates/sentencize)
[![docs.rs](https://docs.rs/sentencize/badge.svg)](https://docs.rs/sentencize)
[![license](https://img.shields.io/crates/l/sentencize.svg)](#license)

Rule-based **sentence boundary detection** for English text — a pure-Rust,
zero-dependency answer to the segmentation step usually delegated to Python
(`nltk` / `pysbd`) in document, RAG and LLM-chunking pipelines.

- **Zero dependencies**, `#![forbid(unsafe_code)]`, builds on Rust 1.75+.
- **UTF-8-safe offsets**: map sentences back to their original byte positions.
  Only surrounding whitespace is omitted.
- **Lazy and allocation-light**: iterate borrowed `&str` slices or byte spans
  without building a list first.
- **Configurable**: custom abbreviations, optional lowercase and paragraph
  boundaries, plus common Unicode sentence punctuation.

## Installation

```sh
cargo add sentencize
```

Or in `Cargo.toml`:

```toml
[dependencies]
sentencize = "0.1.1"
```

## Quick start

```rust
let sentences = sentencize::split("Dr. Smith left at 3.5 p.m. sharp. He said \"Go.\"");

assert_eq!(sentences, [
    "Dr. Smith left at 3.5 p.m. sharp.",
    "He said \"Go.\"",
]);
```

## What it handles

Naive `text.split('.')` breaks on almost every real document. `sentencize`
applies rules for the classic pitfalls:

| Case | Input | Result |
|---|---|---|
| Abbreviations | `Dr. Smith met Mr. Jones. They talked.` | 2 sentences |
| Decimals & versions | `Pi is 3.14 roughly. Use version 1.2.3 now.` | 2 sentences |
| Initials | `J. R. R. Tolkien wrote it. I read it.` | 2 sentences |
| Ellipses | `Then we began... or tried to.` | 1 sentence |
| Multiple terminators | `Really?! Yes!!! Ok.` | 3 sentences |
| Quotes after a terminator | `He said "Stop." She refused.` | 2 sentences |

By default, a possible boundary requires end-of-input or whitespace followed
by a plausible opener (uppercase letter, digit, opening quote/bracket). Titles
and initials suppress single-period boundaries; contextual abbreviations such
as `etc.` and `p.m.` can end a sentence before a clear opener, such as `Then`
or `He`. Dotted tokens without spaces are not split internally.

## Byte spans

`spans` gives you `(start, end)` byte offsets instead of slices. They are
trimmed of surrounding whitespace and never overlap, so they are ideal for
annotating or highlighting the source document:

```rust
use sentencize::Segmenter;

let text = "  One.  Two!  ";
let seg = Segmenter::default();
let spans = seg.spans(text);

assert_eq!(spans.len(), 2);
assert_eq!(&text[spans[0].0..spans[0].1], "One.");
assert_eq!(&text[spans[1].0..spans[1].1], "Two!");
```

## Lazy iteration

Get the first sentence without scanning the rest of the document:

```rust
use sentencize::Segmenter;

let text = "First sentence. Second sentence.";
let seg = Segmenter::default();
assert_eq!(seg.sentences(text).next(), Some("First sentence."));
assert_eq!(seg.span_iter(text).next(), Some((0, 15)));
```

`span_iter` yields byte offsets without allocating a span vector. Iterators
snapshot the segmenter's configuration and borrow the text, not the segmenter.

## Optional boundary rules

```rust
use sentencize::{Segmenter, SegmenterOptions};

let seg = Segmenter::default().with_options(SegmenterOptions {
    lowercase_boundaries: true,
    paragraph_boundaries: true,
    unicode_boundaries: true,
});
assert_eq!(seg.sentences("first. second!").collect::<Vec<_>>(),
           ["first.", "second!"]);
assert_eq!(seg.sentences("こんにちは。次です！").collect::<Vec<_>>(),
           ["こんにちは。", "次です！"]);
assert_eq!(seg.sentences("عنوان\n\nاگلا پیراگراف۔").collect::<Vec<_>>(),
           ["عنوان", "اگلا پیراگراف۔"]);
```

All three options default to `false`. Unicode mode recognizes `。！？؟۔।॥`,
including without following whitespace; paragraph mode recognizes blank lines
and Unicode paragraph separators. Lowercase mode may split dialogue tags or
ellipses that are not actual sentence boundaries.

## Custom abbreviations

The built-in list covers common English titles, months, weekdays, units and
dotted forms (`e.g`, `i.e`, `u.s`, `ph.d`, `a.m` …). Extend it for your domain:

```rust
use sentencize::Segmenter;

let mut seg = Segmenter::default();
seg.add_abbreviation("blvd");

let sentences: Vec<&str> = seg.sentences("Turn at Sunset Blvd. Then stop.").collect();
assert_eq!(sentences, ["Turn at Sunset Blvd. Then stop."]);
```

Or replace the list entirely with [`Segmenter::new`](https://docs.rs/sentencize/latest/sentencize/struct.Segmenter.html#method.new).
Entries are normalized to lowercase, with surrounding whitespace and trailing
periods removed (`" BLVD. "` works). Explicit custom abbreviations always
suppress single-period boundaries, even when a contextual default would split.

## API

| Item | Purpose |
|---|---|
| `sentencize::split(text)` | One-shot split with the default English rules; returns `Vec<&str>`. |
| `Segmenter::default()` | Segmenter with the built-in abbreviation list. |
| `Segmenter::new(abbrs)` | Segmenter with a caller-supplied abbreviation list. |
| `Segmenter::add_abbreviation(a)` | Add one abbreviation to an existing segmenter. |
| `Segmenter::sentences(text)` | Lazy iterator of borrowed `&str` sentence slices. |
| `Segmenter::span_iter(text)` | Lazy iterator of `(start, end)` UTF-8 byte spans. |
| `Segmenter::with_options(opts)` | Configure optional boundary rules. |
| `Segmenter::options()` | Read current options. |
| `SegmenterOptions` | Lowercase, paragraph, and Unicode boundary settings. |
| `Segmenter::spans(text)` | `Vec<(usize, usize)>` byte spans into the original text. |

Default segmenters share a cached abbreviation set; custom changes are
copy-on-write. Reuse a segmenter when processing many documents with the same rules.

## Example

```sh
cargo run -p sentencize --example basic
```

## Tests and benchmark

```sh
cargo test -p sentencize --locked
cargo bench -p sentencize --bench segmentation --locked
```

The benchmark reports throughput for repeated English sentences and a long
dotted token. Results depend on your machine. Tests also check span invariants
across combinations of UTF-8 text and optional rules.

## Scope

`sentencize` targets English prose with rule-based heuristics. It is
deliberately not a statistical model: no training data, no dependencies, fully
deterministic output. It cannot disambiguate every abbreviation, quotation,
initial, or sentence ending. ASCII punctuation without separating whitespace
is intentionally conservative to avoid splitting decimals, URLs, and versions.
Unicode mode is punctuation-based, not full multilingual tokenization. The
built-in abbreviation list remains English.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this crate by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
