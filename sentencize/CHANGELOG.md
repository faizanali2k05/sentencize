# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-27

### Added

- Lazy `SpanIter` and `Segmenter::span_iter()` for UTF-8 byte offsets.
- `SegmenterOptions` with opt-in lowercase, paragraph and Unicode punctuation boundaries.
- Regression tests and a dependency-free throughput benchmark.
- CI on Rust 1.75 and stable.

### Changed

- `sentences()` scans lazily without precomputing a span vector.
- Default segmenters share the abbreviation set with copy-on-write customization.
- Custom abbreviation entries accept uppercase, trailing periods and surrounding whitespace.
- Selected English abbreviations can end sentences before clear sentence starters.
- Avoid repeated backward scans of long dotted tokens; preserve Unicode character boundaries.
- Handle mixed ellipses and punctuation runs and additional closing brackets.

The existing public functions remain available. Default sentence heuristics have
been refined; some previously merged sentences may now be split.

## [0.1.0] - 2026-08-15

Initial release.

### Added

- `Segmenter` — configurable rule-based sentence segmenter.
  - `Segmenter::default()` with a built-in English abbreviation list.
  - `Segmenter::new()` to supply a custom abbreviation list.
  - `Segmenter::add_abbreviation()` to extend an existing segmenter.
  - `Segmenter::sentences()` returning borrowed `&str` slices.
  - `Segmenter::spans()` returning whitespace-trimmed byte spans.
- `split()` convenience function using the default English rules.
- Boundary rules for abbreviations, decimals and dotted versions, single
  initials, ASCII and Unicode ellipses, runs of terminators (`?!`, `!!!`), and
  closing quotes/brackets following a terminator.

[0.1.1]: https://github.com/faizanali2k05/sentencize/compare/v0.1.0...main
[0.1.0]: https://github.com/faizanali2k05/sentencize/releases/tag/v0.1.0
