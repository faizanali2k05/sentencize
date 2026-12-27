//! # sentencize
//!
//! Rule-based sentence boundary detection for English text — a pure-Rust,
//! zero-dependency answer to the segmentation step usually delegated to
//! Python (nltk / pysbd) in document, RAG and LLM-chunking pipelines.
//!
//! Handles the classic pitfalls of naive `split('.')`:
//! - abbreviations (`Dr.`, `e.g.`, `U.S.`), with a customizable list
//! - decimal numbers (`3.14`) and version-like tokens (`v1.2.3`)
//! - ellipses (`...` / `…`)
//! - closing quotes and brackets after terminators (`He said "Go."`)
//! - initials (`J. R. R. Tolkien`)
//!
//! The splitter returns byte spans into the original text, omitting only
//! surrounding whitespace. Iterators scan lazily without copying sentence text.
//!
//! # Quick start
//!
//! [`split`] applies the built-in English rules in one call and borrows from
//! the input:
//!
//! ```
//! let sentences = sentencize::split("Hello world. How are you? I am fine!");
//! assert_eq!(sentences, ["Hello world.", "How are you?", "I am fine!"]);
//! ```
//!
//! # Reusing a segmenter
//!
//! [`Segmenter`] holds the abbreviation set, so build it once and reuse it
//! across documents rather than calling [`split`] in a hot loop:
//!
//! ```
//! use sentencize::Segmenter;
//!
//! let seg = Segmenter::default();
//! let text = "Dr. Smith arrived at 3.5 p.m. sharp. He said \"Sit down.\" Then we began... or tried to.";
//! let sentences: Vec<&str> = seg.sentences(text).collect();
//! assert_eq!(sentences, [
//!     "Dr. Smith arrived at 3.5 p.m. sharp.",
//!     "He said \"Sit down.\"",
//!     "Then we began... or tried to.",
//! ]);
//! ```
//!
//! # Byte spans
//!
//! [`Segmenter::spans`] returns whitespace-trimmed, non-overlapping `(start,
//! end)` offsets, which map each sentence back to its exact position in the
//! source document:
//!
//! ```
//! use sentencize::Segmenter;
//!
//! let text = "  One.  Two!  ";
//! let spans = Segmenter::default().spans(text);
//! assert_eq!(&text[spans[0].0..spans[0].1], "One.");
//! assert_eq!(&text[spans[1].0..spans[1].1], "Two!");
//! ```
//!
//! # Custom abbreviations
//!
//! Extend the built-in list with [`Segmenter::add_abbreviation`], or replace it
//! wholesale with [`Segmenter::new`]. Entries are normalized to lowercase, with surrounding whitespace and
//! trailing periods removed:
//!
//! ```
//! use sentencize::Segmenter;
//!
//! let mut seg = Segmenter::default();
//! seg.add_abbreviation("blvd");
//! let sentences: Vec<&str> = seg.sentences("Turn at Sunset Blvd. Then stop.").collect();
//! assert_eq!(sentences, ["Turn at Sunset Blvd. Then stop."]);
//! ```
//!
//! # Scope
//!
//! These are deterministic heuristics tuned for English prose — no model, no
//! training data, no dependencies. Other Latin-script languages generally work,
//! but the default abbreviation list is English. Optional lowercase, paragraph,
//! and Unicode punctuation rules are available through [`SegmenterOptions`].
//! Sentence detection remains heuristic, especially around ambiguous abbreviations.

#![deny(missing_docs)]
#![forbid(unsafe_code)]

use std::{
    borrow::Cow,
    collections::HashSet,
    iter::FusedIterator,
    sync::{Arc, OnceLock},
};

/// Common English abbreviations that normally cannot end a sentence.
const DEFAULT_ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "rev", "hon", "gen", "col", "sgt", "capt",
    "lt", "gov", "sen", "rep", "pres", "supt", "det", "vs", "e.g", "i.e", "cf", "al", "dept",
    "univ", "assn", "bros", "no", "vol", "pp", "fig", "figs", "approx", "est", "min", "max",
    "misc", "avg", "dist", "ed", "eds", "trans", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "sept", "oct", "nov", "dec", "mon", "tue", "wed", "thu", "fri", "sat", "sun",
];

// These abbreviations can occur at the end of a sentence. Use a conservative
// list of sentence-starting words instead of splitting before every capital.
const CONTEXTUAL_ABBREVIATIONS: &[&str] = &[
    "etc", "inc", "ltd", "co", "corp", "a.m", "p.m", "u.s", "u.k", "u.n", "ph.d", "b.a", "m.a",
    "d.c",
];

const SENTENCE_STARTERS: &[&str] = &[
    "I",
    "He",
    "She",
    "We",
    "They",
    "It",
    "You",
    "This",
    "That",
    "These",
    "Those",
    "Then",
    "However",
    "Meanwhile",
    "Next",
    "Finally",
    "Afterward",
    "Therefore",
    "But",
    "The",
    "A",
    "An",
];

/// Optional boundary rules. All options are disabled by default.
///
/// The English default is conservative about lowercase sentence openers and
/// unpunctuated paragraph breaks. Options are independent and can be combined.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SegmenterOptions {
    /// Allow lowercase alphabetic openers after punctuation and whitespace.
    ///
    /// This can also split dialogue tags and mid-sentence ellipses.
    pub lowercase_boundaries: bool,
    /// Treat blank lines and Unicode paragraph separators as sentence boundaries,
    /// even when the preceding paragraph has no terminal punctuation.
    pub paragraph_boundaries: bool,
    /// Recognize common Japanese, Chinese, Arabic, Urdu and Indic terminators
    /// (。！？؟۔।॥), including when no following whitespace is present.
    ///
    /// This is punctuation-based support, not language-specific NLP.
    pub unicode_boundaries: bool,
}

/// A configurable, reusable sentence segmenter.
///
/// The default English abbreviation set is shared between instances. Clones
/// share the set until modified, and existing iterators retain their rules.
#[derive(Clone, Debug)]
pub struct Segmenter {
    abbreviations: Arc<HashSet<String>>,
    contextual_defaults: bool,
    options: SegmenterOptions,
}

impl Default for Segmenter {
    fn default() -> Self {
        static ABBREVIATIONS: OnceLock<Arc<HashSet<String>>> = OnceLock::new();
        Self {
            abbreviations: Arc::clone(ABBREVIATIONS.get_or_init(|| {
                Arc::new(
                    DEFAULT_ABBREVIATIONS
                        .iter()
                        .map(|s| (*s).to_owned())
                        .collect(),
                )
            })),
            contextual_defaults: true,
            options: SegmenterOptions::default(),
        }
    }
}

impl Segmenter {
    /// Creates a segmenter with a caller-supplied abbreviation list instead
    /// of the built-in English list. Abbreviations are case-insensitive and
    /// may include trailing periods or surrounding whitespace.
    ///
    /// Custom abbreviations always suppress single-period boundaries.
    #[must_use]
    pub fn new<I, S>(abbreviations: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            abbreviations: Arc::new(
                abbreviations
                    .into_iter()
                    .map(|s| normalize_abbreviation(&s.into()))
                    .filter(|s| !s.is_empty())
                    .collect(),
            ),
            contextual_defaults: false,
            options: SegmenterOptions::default(),
        }
    }

    /// Adds a case-insensitive abbreviation, ignoring surrounding whitespace
    /// and trailing periods. Empty entries are ignored.
    ///
    /// Explicitly adding an abbreviation overrides any contextual default rule.
    pub fn add_abbreviation(&mut self, abbr: impl Into<String>) -> &mut Self {
        let abbr = normalize_abbreviation(&abbr.into());
        if !abbr.is_empty() {
            Arc::make_mut(&mut self.abbreviations).insert(abbr);
        }
        self
    }

    /// Returns a segmenter configured with the supplied boundary options.
    #[must_use]
    pub fn with_options(mut self, options: SegmenterOptions) -> Self {
        self.options = options;
        self
    }

    /// Returns the current boundary options.
    #[must_use]
    pub fn options(&self) -> SegmenterOptions {
        self.options
    }

    /// Lazily iterates over the whitespace-trimmed byte spans of sentences.
    ///
    /// The iterator borrows only the text and snapshots the segmenter's rules.
    /// Every span is nonempty, nonoverlapping, and on UTF-8 character boundaries.
    #[must_use]
    pub fn span_iter<'a>(&self, text: &'a str) -> SpanIter<'a> {
        SpanIter {
            segmenter: self.clone(),
            text,
            cursor: 0,
        }
    }

    /// Collects the byte spans `(start, end)` of each sentence in `text`.
    /// Spans are trimmed of surrounding whitespace and never overlap.
    #[must_use]
    pub fn spans(&self, text: &str) -> Vec<(usize, usize)> {
        self.span_iter(text).collect()
    }

    /// Lazily iterates over sentences as borrowed `&str` slices of `text`.
    ///
    /// No span vector is created; callers can stop after the first sentence.
    pub fn sentences<'a>(&self, text: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.span_iter(text).map(move |(s, e)| &text[s..e])
    }

    // Called only after finding a plausible boundary, never for periods
    // inside a token. This avoids repeated backward scans of dotted tokens.
    fn period_can_end(&self, text: &str, pos: usize, next_text: &str) -> bool {
        let token = text[..pos]
            .rsplit(|c: char| c.is_whitespace() || "\"'([{“‘«,:;—–".contains(c))
            .next()
            .unwrap_or("");
        if token.is_empty() {
            return false;
        }

        let mut chars = token.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            if c.is_uppercase() {
                return false;
            }
        }

        let normalized: Cow<'_, str> =
            if token.is_ascii() && !token.bytes().any(|b| b.is_ascii_uppercase()) {
                Cow::Borrowed(token)
            } else {
                Cow::Owned(token.to_lowercase())
            };

        if self.abbreviations.contains(normalized.as_ref()) {
            return false;
        }
        if self.contextual_defaults && CONTEXTUAL_ABBREVIATIONS.contains(&normalized.as_ref()) {
            let next_word = next_text
                .split(|c: char| !c.is_alphabetic())
                .next()
                .unwrap_or("");
            return SENTENCE_STARTERS.contains(&next_word);
        }
        true
    }
}

/// A lazy iterator over sentence byte spans, created by [`Segmenter::span_iter`].
///
/// Each item is a pair of exclusive-end byte offsets into the input text.
/// The iterator can be cloned, and is fused after reaching the end of input.
#[derive(Clone, Debug)]
pub struct SpanIter<'a> {
    segmenter: Segmenter,
    text: &'a str,
    cursor: usize,
}

impl Iterator for SpanIter<'_> {
    type Item = (usize, usize);

    fn next(&mut self) -> Option<Self::Item> {
        let text = self.text;
        let options = self.segmenter.options;
        let (start, _) = scan_whitespace(text, self.cursor);
        self.cursor = start;
        if start == text.len() {
            return None;
        }

        let mut i = start;
        while let Some(c) = text[i..].chars().next() {
            if c.is_whitespace() {
                let (next, paragraph) = scan_whitespace(text, i);
                if options.paragraph_boundaries && paragraph {
                    self.cursor = next;
                    return Some((start, i));
                }
                i = next;
                continue;
            }
            if !is_terminator(c, options) {
                i += c.len_utf8();
                continue;
            }

            let mut end = i + c.len_utf8();
            let mut strong_unicode = options.unicode_boundaries && is_unicode_terminator(c);
            while let Some(next) = text[end..].chars().next() {
                if !is_terminator(next, options) {
                    break;
                }
                strong_unicode |= options.unicode_boundaries && is_unicode_terminator(next);
                end += next.len_utf8();
            }
            let single_period = c == '.' && end == i + 1;

            while let Some(next) = text[end..].chars().next() {
                if !is_closer(next) {
                    break;
                }
                end += next.len_utf8();
            }

            let (next, paragraph) = scan_whitespace(text, end);
            let boundary = next == text.len()
                || (options.paragraph_boundaries && paragraph)
                || strong_unicode
                || (next > end
                    && text[next..]
                        .chars()
                        .next()
                        .is_some_and(|ch| is_opener(ch, options))
                    && (!single_period || self.segmenter.period_can_end(text, i, &text[next..])));

            if boundary {
                self.cursor = next;
                return Some((start, end));
            }
            i = next;
        }

        self.cursor = text.len();
        Some((start, start + text[start..].trim_end().len()))
    }
}

impl FusedIterator for SpanIter<'_> {}

fn normalize_abbreviation(value: &str) -> String {
    value.trim().trim_end_matches('.').to_lowercase()
}

fn is_unicode_terminator(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '؟' | '۔' | '।' | '॥')
}

fn is_terminator(c: char, options: SegmenterOptions) -> bool {
    matches!(c, '.' | '!' | '?' | '…') || (options.unicode_boundaries && is_unicode_terminator(c))
}

fn is_closer(c: char) -> bool {
    "\"')]}”’»」』】）〕〉》〗〙〛".contains(c)
}

fn is_opener(c: char, options: SegmenterOptions) -> bool {
    c.is_uppercase()
        || c.is_ascii_digit()
        || "\"'([{“‘«「『【（".contains(c)
        || (options.lowercase_boundaries && c.is_alphabetic())
}

// Consume whitespace once; CRLF counts as a single line break.
fn scan_whitespace(text: &str, mut i: usize) -> (usize, bool) {
    let mut line_breaks = 0u8;
    let mut prev_cr = false;
    while let Some(c) = text[i..].chars().next() {
        if !c.is_whitespace() {
            break;
        }
        match c {
            '\r' | '\u{2028}' => line_breaks = line_breaks.saturating_add(1),
            '\n' if !prev_cr => line_breaks = line_breaks.saturating_add(1),
            '\u{2029}' => line_breaks = line_breaks.saturating_add(2),
            _ => {}
        }
        prev_cr = c == '\r';
        i += c.len_utf8();
    }
    (i, line_breaks >= 2)
}

/// Convenience: split with the default English segmenter.
#[must_use]
pub fn split(text: &str) -> Vec<&str> {
    Segmenter::default().sentences(text).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_split() {
        assert_eq!(
            split("Hello world. How are you? I am fine!"),
            ["Hello world.", "How are you?", "I am fine!"]
        );
    }

    #[test]
    fn abbreviations_do_not_split() {
        assert_eq!(
            split("Dr. Smith met Mr. Jones. They talked."),
            ["Dr. Smith met Mr. Jones.", "They talked."]
        );
        assert_eq!(
            split("Fruits, e.g. apples, are good. Yes."),
            ["Fruits, e.g. apples, are good.", "Yes."]
        );
    }

    #[test]
    fn decimals_and_versions() {
        assert_eq!(
            split("Pi is 3.14 roughly. Use version 1.2.3 now."),
            ["Pi is 3.14 roughly.", "Use version 1.2.3 now."]
        );
    }

    #[test]
    fn initials() {
        assert_eq!(
            split("J. R. R. Tolkien wrote it. I read it."),
            ["J. R. R. Tolkien wrote it.", "I read it."]
        );
    }

    #[test]
    fn ellipsis() {
        // Ellipsis followed by an uppercase opener is a boundary (matches
        // pysbd's golden rules); followed by lowercase it is not.
        assert_eq!(
            split("Well... I guess so. Then we left..."),
            ["Well...", "I guess so.", "Then we left..."]
        );
        assert_eq!(
            split("Then we began... or tried to."),
            ["Then we began... or tried to."]
        );
        assert_eq!(split("Wait\u{2026} What?"), ["Wait\u{2026}", "What?"]);
    }

    #[test]
    fn quotes_after_terminator() {
        assert_eq!(
            split("He said \"Stop.\" She refused."),
            ["He said \"Stop.\"", "She refused."]
        );
    }

    #[test]
    fn multiple_terminators() {
        assert_eq!(split("Really?! Yes!!! Ok."), ["Really?!", "Yes!!!", "Ok."]);
    }

    #[test]
    fn spans_index_into_original() {
        let text = "  One.  Two!  ";
        let seg = Segmenter::default();
        let spans = seg.spans(text);
        assert_eq!(spans.len(), 2);
        assert_eq!(&text[spans[0].0..spans[0].1], "One.");
        assert_eq!(&text[spans[1].0..spans[1].1], "Two!");
    }

    #[test]
    fn no_terminator_yields_whole_text() {
        assert_eq!(split("no punctuation here"), ["no punctuation here"]);
        assert!(split("   ").is_empty());
        assert!(split("").is_empty());
    }

    #[test]
    fn custom_abbreviation() {
        let mut seg = Segmenter::default();
        seg.add_abbreviation("blvd");
        let s: Vec<&str> = seg.sentences("Turn at Sunset Blvd. Then stop.").collect();
        assert_eq!(s, ["Turn at Sunset Blvd. Then stop."]);
        // Default segmenter (without it) splits:
        assert_eq!(
            split("Turn at Sunset Blvd. Then stop."),
            ["Turn at Sunset Blvd.", "Then stop."]
        );
    }

    #[test]
    fn unicode_text() {
        assert_eq!(
            split("C'est fini. Très bien!"),
            ["C'est fini.", "Très bien!"]
        );
    }
}
