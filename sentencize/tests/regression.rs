use sentencize::{split, Segmenter, SegmenterOptions};
use std::iter::FusedIterator;

#[test]
fn contextual_abbreviations() {
    assert_eq!(
        split("Bring apples, pears, etc. Then leave."),
        ["Bring apples, pears, etc.", "Then leave."]
    );
    assert_eq!(
        split("He left at 5 p.m. He came back."),
        ["He left at 5 p.m.", "He came back."]
    );
    assert_eq!(
        split("Meet at 5 p.m. Monday. The U.S. Army arrived."),
        ["Meet at 5 p.m. Monday.", "The U.S. Army arrived."]
    );
}

#[test]
fn normalized_custom_abbreviations() {
    let mut seg = Segmenter::new(["  BLVD. ", ""]);
    assert_eq!(
        seg.sentences("Sunset Blvd. Then stop.").collect::<Vec<_>>(),
        ["Sunset Blvd. Then stop."]
    );
    seg.add_abbreviation(" E.G. ");
    assert_eq!(
        seg.sentences("E.g. Apples are good.").collect::<Vec<_>>(),
        ["E.g. Apples are good."]
    );
    let mut seg = Segmenter::default();
    seg.add_abbreviation("P.M.");
    assert_eq!(
        seg.sentences("5 p.m. He left.").collect::<Vec<_>>(),
        ["5 p.m. He left."]
    );
    assert_eq!(split("5 p.m. He left."), ["5 p.m.", "He left."]);
}

#[test]
fn lazy_iterators_snapshot_rules() {
    let mut seg = Segmenter::default();
    let text = "Sunset Blvd. Then stop.";
    let mut spans = seg.span_iter(text);
    seg.add_abbreviation("blvd");
    assert_eq!(seg.spans(text), [(0, text.len())]);
    assert_eq!(spans.next(), Some((0, "Sunset Blvd.".len())));
    let remaining = spans.clone().collect::<Vec<_>>();
    assert_eq!(spans.by_ref().collect::<Vec<_>>(), remaining);
    fn assert_fused<I: FusedIterator>(_iter: &I) {}
    assert_fused(&spans);
    assert_eq!(spans.next(), None);
    assert_eq!(spans.next(), None);
    let sentences = {
        let temporary = Segmenter::default();
        temporary.sentences(text)
    };
    assert_eq!(
        sentences.collect::<Vec<_>>(),
        ["Sunset Blvd.", "Then stop."]
    );
}

#[test]
fn lowercase_and_dialogue() {
    let text = "first. second! third.";
    assert_eq!(split(text), [text]);
    let options = SegmenterOptions {
        lowercase_boundaries: true,
        ..SegmenterOptions::default()
    };
    let seg = Segmenter::default().with_options(options);
    assert_eq!(seg.options(), options);
    assert_eq!(
        seg.sentences(text).collect::<Vec<_>>(),
        ["first.", "second!", "third."]
    );
    assert_eq!(split("“Go!” she said."), ["“Go!” she said."]);
}

#[test]
fn paragraph_breaks() {
    let seg = Segmenter::default().with_options(SegmenterOptions {
        paragraph_boundaries: true,
        ..SegmenterOptions::default()
    });
    let text = "  Title\r\n \r\nFirst line\ncontinues\u{2029}last paragraph\t";
    assert_eq!(
        seg.sentences(text).collect::<Vec<_>>(),
        ["Title", "First line\ncontinues", "last paragraph"]
    );
    assert_eq!(
        seg.sentences("One\r\nTwo").collect::<Vec<_>>(),
        ["One\r\nTwo"]
    );
    assert_eq!(
        seg.sentences("Dr.\n\nNext paragraph").collect::<Vec<_>>(),
        ["Dr.", "Next paragraph"]
    );
    assert!(seg.spans("\n\r\n \u{2029}").is_empty());
}

#[test]
fn unicode_punctuation_is_opt_in() {
    let seg = Segmenter::default().with_options(SegmenterOptions {
        unicode_boundaries: true,
        ..SegmenterOptions::default()
    });
    assert_eq!(split("こんにちは。次です！"), ["こんにちは。次です！"]);
    for (text, expected) in [
        ("こんにちは。次です！", ["こんにちは。", "次です！"]),
        ("「本当？」はい。", ["「本当？」", "はい。"]),
        (
            "آپ کیسے ہیں؟ میں ٹھیک ہوں۔",
            ["آپ کیسے ہیں؟", "میں ٹھیک ہوں۔"],
        ),
        ("नमस्ते। कैसे हैं?", ["नमस्ते।", "कैसे हैं?"]),
        ("真的吗？！当然。", ["真的吗？！", "当然。"]),
    ] {
        assert_eq!(seg.sentences(text).collect::<Vec<_>>(), expected);
    }
}

#[test]
fn punctuation_and_non_boundary_tokens() {
    assert_eq!(
        split("Visit example.com or email hi@example.com. Next use v1.2.3."),
        [
            "Visit example.com or email hi@example.com.",
            "Next use v1.2.3."
        ]
    );
    assert_eq!(split("Wait……?! Next."), ["Wait……?!", "Next."]);
    assert_eq!(split("{Done.} Next."), ["{Done.}", "Next."]);
    assert_eq!(split("That's 3.14. Yes."), ["That's 3.14.", "Yes."]);
}

#[test]
fn long_dotted_token() {
    let text = "a.".repeat(60_000);
    assert_eq!(Segmenter::default().spans(&text), [(0, text.len())]);
}

#[test]
fn utf8_span_invariants() {
    let fragments = [
        "",
        " ",
        "\r\n",
        "\u{2029}",
        "A",
        "é",
        "🙂",
        "؟",
        "。",
        "!",
        ".",
        "…",
        "“",
        "”",
        "}",
        "p.m.",
        "مرحبا",
        "日本語",
        "1.2.3",
    ];
    for bits in 0..8 {
        let seg = Segmenter::default().with_options(SegmenterOptions {
            lowercase_boundaries: bits & 1 != 0,
            paragraph_boundaries: bits & 2 != 0,
            unicode_boundaries: bits & 4 != 0,
        });
        for a in fragments {
            for b in fragments {
                for c in fragments {
                    let text = format!("{a}{b}{c}");
                    let mut end = 0;
                    let mut chars = String::new();
                    let spans = seg.spans(&text);
                    for &(s, e) in &spans {
                        assert!(end <= s && s < e && e <= text.len());
                        assert!(text.is_char_boundary(s) && text.is_char_boundary(e));
                        assert!(text[end..s].chars().all(char::is_whitespace));
                        assert_eq!(&text[s..e], text[s..e].trim());
                        chars.extend(text[s..e].chars().filter(|ch| !ch.is_whitespace()));
                        end = e;
                    }
                    assert!(text[end..].chars().all(char::is_whitespace));
                    assert_eq!(
                        chars,
                        text.chars()
                            .filter(|ch| !ch.is_whitespace())
                            .collect::<String>()
                    );
                    assert_eq!(seg.span_iter(&text).collect::<Vec<_>>(), spans);
                    assert_eq!(
                        seg.sentences(&text).collect::<Vec<_>>(),
                        spans.iter().map(|&(s, e)| &text[s..e]).collect::<Vec<_>>()
                    );
                }
            }
        }
    }
}
