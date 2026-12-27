use sentencize::Segmenter;
use std::{hint::black_box, time::Instant};

fn main() {
    let seg = Segmenter::default();
    let prose = "Dr. Smith left at 5 p.m. He returned later. It was raining! ".repeat(10_000);
    let dotted = "a.".repeat(60_000);
    for (name, input) in [("English prose", prose), ("Long dotted token", dotted)] {
        let start = Instant::now();
        let rounds = 20;
        for _ in 0..rounds {
            black_box(seg.sentences(black_box(input.as_str())).count());
        }
        let elapsed = start.elapsed();
        let mib = (input.len() * rounds) as f64 / (1024.0 * 1024.0);
        println!(
            "{name}: {:.2} MiB/s ({elapsed:?})",
            mib / elapsed.as_secs_f64()
        );
    }
}
