//! The tokenizers against llama.cpp's own reference files, without a llama.cpp build.
//!
//! A llama.cpp checkout carries `models/ggml-vocab-<family>.gguf`: a vocabulary without weights, the
//! prompts of `test-tokenizer-0` in `<file>.gguf.inp` (separated by `__ggml_vocab_test__` lines) and
//! the expected token ids in `<file>.gguf.out`. Every family Robigus tokenizes like llama.cpp must
//! give those ids (`encode(text, false, false)`, as `test-tokenizer-0` calls its tokenizer).
//!
//! The files are looked up in `ROBIGUS_TOK_GOLDEN_DIR`, else in `$LLAMA_CPP_DIR/models`, else in
//! `~/llama.cpp/models`. Without them the test skips.
use robigus_gguf::GgufFile;
use robigus_tok::TokError;

/// Families whose ids must match llama.cpp's.
const MATCHED: &[&str] = &[
    "command-r",
    "deepseek-coder",
    "deepseek-llm",
    "gemma-4",
    "gpt-2",
    "llama-bpe",
    "llama-spm",
    "phi-3",
    "qwen2",
    "qwen35",
    "refact",
    "starcoder",
];

/// Families Robigus tokenizes differently, and why. They are reported, not failed; move one to `MATCHED`
/// once fixed. Any other family that loads and differs fails the test.
const KNOWN_GAPS: &[(&str, &str)] = &[
    (
        "falcon",
        "llama.cpp splits punctuation runs first and cuts digit runs into groups of three",
    ),
    (
        "mpt",
        "its added multi-space tokens are user-defined, which llama.cpp matches even with parse_special off",
    ),
];

const SEP: &str = "\n__ggml_vocab_test__\n";

struct Case {
    text: String,
    want: Vec<u32>,
}

/// The cases of one family, read as `test-tokenizer-0` does: the raw input split on the separator
/// line (an empty last chunk after a trailing separator is dropped), one `.out` line per chunk.
fn read_cases(inp: &str, out: &str) -> Vec<Case> {
    let texts = inp.split(SEP).collect::<Vec<_>>();
    let texts = if inp.ends_with(SEP) {
        &texts[..texts.len() - 1]
    } else {
        texts.as_slice()
    };
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(
        texts.len(),
        lines.len(),
        "{} has {} cases but {} result lines",
        inp,
        texts.len(),
        lines.len()
    );
    assert!(
        out.lines().all(|l| !l.contains('\r')),
        "{inp}: carriage returns in the expected ids"
    );
    texts
        .iter()
        .zip(lines)
        .map(|(text, line)| Case {
            text: (*text).to_string(),
            want: line.split_whitespace().map(|t| t.parse().expect("token id in {out}")).collect(),
        })
        .collect()
}

fn golden_dir() -> Option<std::path::PathBuf> {
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    let dir = env("ROBIGUS_TOK_GOLDEN_DIR")
        .or_else(|| env("LLAMA_CPP_DIR").map(|d| d.join("models")))
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| std::path::PathBuf::from(h).join("llama.cpp").join("models"))
        })?;
    dir.join("ggml-vocab-llama-bpe.gguf.inp").exists().then_some(dir)
}

#[test]
fn llama_cpp_vocab_golden_files() {
    let Some(dir) = golden_dir() else {
        eprintln!("skipping: no ggml-vocab-*.gguf.inp (set ROBIGUS_TOK_GOLDEN_DIR to a llama.cpp models directory)");
        return;
    };
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .expect("read the golden directory")
        .map(|e| e.expect("directory entry").path())
        .filter(|p| p.to_str().is_some_and(|p| p.ends_with(".gguf")))
        .collect();
    files.sort();
    let (mut cases, mut ok, mut failed, mut known) = (0usize, 0usize, Vec::<String>::new(), 0usize);
    for gguf in &files {
        let (inp, out) = (format!("{}.inp", gguf.display()), format!("{}.out", gguf.display()));
        let (Ok(inp), Ok(out)) = (std::fs::read_to_string(&inp), std::fs::read_to_string(&out)) else {
            continue;
        };
        let family = gguf
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .trim_start_matches("ggml-vocab-")
            .to_string();
        let g = match GgufFile::open(gguf) {
            Ok(g) => g,
            Err(e) => {
                failed.push(format!("{family}: cannot be read: {e}"));
                continue;
            }
        };
        let tok = match robigus_tok::Tokenizer::from_gguf(&g) {
            Ok(t) => t,
            Err(TokError::Unsupported(kind)) => {
                eprintln!("{family:<12} {kind}: not a SentencePiece or byte-level BPE vocabulary, skipped");
                continue;
            }
            Err(e) => {
                failed.push(format!("{family}: does not load: {e}"));
                continue;
            }
        };
        let mut bad: Vec<String> = Vec::new();
        let cases_of = read_cases(&inp, &out);
        cases += cases_of.len();
        for c in &cases_of {
            let got = tok.encode(&c.text, false, false);
            if got == c.want {
                continue;
            }
            let at = got
                .iter()
                .zip(&c.want)
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(c.want.len()));
            let show = |v: &[u32]| {
                v[at.saturating_sub(3)..(at + 4).min(v.len())]
                    .iter()
                    .map(|&t| format!("{t}={:?}", tok.token_text(t).unwrap_or("<byte piece>")))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            bad.push(format!(
                "  {:?}: first difference at {at}, want {} ({} ids), got {} ({} ids)",
                c.text.chars().take(60).collect::<String>(),
                show(&c.want),
                c.want.len(),
                show(&got),
                got.len()
            ));
        }
        if bad.is_empty() {
            ok += 1;
            continue;
        }
        let head = format!("{family:<12} {} of {} cases", bad.len(), cases_of.len());
        match KNOWN_GAPS.iter().find(|(f, _)| *f == family) {
            Some((_, why)) => {
                known += 1;
                eprintln!("{head} differ, known: {why}");
            }
            None if MATCHED.contains(&family.as_str()) => failed.push(format!("{head} differ from llama.cpp")),
            None => failed.push(format!("{head} differ from llama.cpp: not in MATCHED nor KNOWN_GAPS")),
        }
        for b in bad.iter().take(3) {
            eprintln!("{b}");
        }
    }
    assert!(cases > 0, "no cases read from {}", dir.display());
    eprintln!("{ok} vocabularies match llama.cpp, {known} known gaps, {cases} cases");
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
