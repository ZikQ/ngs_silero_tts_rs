use std::collections::HashMap;

const SERVICE_SYMBOLS: [char; 3] = ['_', '~', '|'];

const TYPE_STATEMENT: i64 = 0;
const TYPE_WH_QUESTION: i64 = 1;
const TYPE_GENERAL_QUESTION: i64 = 2;
const TYPE_ALTERNATIVE_QUESTION: i64 = 3;
const TYPE_EXCLAMATION: i64 = 5;

const QUESTION_WORDS: [&str; 22] = [
    "кто", "что", "где", "куда", "откуда", "когда", "почему", "зачем", "как", "какой", "какая",
    "какое", "какие", "сколько", "чей", "чья", "чьё", "чьи", "отчего", "каков", "которая",
    "который",
];

pub fn clean(text: &str, symbols: &HashMap<char, i64>) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last_space = true;

    for c in text.chars().flat_map(char::to_lowercase) {
        let c = match c {
            '—' => '–',
            '\u{2011}' => '-',
            c if c.is_whitespace() => ' ',
            c => c,
        };
        if !symbols.contains_key(&c) || SERVICE_SYMBOLS.contains(&c) {
            continue;
        }
        if c == ' ' {
            if last_space {
                continue;
            }
            last_space = true;
        } else {
            last_space = false;
        }
        out.push(c);
    }

    out.trim_end().to_string()
}

pub fn has_russian_letters(text: &str) -> bool {
    text.chars().any(|c| ('а'..='я').contains(&c))
}

pub fn phrase_types(chars: &[char]) -> Vec<i64> {
    let mut types = Vec::with_capacity(chars.len());
    let mut start = 0;

    for (i, &c) in chars.iter().enumerate() {
        let ends_sentence = matches!(c, '.' | '!' | '?' | '…');
        let next_is_terminal = chars.get(i + 1).is_some_and(|n| matches!(n, '.' | '!' | '?' | '…'));
        if ends_sentence && !next_is_terminal || i + 1 == chars.len() {
            let kind = segment_type(&chars[start..=i]);
            types.extend(std::iter::repeat_n(kind, i + 1 - start));
            start = i + 1;
        }
    }
    types
}

fn segment_type(segment: &[char]) -> i64 {
    let last = segment.iter().rev().find(|c| !c.is_whitespace());
    match last {
        Some('!') => TYPE_EXCLAMATION,
        Some('?') => question_type(segment),
        _ => TYPE_STATEMENT,
    }
}

fn question_type(segment: &[char]) -> i64 {
    let text: String = segment.iter().filter(|&&c| c != '+').collect();
    let words: Vec<&str> = text
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| !w.is_empty())
        .collect();

    if words.iter().any(|w| QUESTION_WORDS.contains(w)) {
        TYPE_WH_QUESTION
    } else if words.contains(&"или") {
        TYPE_ALTERNATIVE_QUESTION
    } else {
        TYPE_GENERAL_QUESTION
    }
}
