use std::collections::HashMap;

const MAX_WORD_CHARS: usize = 100;

pub struct Tokenizer {
    vocab: HashMap<String, i64>,
    cls: i64,
    sep: i64,
    unk: i64,
    homo_start: i64,
    homo_end: i64,
    pub pad: i64,
}

pub struct Encoded {
    pub ids: Vec<i64>,
    pub homo_start: i64,
    pub homo_end: i64,
}

impl Tokenizer {
    pub fn new(vocab: HashMap<String, i64>, special: [i64; 6]) -> Self {
        let [cls, sep, pad, unk, homo_start, homo_end] = special;
        Self { vocab, cls, sep, unk, homo_start, homo_end, pad }
    }

    pub fn encode_homograph(&self, left: &str, word: &str, right: &str) -> Encoded {
        let mut ids = vec![self.cls];
        self.push_text(left, &mut ids);
        let homo_start = ids.len() as i64;
        ids.push(self.homo_start);
        self.push_text(word, &mut ids);
        let homo_end = ids.len() as i64;
        ids.push(self.homo_end);
        self.push_text(right, &mut ids);
        ids.push(self.sep);
        Encoded { ids, homo_start, homo_end }
    }

    fn push_text(&self, text: &str, ids: &mut Vec<i64>) {
        for token in basic_tokens(text) {
            self.wordpiece(&token, ids);
        }
    }

    fn wordpiece(&self, token: &str, ids: &mut Vec<i64>) {
        let chars: Vec<char> = token.chars().collect();
        if chars.len() > MAX_WORD_CHARS {
            ids.push(self.unk);
            return;
        }

        let mut pieces = Vec::new();
        let mut start = 0;
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while start < end {
                let mut piece: String = chars[start..end].iter().collect();
                if start > 0 {
                    piece.insert_str(0, "##");
                }
                if let Some(&id) = self.vocab.get(&piece) {
                    found = Some(id);
                    break;
                }
                end -= 1;
            }
            let Some(id) = found else {
                ids.push(self.unk);
                return;
            };
            pieces.push(id);
            start = end;
        }
        ids.extend(pieces);
    }
}

fn basic_tokens(text: &str) -> Vec<String> {
    let cleaned: String = text
        .chars()
        .filter(|&c| c != '\0' && c != '\u{fffd}' && (!c.is_control() || c.is_whitespace()))
        .map(|c| if c.is_whitespace() { ' ' } else { c })
        .collect();

    let mut out = Vec::new();
    for word in cleaned.split_whitespace() {
        let mut current = String::new();
        for c in word.chars() {
            if is_punctuation(c) {
                if !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                }
                out.push(c.to_string());
            } else {
                current.push(c);
            }
        }
        if !current.is_empty() {
            out.push(current);
        }
    }
    out
}

fn is_punctuation(c: char) -> bool {
    matches!(c as u32, 33..=47 | 58..=64 | 91..=96 | 123..=126)
        || matches!(c, '–' | '—' | '…' | '«' | '»' | '“' | '”' | '‘' | '’' | '„')
}
