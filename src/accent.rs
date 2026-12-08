use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const VOWELS: &str = "аоуыэиеяёю";
const STRESS: char = '+';
const THRESHOLD: f32 = 0.5;

pub struct Accentor {
    session: Session,
    ngrams: HashMap<String, i64>,
    unknown: i64,
    exceptions: HashMap<String, [i64; 2]>,
}

struct Token {
    raw: String,
    clean: String,
    predict: bool,
}

struct Prediction {
    stress: usize,
    stress_prob: f32,
    yo: usize,
    yo_prob: f32,
}

impl Accentor {
    pub fn load(
        model: &Path,
        ngrams: &Path,
        exceptions: HashMap<String, [i64; 2]>,
    ) -> Result<Self> {
        let ngrams: HashMap<String, i64> = std::fs::read_to_string(ngrams)?
            .lines()
            .enumerate()
            .map(|(id, gram)| (gram.to_string(), id as i64))
            .collect();
        let unknown = *ngrams.get("UNK").ok_or("в словаре n-грамм нет UNK")?;

        Ok(Self {
            session: Session::builder()?.commit_from_file(model)?,
            ngrams,
            unknown,
            exceptions,
        })
    }

    pub fn apply(&mut self, sentence: &str) -> Result<String> {
        let tokens = tokenize(sentence);
        let words: Vec<&str> = tokens.iter().filter(|t| t.predict).map(|t| t.clean.as_str()).collect();
        let mut predictions = self.predict(&words)?.into_iter();

        let mut out = String::with_capacity(sentence.len() + 16);
        for token in &tokens {
            if !token.predict {
                out.push_str(&token.raw);
                continue;
            }
            let prediction = predictions.next().ok_or("модель вернула меньше слов, чем отправлено")?;
            out.push_str(&self.accent_word(token, &prediction));
        }
        Ok(out)
    }

    fn predict(&mut self, words: &[&str]) -> Result<Vec<Prediction>> {
        if words.is_empty() {
            return Ok(Vec::new());
        }

        let mut ind = Vec::new();
        let mut offsets = Vec::with_capacity(words.len());
        for word in words {
            offsets.push(ind.len() as i64);
            let before = ind.len();
            ind.extend(word_ngrams(word).iter().filter_map(|g| self.ngrams.get(g)));
            if ind.len() == before {
                ind.push(self.unknown);
            }
        }

        let outputs = self.session.run(ort::inputs![
            "ind" => Tensor::from_array((vec![ind.len() as i64], ind))?,
            "offsets" => Tensor::from_array((vec![offsets.len() as i64], offsets))?,
        ])?;
        let (stress_shape, stress) = outputs["stress_logits"].try_extract_tensor::<f32>()?;
        let (yo_shape, yo) = outputs["yo_logits"].try_extract_tensor::<f32>()?;
        let (stress_classes, yo_classes) = (stress_shape[1] as usize, yo_shape[1] as usize);

        Ok(stress
            .chunks_exact(stress_classes)
            .zip(yo.chunks_exact(yo_classes))
            .map(|(s, y)| {
                let (stress, stress_prob) = argmax_softmax(s);
                let (yo, yo_prob) = argmax_softmax(y);
                Prediction { stress, stress_prob, yo, yo_prob }
            })
            .collect())
    }

    fn accent_word(&self, token: &Token, prediction: &Prediction) -> String {
        let raw: Vec<char> = token.raw.chars().collect();
        let lower: Vec<char> = token.raw.to_lowercase().chars().collect();
        let have_stress = lower.contains(&STRESS);
        let have_yo = lower.contains(&'ё');

        if have_stress && have_yo {
            return token.raw.clone();
        }
        if have_yo {
            let mut out = raw;
            let mut shift = 0;
            for (i, _) in lower.iter().enumerate().filter(|(_, c)| **c == 'ё') {
                out.insert(i + shift, STRESS);
                shift += 1;
            }
            return out.into_iter().collect();
        }
        if let Some(&[stress, yo]) = self.exceptions.get(&token.clean) {
            return accent_exception(raw, have_stress, stress, yo);
        }

        let stressed_vowels: Vec<usize> = if have_stress {
            lower.split(|&c| c == STRESS).map(count_vowels).collect()
        } else {
            vec![prediction.stress]
        };
        let (mut stress_positions, yo_positions, vowels, first_vowel) =
            positions(&lower, &stressed_vowels, prediction.yo);
        if vowels == 0 {
            return token.raw.clone();
        }

        let mut out = raw;
        let set_yo = prediction.yo_prob > THRESHOLD;
        for yo_pos in yo_positions {
            if set_yo && stress_positions.contains(&yo_pos) && lower[yo_pos] == 'е' {
                out[yo_pos] = if out[yo_pos].is_lowercase() { 'ё' } else { 'Ё' };
            }
        }

        let mut set_stress = prediction.stress_prob > THRESHOLD && !have_stress;
        if vowels == 1 {
            stress_positions = vec![first_vowel];
            set_stress = true;
        }
        if !have_stress && set_stress {
            for (i, pos) in stress_positions.iter().enumerate() {
                out.insert(pos + i, STRESS);
            }
        }
        out.into_iter().collect()
    }
}

fn tokenize(sentence: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut rest = sentence;

    while !rest.is_empty() {
        let is_space = rest.starts_with(char::is_whitespace);
        let end = rest.find(|c: char| c.is_whitespace() != is_space).unwrap_or(rest.len());
        let (piece, tail) = rest.split_at(end);
        rest = tail;

        if is_space {
            tokens.push(Token { raw: piece.to_string(), clean: String::new(), predict: false });
            continue;
        }

        let parts: Vec<&str> = piece.split('-').collect();
        let last = parts.len() - 1;
        for (i, part) in parts.iter().enumerate() {
            let raw = if i < last { format!("{part}-") } else { part.to_string() };
            let clean: String = raw
                .to_lowercase()
                .chars()
                .filter(|c| ('а'..='я').contains(c) || *c == 'ё')
                .collect();
            let stop_word = parts.len() > 1 && i == last && *part == "то";
            let predict = !clean.is_empty() && !stop_word;
            tokens.push(Token { raw, clean, predict });
        }
    }
    tokens
}

fn word_ngrams(word: &str) -> Vec<String> {
    let padded: Vec<char> = format!("<{word}>").chars().collect();
    let max_len = word.chars().count() + 3;
    let mut out = Vec::new();
    for n in 1..=max_len {
        if padded.len() < n {
            break;
        }
        for window in padded.windows(n) {
            out.push(window.iter().collect());
        }
    }
    out
}

fn argmax_softmax(logits: &[f32]) -> (usize, f32) {
    let (best, max) = logits
        .iter()
        .copied()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |acc, (i, v)| if v > acc.1 { (i, v) } else { acc });
    let sum: f32 = logits.iter().map(|&v| (v - max).exp()).sum();
    (best, 1.0 / sum)
}

fn count_vowels(chars: &[char]) -> usize {
    chars.iter().filter(|c| VOWELS.contains(**c)).count()
}

fn positions(word: &[char], stressed_vowels: &[usize], yo_class: usize) -> (Vec<usize>, Vec<usize>, usize, usize) {
    let vowel_ids: Vec<usize> =
        word.iter().enumerate().filter(|(_, c)| VOWELS.contains(**c)).map(|(i, _)| i).collect();
    let ye_ids: Vec<usize> = word.iter().enumerate().filter(|(_, c)| **c == 'е').map(|(i, _)| i).collect();

    let stress = stressed_vowels.iter().filter_map(|&i| vowel_ids.get(i).copied()).collect();
    let yo = if yo_class > 0 { ye_ids.get(yo_class - 1).copied().into_iter().collect() } else { Vec::new() };
    (stress, yo, vowel_ids.len(), vowel_ids.first().copied().unwrap_or(0))
}

fn accent_exception(raw: Vec<char>, have_stress: bool, stress: i64, yo: i64) -> String {
    let yo = usize::try_from(yo).ok();
    let stress = usize::try_from(stress).unwrap_or(0);

    if have_stress {
        let user_marks: Vec<usize> =
            raw.iter().enumerate().filter(|(_, c)| **c == STRESS).map(|(i, _)| i).collect();
        let mut word: Vec<char> = raw.into_iter().filter(|&c| c != STRESS).collect();
        if let Some(yo) = yo {
            if user_marks.contains(&(yo + 1)) && yo < word.len() {
                word[yo] = if word[yo].is_lowercase() { 'ё' } else { 'Ё' };
            }
        }
        for mark in user_marks {
            word.insert(mark.min(word.len()), STRESS);
        }
        return word.into_iter().collect();
    }

    let mut word = raw;
    if let Some(yo) = yo.filter(|&yo| yo < word.len()) {
        word[yo] = if word[yo].is_lowercase() { 'ё' } else { 'Ё' };
    }
    word.insert(stress.min(word.len()), STRESS);
    word.into_iter().collect()
}
