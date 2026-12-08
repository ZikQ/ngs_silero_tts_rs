use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;

use super::bert::{Encoded, Tokenizer};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub struct HomoSolver {
    session: Session,
    tokenizer: Tokenizer,
    variants: HashMap<String, Vec<String>>,
}

struct Candidate {
    start: usize,
    end: usize,
    word: Vec<char>,
}

impl HomoSolver {
    pub fn load(model: &Path, tokenizer: Tokenizer, mut variants: HashMap<String, Vec<String>>) -> Result<Self> {
        for list in variants.values_mut() {
            list.sort();
        }
        Ok(Self { session: Session::builder()?.commit_from_file(model)?, tokenizer, variants })
    }

    pub fn resolve(&mut self, sentence: &str) -> Result<String> {
        let chars: Vec<char> = sentence.chars().collect();
        let candidates = self.find_homographs(&chars);
        if candidates.is_empty() {
            return Ok(sentence.to_string());
        }

        let encoded: Vec<Encoded> = candidates
            .iter()
            .map(|c| {
                let left: String = chars[..c.start].iter().collect();
                let word: String = c.word.iter().collect();
                let right: String = chars[c.end..].iter().collect();
                self.tokenizer.encode_homograph(&left, &word, &right)
            })
            .collect();
        let choices = self.classify(&encoded)?;

        let mut result = chars.clone();
        let mut offset = 0_usize;
        for (candidate, choice) in candidates.iter().zip(choices) {
            let key: String = candidate.word.iter().collect::<String>().to_lowercase();
            let chosen = &self.variants[&key][choice.min(self.variants[&key].len() - 1)];
            let (word, shift) = apply_variant(&candidate.word, chosen);

            let (start, end) = (candidate.start + offset, candidate.end + offset);
            result.splice(start..end, word);
            offset += shift;
        }
        Ok(result.into_iter().collect())
    }

    fn find_homographs(&self, chars: &[char]) -> Vec<Candidate> {
        let is_word_char = |c: char| ('а'..='я').contains(&c) || c == 'ё' || c == '+';
        let mut out = Vec::new();
        let mut i = 0;

        while i < chars.len() {
            if !is_word_char(chars[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i < chars.len() && is_word_char(chars[i]) {
                i += 1;
            }
            let word = &chars[start..i];
            let key: String = word.iter().collect();
            if self.variants.contains_key(&key) {
                out.push(Candidate { start, end: i, word: word.to_vec() });
            }
        }
        out
    }

    fn classify(&mut self, encoded: &[Encoded]) -> Result<Vec<usize>> {
        let batch = encoded.len();
        let width = encoded.iter().map(|e| e.ids.len()).max().unwrap_or(0);

        let mut ids = Vec::with_capacity(batch * width);
        for e in encoded {
            ids.extend(&e.ids);
            ids.extend(std::iter::repeat_n(self.tokenizer.pad, width - e.ids.len()));
        }
        let starts: Vec<i64> = encoded.iter().map(|e| e.homo_start).collect();
        let ends: Vec<i64> = encoded.iter().map(|e| e.homo_end).collect();

        let outputs = self.session.run(ort::inputs![
            "input_ids" => Tensor::from_array((vec![batch as i64, width as i64], ids))?,
            "homo_start_ids" => Tensor::from_array((vec![batch as i64], starts))?,
            "homo_end_ids" => Tensor::from_array((vec![batch as i64], ends))?,
        ])?;
        let (_, logits) = outputs["logits"].try_extract_tensor::<f32>()?;
        Ok(logits.iter().map(|&l| usize::from(l > 0.0)).collect())
    }
}

fn apply_variant(word: &[char], variant: &str) -> (Vec<char>, usize) {
    let mut chars: Vec<char> = variant.chars().collect();
    let stress = chars.iter().position(|&c| c == '+');
    chars.retain(|&c| c != '+');

    for (target, &original) in chars.iter_mut().zip(word) {
        if original.is_uppercase() {
            *target = target.to_uppercase().next().unwrap_or(*target);
        }
    }

    match stress {
        Some(at) => {
            chars.insert(at, '+');
            (chars, 1)
        }
        None => (chars, 0),
    }
}
