mod accent;
mod bert;
mod homo;
mod text;

use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;

use accent::Accentor;
use homo::HomoSolver;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub const SAMPLE_RATE: u32 = 48_000;

const CONFIG: &str = "silero_ru.json";
const NGRAMS: &str = "ngrams.txt";
const NGRAM_MODEL: &str = "ngram_core.onnx";
const HOMO_MODEL: &str = "silero_stress.onnx";
const DURATION_MODEL: &str = "dur_predictor_v5_6_ru.onnx";
const PITCH_MODEL: &str = "pitch_predictor_v5_6_ru.onnx";
const ACOUSTIC_MODEL: &str = "acoustic_v5_6_ru.onnx";
const VOCODER_MODEL: &str = "vocoder_v5_6_ru.onnx";

#[derive(Deserialize)]
struct Config {
    symbol_to_id: HashMap<String, i64>,
    sos: char,
    eos: char,
    speakers: HashMap<String, i64>,
    exceptions: HashMap<String, [i64; 2]>,
    homodict: HashMap<String, Vec<String>>,
    bert: BertConfig,
}

#[derive(Deserialize)]
struct BertConfig {
    vocab: HashMap<String, i64>,
    cls: i64,
    sep: i64,
    pad: i64,
    unk: i64,
    homo_start: i64,
    homo_end: i64,
}

pub struct SileroTts {
    symbols: HashMap<char, i64>,
    speakers: HashMap<String, i64>,
    sos: i64,
    eos: i64,
    homo: HomoSolver,
    accentor: Accentor,
    duration: Session,
    pitch: Session,
    acoustic: Session,
    vocoder: Session,
}

impl SileroTts {
    pub fn load(dir: &Path) -> Result<Self> {
        let config: Config = serde_json::from_str(&fs::read_to_string(dir.join(CONFIG))?)?;
        let symbols: HashMap<char, i64> = config
            .symbol_to_id
            .iter()
            .filter_map(|(symbol, &id)| Some((single_char(symbol)?, id)))
            .collect();

        let bert = config.bert;
        let tokenizer = bert::Tokenizer::new(
            bert.vocab,
            [bert.cls, bert.sep, bert.pad, bert.unk, bert.homo_start, bert.homo_end],
        );
        let load = |name: &str| -> Result<Session> {
            Ok(Session::builder()?.commit_from_file(dir.join(name))?)
        };

        Ok(Self {
            sos: symbols[&config.sos],
            eos: symbols[&config.eos],
            symbols,
            speakers: config.speakers,
            homo: HomoSolver::load(&dir.join(HOMO_MODEL), tokenizer, config.homodict)?,
            accentor: Accentor::load(&dir.join(NGRAM_MODEL), &dir.join(NGRAMS), config.exceptions)?,
            duration: load(DURATION_MODEL)?,
            pitch: load(PITCH_MODEL)?,
            acoustic: load(ACOUSTIC_MODEL)?,
            vocoder: load(VOCODER_MODEL)?,
        })
    }

    pub fn synthesize(&mut self, text: &str, speaker: &str) -> Result<Vec<f32>> {
        let speaker_id = *self.speakers.get(speaker).ok_or("неизвестный голос")?;

        let cleaned = text::clean(text, &self.symbols);
        if !text::has_russian_letters(&cleaned) {
            return Err("в тексте нет русских букв".into());
        }
        let accented = self.accentor.apply(&self.homo.resolve(&cleaned)?)?;

        let body: Vec<char> = accented.chars().filter(|c| self.symbols.contains_key(c)).collect();
        let body_types = text::phrase_types(&body);

        let mut ids = vec![self.sos];
        ids.extend(body.iter().map(|c| self.symbols[c]));
        ids.push(self.eos);
        let mut types = vec![body_types[0]];
        types.extend(&body_types);
        types.push(body_types[body_types.len() - 1]);

        let len = ids.len();
        let shape = vec![1_i64, len as i64];
        let speaker = || Tensor::from_array((vec![1_i64], vec![speaker_id]));
        let sequence = || Tensor::from_array((shape.clone(), ids.clone()));
        let type_ids = || Tensor::from_array((shape.clone(), types.clone()));
        let focus = || Tensor::from_array((shape.clone(), vec![0_i64; len]));
        let ones = || Tensor::from_array((shape.clone(), vec![1.0_f32; len]));

        let log_dur = {
            let outputs = self.duration.run(ort::inputs![
                "text" => sequence()?,
                "speaker_ids" => speaker()?,
                "mask" => Tensor::from_array((shape.clone(), vec![false; len]))?,
                "type_ids" => type_ids()?,
                "focus_mask" => focus()?,
            ])?;
            outputs["dur"].try_extract_tensor::<f32>()?.1.to_vec()
        };
        let durations: Vec<f32> = log_dur.iter().map(|d| d.exp() - 1.0).collect();

        let pitch = {
            let outputs = self.pitch.run(ort::inputs![
                "text" => sequence()?,
                "speaker_ids" => speaker()?,
                "mask" => Tensor::from_array((shape.clone(), vec![false; len]))?,
                "type_ids" => type_ids()?,
                "focus_mask" => focus()?,
            ])?;
            outputs["pitch"].try_extract_tensor::<f32>()?.1.to_vec()
        };

        let (mel_shape, mel) = {
            let outputs = self.acoustic.run(ort::inputs![
                "sequence" => sequence()?,
                "speaker_ids" => speaker()?,
                "durs_rate" => ones()?,
                "gt_durs" => Tensor::from_array((shape.clone(), durations))?,
                "gt_pitch" => Tensor::from_array((vec![1_i64, 1, len as i64], pitch))?,
                "pitch_coefs" => ones()?,
                "type_ids" => type_ids()?,
                "focus_mask" => focus()?,
            ])?;
            let (shape, data) = outputs["mel"].try_extract_tensor::<f32>()?;
            (shape.to_vec(), data.to_vec())
        };

        let outputs = self
            .vocoder
            .run(ort::inputs!["mel" => Tensor::from_array((mel_shape, mel))?])?;
        let audio = outputs["audio"].try_extract_tensor::<f32>()?.1;

        let peak = audio.iter().fold(0.0_f32, |m, s| m.max(s.abs()));
        let gain = if peak > 1.0 { 1.0 / peak } else { 1.0 };
        Ok(audio.iter().map(|s| s * gain).collect())
    }
}

fn single_char(s: &str) -> Option<char> {
    let mut chars = s.chars();
    let c = chars.next()?;
    chars.next().is_none().then_some(c)
}
