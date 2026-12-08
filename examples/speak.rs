use std::env;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use ngs_silero_tts_rs::{SAMPLE_RATE, SileroTts};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let [models, speaker, out, text @ ..] = args.as_slice() else {
        eprintln!("usage: speak <models_dir> <speaker> <out.wav> <text...>");
        return ExitCode::FAILURE;
    };

    match run(models, speaker, out, &text.join(" ")) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn run(models: &str, speaker: &str, out: &str, text: &str) -> Result<(), Box<dyn Error>> {
    let mut tts = SileroTts::load(Path::new(models))?;
    let audio = tts.synthesize(text, speaker)?;
    fs::write(out, wav(&audio))?;
    println!("{:.2} s -> {out}", audio.len() as f32 / SAMPLE_RATE as f32);
    Ok(())
}

fn wav(samples: &[f32]) -> Vec<u8> {
    let data: Vec<u8> = samples
        .iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
        .collect();

    let mut out = Vec::with_capacity(44 + data.len());
    out.extend(b"RIFF");
    out.extend((36 + data.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16_u32.to_le_bytes());
    out.extend(1_u16.to_le_bytes());
    out.extend(1_u16.to_le_bytes());
    out.extend(SAMPLE_RATE.to_le_bytes());
    out.extend((SAMPLE_RATE * 2).to_le_bytes());
    out.extend(2_u16.to_le_bytes());
    out.extend(16_u16.to_le_bytes());
    out.extend(b"data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    out
}
