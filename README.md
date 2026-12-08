# ngs_silero_tts_rs

Порт русской модели [Silero TTS](https://github.com/snakers4/silero-models) v5 на Rust. Инференс идёт через ONNX Runtime ([`ort`](https://crates.io/crates/ort)), Python и PyTorch не нужны.

Выход: моно `f32` в диапазоне `[-1, 1]`, 48 кГц. Голоса: `aidar`, `eugene` (мужские), `baya`, `kseniya`, `xenia` (женские).

## Что внутри

Весь конвейер Silero, кроме самих весов, написан заново:

- подготовка текста: нижний регистр, фильтр по алфавиту модели;
- ударения и «ё»: n-граммная модель и словарь исключений;
- омографы (замок и зам+ок): BERT с собственным WordPiece-токенизатором;
- тип фразы (утверждение, вопрос, восклицание) по знакам препинания;
- предикторы длительности и тона, акустическая модель, вокодер.

## Модели

Нужны ONNX-файлы Silero v5.6 из репака [aiparkmsg/silero-tts-v5_6-ru](https://huggingface.co/aiparkmsg/silero-tts-v5_6-ru) (около 310 МБ) и словарь n-грамм. Всё кладётся в одну папку, ниже `models`:

```sh
mkdir models
B=https://huggingface.co/aiparkmsg/silero-tts-v5_6-ru/resolve/main
curl -L -o models/silero_ru.json $B/silero_ru.json
for m in acoustic_v5_6_ru dur_predictor_v5_6_ru pitch_predictor_v5_6_ru vocoder_v5_6_ru silero_stress ngram_core; do
  curl -L -o models/$m.onnx $B/onnx/$m.onnx
done
```

В репаке нет словаря n-грамм (`ngrams.txt`), он лежит в официальном пакете модели. Скрипт достаёт его, разбирая pickle с заглушками вместо классов, поэтому код из файла не исполняется:

```sh
curl -L -o v5_ru.pt https://models.silero.ai/models/tts/ru/v5_ru.pt
python tools/extract_ngrams.py v5_ru.pt models/ngrams.txt
```

После этого `v5_ru.pt` можно удалить. В PowerShell вместо `curl` пишите `curl.exe`.

## Использование

```rust
use std::path::Path;
use ngs_silero_tts_rs::{SAMPLE_RATE, SileroTts};

let mut tts = SileroTts::load(Path::new("models"))?;
let audio: Vec<f32> = tts.synthesize("Привет, мир!", "aidar")?;
```

Ударение можно задать вручную знаком `+` перед гласной: `з+амок`.

Готовый пример, который пишет WAV:

```sh
cargo run --release --example speak -- models aidar out.wav "Привет, мир!"
```

## Ограничения

- Только русский. Цифры и латиница отбрасываются, как и в самом Silero.
- Нет SSML, логических ударений `*слово*` и частот 8 и 24 кГц.
- Только CPU.
- Версия `ort` закреплена на `=2.0.0-rc.12`, другие не проверялись.

## Лицензия моделей

Модели Silero распространяются под CC BY-NC-SA 4.0: только некоммерческое использование, с указанием авторства и на тех же условиях. Авторы моделей: Silero Team. ONNX-набор подготовил автор репака на Hugging Face.
