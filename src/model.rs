use std::{
    collections::{BTreeSet, HashMap},
    fs,
    io::Read,
    path::Path,
    time::Instant,
};

use clap::ValueEnum;
use ort::{
    ep,
    session::{RunOptions, Session},
    value::Tensor,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use regex::Regex;
use schemars::JsonSchema;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

use crate::{
    Error, Result,
    core::{Palette, Provenance, Sprite, validate_palette},
};

pub const REVISION: &str = "bd954d7888f863e37a6af8846bb523bf6aec214f";
const MODEL_SHA: &str = "c8809d3592081c46acf88409b44e1f08d3c7bb1412a73c159206604b25964040";
const VOCAB_SHA: &str = "a4568a00cc140e9b321f26a31bbed91dd15e9a664fa3f65b90e269d228456178";
const STEPS: u8 = 16;
const GUIDANCE: f32 = 1.5;
const STOP: f64 = 0.05;
const SIDE: usize = 16;
const AREA: usize = SIDE * SIDE;
const SAMPLE: usize = 4 * AREA;
const TEXT_LEN: usize = 12;

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum Provider {
    #[default]
    Cpu,
    Cuda,
}

impl Provider {
    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "CPUExecutionProvider",
            Self::Cuda => "CUDAExecutionProvider",
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Generate {
    /// Short English noun phrase.
    pub prompt: String,
    /// First seed; each candidate increments it by one.
    pub seed: u32,
    /// 1–4 candidates.
    pub count: usize,
    /// 1–255 RGB triples; their indices start at 1.
    pub palette: Palette,
}

pub struct Job<'a> {
    pub cancel: &'a CancellationToken,
    pub deadline: Instant,
}

impl Job<'_> {
    pub fn check(&self) -> Result<()> {
        if self.cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if Instant::now() >= self.deadline {
            return Err(Error::Timeout);
        }
        Ok(())
    }
}

pub struct Candidates {
    pub sprites: Vec<Sprite>,
    pub unknown_words: Vec<String>,
    pub truncated: bool,
}

pub trait Backend: Send {
    fn generate(&mut self, request: Generate, job: Job<'_>) -> Result<Candidates>;
}

pub struct MiniPixel {
    session: Session,
    vocab: HashMap<String, i64>,
    word: Regex,
    provider: Provider,
    runtime: String,
}

impl MiniPixel {
    pub fn load(root: &Path, library: &Path, provider: Provider) -> Result<Self> {
        let vocab = checked_file(&root.join("vocab.json"), VOCAB_SHA, 200_000)?;
        let model = checked_file(&root.join("model.onnx"), MODEL_SHA, 18_000_000)?;
        if !library.is_absolute() {
            return Err(Error::Invalid(
                "ONNX Runtime library must be an absolute path",
            ));
        }
        let env = ort::init_from(library)
            .map_err(model_error)?
            .with_telemetry(false)
            .build()
            .map_err(model_error)?;
        let mut builder = Session::builder(&env)
            .map_err(model_error)?
            .with_intra_threads(4)
            .map_err(model_error)?;
        if matches!(provider, Provider::Cuda) {
            builder = builder
                .with_execution_providers([ep::CUDA::default()
                    .with_memory_limit(1024 * 1024 * 1024)
                    .with_tf32(false)
                    .build()
                    .error_on_failure()])
                .map_err(model_error)?;
        }
        let session = builder.commit_from_memory(&model).map_err(model_error)?;
        Ok(Self {
            session,
            vocab: serde_json::from_slice(&vocab)?,
            word: Regex::new(r"[a-z0-9]+(?:[-'][a-z0-9]+)*").expect("constant regex"),
            provider,
            runtime: ort::info().to_owned(),
        })
    }

    fn prompt(&self, prompt: &str) -> Result<([i64; TEXT_LEN], Vec<String>, bool)> {
        let lower = prompt.to_lowercase();
        let words: Vec<_> = self
            .word
            .find_iter(&lower)
            .map(|word| word.as_str())
            .collect();
        let mut ids = [0; TEXT_LEN];
        let mut unknown = BTreeSet::new();
        let mut has_known = false;
        for (slot, word) in ids.iter_mut().zip(&words) {
            if let Some(&id) = self.vocab.get(*word) {
                *slot = id;
                has_known = true;
            } else {
                unknown.insert((*word).to_owned());
                *slot = 1;
            }
        }
        if !has_known {
            return Err(Error::Invalid(
                "prompt has no known words in its first 12 tokens",
            ));
        }
        Ok((ids, unknown.into_iter().collect(), words.len() > TEXT_LEN))
    }

    // Sampling loop adapted from AnticPan's mini_pixel_art_onnx.py; see licenses/.
    fn sample(
        &mut self,
        mut noise: Vec<f32>,
        ids: [i64; TEXT_LEN],
        job: &Job<'_>,
    ) -> Result<Vec<f32>> {
        let count = noise.len() / SAMPLE;
        let batch = count * 2;
        let mut captions = ids.repeat(count);
        for _ in 0..count {
            let mut unconditional = [0; TEXT_LEN];
            unconditional[0] = 2;
            captions.extend(unconditional);
        }
        let captions = Tensor::from_array(([batch, TEXT_LEN], captions)).map_err(model_error)?;
        let run_options = RunOptions::new().map_err(model_error)?;
        let step_size = (STOP - 1.0) / f64::from(STEPS - 1);
        for step in 0..STEPS {
            job.check()?;
            let t = if step == STEPS - 1 {
                STOP
            } else {
                1.0 + f64::from(step) * step_size
            };
            let next = match step {
                s if s == STEPS - 1 => 0.0,
                s if s == STEPS - 2 => STOP,
                _ => t + step_size,
            };
            let z = Tensor::from_array(([batch, 4, SIDE, SIDE], noise.repeat(2)))
                .map_err(model_error)?;
            let time = Tensor::from_array(([batch], vec![t as f32; batch])).map_err(model_error)?;
            let outputs = self
                .session
                .run_with_options(
                    ort::inputs!["z" => z, "t" => time, "cap_ids" => &captions],
                    &run_options,
                )
                .map_err(model_error)?;
            let (shape, predictions) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(model_error)?;
            if **shape != [batch as i64, 4, 16, 16] {
                return Err(Error::Model("unexpected prediction dimensions".into()));
            }
            let (conditional, unconditional) = predictions.split_at(noise.len());
            let ratio = (next / t) as f32;
            for ((out, &c), &u) in noise.iter_mut().zip(conditional).zip(unconditional) {
                *out = ratio * *out + (1.0 - ratio) * (u + GUIDANCE * (c - u));
            }
        }
        job.check()?;
        if noise.iter().any(|v| !v.is_finite()) {
            return Err(Error::Model("non-finite model prediction".into()));
        }
        Ok(noise)
    }
}

impl Backend for MiniPixel {
    fn generate(&mut self, request: Generate, job: Job<'_>) -> Result<Candidates> {
        job.check()?;
        validate_palette(&request.palette)?;
        if request.prompt.len() > 256 || !(1..=4).contains(&request.count) {
            return Err(Error::Invalid(
                "prompt must be at most 256 bytes and count must be 1–4",
            ));
        }
        let end = request
            .seed
            .checked_add(request.count as u32 - 1)
            .ok_or(Error::Invalid("seed range overflows"))?;
        let (ids, unknown_words, truncated) = self.prompt(&request.prompt)?;
        let seeds = request.seed..=end;
        let mut noise = Vec::with_capacity(request.count * SAMPLE);
        for seed in seeds.clone() {
            let mut rng = ChaCha8Rng::seed_from_u64(u64::from(seed));
            noise.extend((0..SAMPLE).map(|_| -> f32 { StandardNormal.sample(&mut rng) }));
        }
        let samples = self.sample(noise, ids, &job)?;
        let colors: Vec<_> = request
            .palette
            .iter()
            .map(|rgb| rgb.map(|v| f32::from(v) / 127.5 - 1.0))
            .collect();
        let mut sprites = Vec::new();
        for (seed, sample) in seeds.zip(samples.as_chunks::<SAMPLE>().0) {
            job.check()?;
            let source = Provenance {
                prompt: request.prompt.clone(),
                seed,
                model_revision: REVISION.into(),
                model_sha256: MODEL_SHA.into(),
                vocab_sha256: VOCAB_SHA.into(),
                rng: "chacha8-rand09-normal05-v1".into(),
                sampler: "mini-pixel-euler-v1".into(),
                steps: STEPS,
                t_stop: STOP as f32,
                guidance_rgb: GUIDANCE,
                guidance_alpha: GUIDANCE,
                provider: self.provider.name().into(),
                runtime: self.runtime.clone(),
                palette: request.palette.clone(),
            };
            sprites.push(Sprite::generated(
                request.palette.clone(),
                quantize(sample, &colors),
                source,
            )?);
        }
        Ok(Candidates {
            sprites,
            unknown_words,
            truncated,
        })
    }
}

fn quantize(sample: &[f32], palette: &[[f32; 3]]) -> Vec<u8> {
    (0..AREA)
        .map(|i| {
            if sample[i + AREA * 3] < 0.0 {
                return 0;
            }
            let pixel = [sample[i], sample[i + AREA], sample[i + AREA * 2]];
            let distance = |color: &[f32; 3]| {
                pixel
                    .iter()
                    .zip(color)
                    .map(|(a, b)| {
                        let delta = a - b;
                        delta * delta
                    })
                    .sum::<f32>()
            };
            let (index, _) = palette
                .iter()
                .enumerate()
                .min_by(|(i, a), (j, b)| distance(a).total_cmp(&distance(b)).then(i.cmp(j)))
                .expect("validated non-empty palette");
            (index + 1) as u8
        })
        .collect()
}

fn checked_file(path: &Path, digest: &str, limit: u64) -> Result<Vec<u8>> {
    let file =
        fs::File::open(path).map_err(|err| Error::Model(format!("{}: {err}", path.display())))?;
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit || format!("{:x}", Sha256::digest(&bytes)) != digest {
        return Err(Error::Model(format!(
            "checksum mismatch: {}",
            path.display()
        )));
    }
    Ok(bytes)
}

fn model_error(error: impl std::fmt::Display) -> Error {
    Error::Model(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{env, path::PathBuf, time::Duration};

    #[test]
    fn quantization_handles_alpha_and_ties() {
        let mut sample = vec![0.0; SAMPLE];
        sample[3 * AREA] = -0.01;
        sample[1] = 1.0;
        let pixels = quantize(&sample, &[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        assert_eq!(pixels[0..4], [0, 2, 1, 1]);
    }

    #[test]
    fn job_checks_cancellation_and_deadline() {
        let cancel = CancellationToken::new();
        let expired = Job {
            cancel: &cancel,
            deadline: Instant::now(),
        };
        assert!(matches!(expired.check(), Err(Error::Timeout)));
        cancel.cancel();
        assert!(matches!(expired.check(), Err(Error::Cancelled)));
    }

    #[test]
    #[ignore = "requires pinned m-p2 files and a local ONNX Runtime library"]
    fn cpu_reference_sampler_parity() {
        let dir = PathBuf::from(env::var_os("PIXELFORGE_TEST_MODEL_DIR").unwrap());
        let lib = PathBuf::from(env::var_os("PIXELFORGE_ORT_LIBRARY").unwrap());
        let mut model = MiniPixel::load(&dir, &lib, Provider::Cpu).unwrap();
        // Same injected NCHW noise and caption as the pinned Python reference.
        let input = (0..SAMPLE)
            .map(|i| ((i % 97) as f32 - 48.0) / 32.0)
            .collect();
        let (ids, _, _) = model.prompt("green slime").unwrap();
        let job = Job {
            cancel: &CancellationToken::new(),
            deadline: Instant::now() + Duration::from_secs(30),
        };
        let output = model.sample(input, ids, &job).unwrap();
        let palette = [
            [16, 23, 31],
            [40, 85, 29],
            [82, 152, 50],
            [167, 219, 80],
            [242, 230, 167],
        ]
        .map(|rgb| rgb.map(|value| value as f32 / 127.5 - 1.0));
        let digest = format!("{:x}", Sha256::digest(quantize(&output, &palette)));
        assert_eq!(
            digest,
            "aa954fe4eec5689b6d917df49d97588e448c4c3faa8981470a419be07376b948"
        );
    }
}
