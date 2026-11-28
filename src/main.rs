use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use clap::{Args, Parser, Subcommand};
use pixelforge::{
    Error, Result,
    core::{Palette, Sprite},
    mcp::Server,
    model::{Backend, Generate, Job, MiniPixel, Provider},
    project::Project,
};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

#[derive(Parser)]
#[command(version, about = "Local indexed pixel-art engine")]
struct Cli {
    #[arg(long, global = true, default_value = ".")]
    root: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the MCP server on stdin and stdout.
    Mcp(ModelArgs),
    /// Show the current project.
    Inspect,
    /// Initialize or replace the current sprite.
    Create {
        #[arg(long)]
        revision: u32,
        #[arg(long)]
        width: u16,
        #[arg(long)]
        height: u16,
        #[arg(long, value_parser = parse_palette)]
        palette: PaletteArg,
    },
    /// Generate and save one candidate.
    Generate {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(long)]
        revision: u32,
        #[arg(long)]
        seed: u32,
        #[arg(long, value_parser = parse_palette)]
        palette: PaletteArg,
        prompt: String,
    },
    /// Export a native sprite, sprite sheet and atlas metadata.
    Export {
        #[arg(long)]
        revision: u32,
        #[arg(long, default_value_t = 1)]
        columns: usize,
        name: String,
    },
}

#[derive(Args)]
struct ModelArgs {
    /// Directory from scripts/download-model.sh.
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Absolute path to libonnxruntime.so.
    #[arg(long, env = "PIXELFORGE_ORT_LIBRARY")]
    ort_library: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "cpu")]
    provider: Provider,
    #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u64).range(1..=300))]
    timeout_secs: u64,
}

impl ModelArgs {
    fn backend(&self) -> Result<Option<MiniPixel>> {
        self.model_dir
            .as_ref()
            .map(|dir| {
                let library = self
                    .ort_library
                    .as_ref()
                    .ok_or(Error::Invalid("--ort-library is required with --model-dir"))?;
                MiniPixel::load(dir, library, self.provider)
            })
            .transpose()
    }

    fn timeout(&self) -> Duration {
        Duration::from_secs(self.timeout_secs)
    }
}

#[derive(Clone)]
struct PaletteArg(Palette);

fn parse_palette(input: &str) -> std::result::Result<PaletteArg, String> {
    let entries = input
        .split(',')
        .map(|hex| {
            let hex = hex.trim().trim_start_matches('#');
            if hex.len() != 6 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return Err("palette must be comma-separated RRGGBB values".to_owned());
            }
            let value = u32::from_str_radix(hex, 16).map_err(|err| err.to_string())?;
            Ok([(value >> 16) as u8, (value >> 8) as u8, value as u8])
        })
        .collect::<std::result::Result<_, _>>()?;
    Ok(PaletteArg(entries))
}

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let mut project = Project::open(&cli.root)?;
    let result: Value = match cli.command {
        Command::Mcp(args) => {
            let backend = args
                .backend()?
                .map(|backend| Box::new(backend) as Box<dyn Backend>);
            return Server::new(project, backend, args.timeout())
                .serve_stdio()
                .await;
        }
        Command::Inspect => project.info(),
        Command::Create {
            revision,
            width,
            height,
            palette,
        } => project.replace(revision, Sprite::new(width, height, palette.0)?)?,
        Command::Generate {
            model,
            revision,
            seed,
            palette,
            prompt,
        } => {
            let mut backend = model
                .backend()?
                .ok_or(Error::Invalid("--model-dir is required"))?;
            let job = Job {
                cancel: &CancellationToken::new(),
                deadline: Instant::now() + model.timeout(),
            };
            let mut result = backend.generate(
                Generate {
                    prompt,
                    seed,
                    count: 1,
                    palette: palette.0,
                },
                job,
            )?;
            let sprite = result
                .sprites
                .pop()
                .ok_or(Error::Model("no candidate returned".into()))?;
            let mut saved = project.replace(revision, sprite)?;
            saved["unknown_words"] = serde_json::json!(result.unknown_words);
            saved["prompt_truncated"] = serde_json::json!(result.truncated);
            saved
        }
        Command::Export {
            revision,
            columns,
            name,
        } => project.export(revision, &name, columns)?,
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
