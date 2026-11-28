use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use rmcp::{
    RoleServer, ServerHandler, ServiceExt,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{CallToolResult, ContentBlock, ServerCapabilities, ServerConfig},
    service::RequestContext,
    tool, tool_handler, tool_router,
    transport::{async_rw::AsyncRwTransport, io::stdio_pipes},
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::{
    Error, Result as ToolResult,
    core::{Edit, Palette, Sprite},
    model::{Backend, Candidates, Generate, Job},
    png_io,
    project::Project,
};

#[derive(Clone)]
pub struct Server {
    tool_router: ToolRouter<Self>,
    state: Arc<Mutex<State>>,
    backend: Option<Arc<Mutex<Box<dyn Backend>>>>,
    generation_slot: Arc<Semaphore>,
    timeout: Duration,
}

struct State {
    project: Project,
    candidates: Option<(String, Vec<Sprite>)>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Create {
    expected_revision: u32,
    width: u16,
    height: u16,
    /// Opaque RGB entries, starting at index 1.
    palette: Palette,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Select {
    expected_revision: u32,
    generation_id: String,
    index: usize,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct EditBatch {
    expected_revision: u32,
    operations: Vec<Edit>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct History {
    expected_revision: u32,
    /// False undoes; true redoes.
    redo: bool,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Preview {
    frame: usize,
    /// Integer zoom, output at most 512 pixels on either edge.
    scale: usize,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Export {
    expected_revision: u32,
    /// A new export ID; letters, digits, hyphens and underscores only.
    name: String,
    columns: usize,
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for Server {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "One indexed sprite per project. Index 0 erases. Frames and layers are zero-based. \
                 Call project_status for the current revision before writing.",
        )
    }
}

#[tool_router(router = tool_router)]
impl Server {
    pub fn new(project: Project, backend: Option<Box<dyn Backend>>, timeout: Duration) -> Self {
        Self {
            tool_router: Self::tool_router(),
            state: Arc::new(Mutex::new(State {
                project,
                candidates: None,
            })),
            backend: backend.map(|backend| Arc::new(Mutex::new(backend))),
            generation_slot: Arc::new(Semaphore::new(1)),
            timeout,
        }
    }

    pub async fn serve_stdio(self) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let (input, output) = stdio_pipes();
        self.serve(AsyncRwTransport::new(input, output).with_max_line_length(262_144))
            .await?
            .waiting()
            .await?;
        Ok(())
    }

    #[tool(description = "Get project revision, palette, layer names and frame durations.")]
    async fn project_status(&self) -> CallToolResult {
        structured(self.with_state(|state| {
            let mut info = state.project.info();
            info["generation_available"] = json!(self.backend.is_some());
            Ok(info)
        }))
    }

    #[tool(description = "Replace current sprite with a blank indexed canvas.")]
    async fn create_sprite(&self, Parameters(args): Parameters<Create>) -> CallToolResult {
        structured(self.with_state(|state| {
            state.project.replace(
                args.expected_revision,
                Sprite::new(args.width, args.height, args.palette)?,
            )
        }))
    }

    #[tool(
        description = "Generate 1–4 native 16×16 sprites in a locked palette. Returns a contact sheet."
    )]
    async fn generate_candidates(
        &self,
        Parameters(args): Parameters<Generate>,
        context: RequestContext<RoleServer>,
    ) -> CallToolResult {
        image_result(self.generate(args, &context.ct).await)
    }

    #[tool(description = "Save a candidate from the latest contact sheet as the project sprite.")]
    async fn select_candidate(&self, Parameters(args): Parameters<Select>) -> CallToolResult {
        structured(self.with_state(|state| {
            let (id, candidates) = state
                .candidates
                .as_ref()
                .ok_or(Error::Invalid("generate candidates first"))?;
            if *id != args.generation_id {
                return Err(Error::Invalid("candidate set is no longer current"));
            }
            let sprite = candidates
                .get(args.index)
                .ok_or(Error::Invalid("candidate index out of range"))?;
            state
                .project
                .replace(args.expected_revision, sprite.clone())
        }))
    }

    #[tool(description = "Apply one atomic batch of 1–256 integer-coordinate edits.")]
    async fn edit_sprite(&self, Parameters(args): Parameters<EditBatch>) -> CallToolResult {
        structured(
            self.with_state(|state| state.project.edit(args.expected_revision, &args.operations)),
        )
    }

    #[tool(description = "Undo or redo one saved edit in the current server session.")]
    async fn edit_history(&self, Parameters(args): Parameters<History>) -> CallToolResult {
        structured(
            self.with_state(|state| state.project.history(args.expected_revision, args.redo)),
        )
    }

    #[tool(description = "Show one composited frame as a nearest-neighbor PNG.")]
    async fn preview_sprite(&self, Parameters(args): Parameters<Preview>) -> CallToolResult {
        image_result(self.with_state(|state| state.project.pixel_preview(args.frame, args.scale)))
    }

    #[tool(description = "Validate canvas, palette indices, layer/cel bounds and frame durations.")]
    async fn validate_sprite(&self) -> CallToolResult {
        structured(self.with_state(|state| {
            let sprite = state.project.sprite()?;
            sprite.validate()?;
            Ok(json!({"valid": true, "revision": state.project.info()["revision"], "frames": sprite.frame_count()}))
        }))
    }

    #[tool(
        description = "Save indexed sprite.png, sheet.png and atlas.json under a new export ID."
    )]
    async fn export_sprite(&self, Parameters(args): Parameters<Export>) -> CallToolResult {
        structured(self.with_state(|state| {
            state
                .project
                .export(args.expected_revision, &args.name, args.columns)
        }))
    }
}

impl Server {
    fn with_state<T>(&self, operation: impl FnOnce(&mut State) -> ToolResult<T>) -> ToolResult<T> {
        let mut state = self.state.lock().map_err(|_| Error::Busy)?;
        operation(&mut state)
    }

    async fn generate(
        &self,
        args: Generate,
        request_cancel: &CancellationToken,
    ) -> ToolResult<(Value, Vec<u8>)> {
        let backend = self
            .backend
            .clone()
            .ok_or(Error::Invalid("model is not configured"))?;
        let permit = self
            .generation_slot
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::Busy)?;
        let permit = Arc::new(permit);
        let worker_permit = Arc::clone(&permit);
        let cancel = request_cancel.child_token();
        let _cancel_on_drop = cancel.clone().drop_guard();
        let worker_token = cancel.clone();
        let deadline = Instant::now() + self.timeout;
        let worker = tokio::task::spawn_blocking(move || {
            // Keep the permit until this blocking call exits, even when the request times out.
            let _permit = worker_permit;
            let mut model = backend.lock().map_err(|_| Error::Busy)?;
            model.generate(
                args,
                Job {
                    cancel: &worker_token,
                    deadline,
                },
            )
        });
        let Candidates {
            sprites,
            unknown_words,
            truncated,
        } = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(Error::Cancelled),
            _ = tokio::time::sleep_until(deadline.into()) => return Err(Error::Timeout),
            result = worker => result.map_err(|_| Error::Model("generation worker failed".into()))??,
        };
        let job = Job {
            cancel: &cancel,
            deadline,
        };
        job.check()?;
        if !(1..=4).contains(&sprites.len())
            || sprites.iter().any(|sprite| {
                sprite.width() != 16
                    || sprite.height() != 16
                    || sprite.palette() != sprites[0].palette()
            })
        {
            return Err(Error::Model("invalid candidate batch".into()));
        }
        let views = sprites.iter().map(|sprite| (sprite, 0)).collect::<Vec<_>>();
        let preview = png_io::preview(&views, 6)?;
        let published = self.with_state(|state| {
            job.check()?;
            let id = format!("{:032x}", rand::random::<u128>());
            let info = json!({
                "generation_id": id, "count": sprites.len(), "order": "left to right, index starts at 0",
                "unknown_words": unknown_words, "prompt_truncated": truncated
            });
            state.candidates = Some((id, sprites));
            Ok((info, preview))
        });
        drop(permit);
        published
    }
}

fn structured(result: ToolResult<Value>) -> CallToolResult {
    match result {
        Ok(value) => CallToolResult::structured(value),
        Err(error) => tool_error(error),
    }
}

fn image_result(result: ToolResult<(Value, Vec<u8>)>) -> CallToolResult {
    match result {
        Ok((value, bytes)) => {
            let mut response = CallToolResult::structured(value);
            response
                .content
                .push(ContentBlock::image(STANDARD.encode(bytes), "image/png"));
            response
        }
        Err(error) => tool_error(error),
    }
}

fn tool_error(error: Error) -> CallToolResult {
    let message = match &error {
        Error::Io(io) => format!("filesystem operation failed: {}", io.kind()),
        Error::Model(_) => "ONNX generation failed".into(),
        _ => error.to_string(),
    };
    CallToolResult::structured_error(json!({"code": error.code(), "message": message}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::Notify;

    struct UntilStopped(Arc<Notify>);

    impl Backend for UntilStopped {
        fn generate(&mut self, _: Generate, job: Job<'_>) -> ToolResult<Candidates> {
            self.0.notify_one();
            loop {
                job.check()?;
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    fn request() -> Generate {
        Generate {
            prompt: "green slime".into(),
            seed: 0,
            count: 1,
            palette: vec![[0; 3]],
        }
    }

    #[tokio::test]
    async fn cancelled_job_publishes_nothing_and_concurrent_job_is_rejected() {
        let root = tempfile::tempdir().unwrap();
        let started = Arc::new(Notify::new());
        let server = Server::new(
            Project::open(root.path()).unwrap(),
            Some(Box::new(UntilStopped(started.clone()))),
            Duration::from_secs(3),
        );
        let cancel = CancellationToken::new();
        let (result, ()) = tokio::join!(server.generate(request(), &cancel), async {
            started.notified().await;
            assert!(matches!(
                server.generate(request(), &CancellationToken::new()).await,
                Err(Error::Busy)
            ));
            cancel.cancel();
        });
        assert!(matches!(result, Err(Error::Cancelled)));
        assert!(server.state.lock().unwrap().candidates.is_none());
    }

    #[tokio::test]
    async fn timed_out_job_publishes_nothing() {
        let root = tempfile::tempdir().unwrap();
        let server = Server::new(
            Project::open(root.path()).unwrap(),
            Some(Box::new(UntilStopped(Arc::new(Notify::new())))),
            Duration::from_millis(20),
        );
        assert!(matches!(
            server.generate(request(), &CancellationToken::new()).await,
            Err(Error::Timeout)
        ));
        assert!(server.state.lock().unwrap().candidates.is_none());
    }
}
