use std::{
    fs::{File, TryLockError},
    io::{self, Read, Write},
    path::Path,
};

use cap_fs_ext::{DirExt, FollowSymlinks, OpenOptionsFollowExt};
use cap_std::{
    ambient_authority,
    fs::{Dir, OpenOptions, OpenOptionsExt},
};
use rustix::fs::{Mode, OFlags, RenameFlags, openat, renameat_with};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    Error, Result,
    core::{Edit, Sprite},
    png_io,
};

const MAX_PROJECT_BYTES: u64 = 5 * 1024 * 1024;
const HISTORY: usize = 8;
const SNAPSHOT_PATH: &str = "project.json";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    version: u16,
    revision: u32,
    sprite: Option<Sprite>,
}

pub struct Project {
    root: Dir,
    _lock: File,
    snapshot: Snapshot,
    undo: Vec<Option<Sprite>>,
    redo: Vec<Option<Sprite>>,
}

impl Project {
    pub fn open(path: &Path) -> Result<Self> {
        let root = Dir::open_ambient_dir(path, ambient_authority())?;
        let lock = directory_file(&root)?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Err(Error::Busy),
            Err(TryLockError::Error(err)) => return Err(err.into()),
        }
        let snapshot = match root.open_with(
            SNAPSHOT_PATH,
            OpenOptions::new()
                .read(true)
                .follow(FollowSymlinks::No)
                .custom_flags(OFlags::NONBLOCK.bits() as i32),
        ) {
            Ok(file) => {
                if !file.metadata()?.is_file() {
                    return Err(Error::Invalid("project snapshot must be a regular file"));
                }
                let mut bytes = Vec::new();
                file.take(MAX_PROJECT_BYTES + 1).read_to_end(&mut bytes)?;
                if bytes.len() as u64 > MAX_PROJECT_BYTES {
                    return Err(Error::Invalid("project snapshot exceeds the byte limit"));
                }
                let snapshot: Snapshot = serde_json::from_slice(&bytes)?;
                if snapshot.version != 1 {
                    return Err(Error::Invalid("unsupported snapshot version"));
                }
                snapshot
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => Snapshot {
                version: 1,
                revision: 0,
                sprite: None,
            },
            Err(err) => return Err(err.into()),
        };
        Ok(Self {
            root,
            _lock: lock,
            snapshot,
            undo: Vec::new(),
            redo: Vec::new(),
        })
    }

    pub fn info(&self) -> Value {
        json!({
            "revision": self.snapshot.revision,
            "sprite": self.snapshot.sprite.as_ref().map(Sprite::summary),
            "can_undo": !self.undo.is_empty(), "can_redo": !self.redo.is_empty()
        })
    }

    pub fn sprite(&self) -> Result<&Sprite> {
        self.snapshot.sprite.as_ref().ok_or(Error::Empty)
    }

    pub fn replace(&mut self, revision: u32, sprite: Sprite) -> Result<Value> {
        let old = self.commit(revision, Some(sprite))?;
        push_history(&mut self.undo, old);
        self.redo.clear();
        Ok(self.info())
    }

    pub fn edit(&mut self, revision: u32, operations: &[Edit]) -> Result<Value> {
        self.check_revision(revision)?;
        let next = self.sprite()?.edited(operations)?;
        self.replace(revision, next)
    }

    pub fn history(&mut self, revision: u32, redo: bool) -> Result<Value> {
        self.check_revision(revision)?;
        let stack = if redo { &self.redo } else { &self.undo };
        let next = stack
            .last()
            .ok_or(Error::Invalid("no history in this direction"))?
            .clone();
        let old = self.commit(revision, next)?;
        if redo {
            self.redo.pop();
            push_history(&mut self.undo, old);
        } else {
            self.undo.pop();
            push_history(&mut self.redo, old);
        }
        Ok(self.info())
    }

    pub fn pixel_preview(&self, frame: usize, scale: usize) -> Result<(Value, Vec<u8>)> {
        let sprite = self.sprite()?;
        let max_scale = 512 / sprite.width().max(sprite.height());
        if scale == 0 || scale > max_scale || scale > 16 {
            return Err(Error::Invalid(
                "preview scale must be 1–16 with an output edge at most 512",
            ));
        }
        Ok((self.info(), png_io::preview(&[(sprite, frame)], scale)?))
    }

    pub fn export(&self, revision: u32, name: &str, columns: usize) -> Result<Value> {
        self.check_revision(revision)?;
        if name.is_empty()
            || name.len() > 48
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        {
            return Err(Error::Invalid(
                "export name must use 1–48 letters, digits, hyphens or underscores",
            ));
        }
        let sprite = self.sprite()?;
        sprite.validate()?;
        if !(1..=sprite.frame_count()).contains(&columns) {
            return Err(Error::Invalid(
                "columns must be between 1 and the frame count",
            ));
        }
        let folder = format!("export-{name}");
        match self.root.symlink_metadata(&folder) {
            Ok(_) => return Err(Error::Invalid("export name already exists")),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        let w = sprite.width();
        let h = sprite.height();
        let width = w * columns;
        let height = h * sprite.frame_count().div_ceil(columns);
        let mut sheet = vec![0; width * height];
        let mut frames = Vec::new();
        for i in 0..sprite.frame_count() {
            let pixels = sprite.compose(i)?;
            let x = i % columns * w;
            let y = i / columns * h;
            for (offset, row) in pixels.chunks_exact(w).enumerate() {
                let start = (y + offset) * width + x;
                sheet[start..start + w].copy_from_slice(row);
            }
            frames.push(json!({"x": x, "y": y, "w": w, "h": h, "duration_ms": sprite.duration(i)}));
        }
        let atlas = json!({
            "version": 1, "image": "sheet.png", "width": width, "height": height,
            "sprite_width": w, "sprite_height": h, "frames": frames,
            "project_revision": revision
        });
        let stage = pending_name();
        self.root.create_dir(&stage)?;
        let write_export = || -> Result<()> {
            let staging = self.root.open_dir_nofollow(&stage)?;
            let frame_file = create(&staging, "sprite.png")?;
            png_io::indexed(&frame_file, w, h, sprite.palette(), &sprite.compose(0)?)?;
            frame_file.sync_all()?;
            let sheet_file = create(&staging, "sheet.png")?;
            png_io::indexed(&sheet_file, width, height, sprite.palette(), &sheet)?;
            sheet_file.sync_all()?;
            let mut atlas_file = create(&staging, "atlas.json")?;
            serde_json::to_writer(&mut atlas_file, &atlas)?;
            atlas_file.sync_all()?;
            sync_dir(&staging)?;
            renameat_with(
                &self.root,
                &stage,
                &self.root,
                &folder,
                RenameFlags::NOREPLACE,
            )
            .map_err(io::Error::from)?;
            sync_dir(&self.root)?;
            Ok(())
        };
        if let Err(err) = write_export() {
            if let Ok(staging) = self.root.open_dir_nofollow(&stage) {
                for name in ["sprite.png", "sheet.png", "atlas.json"] {
                    let _ = staging.remove_file(name);
                }
                let _ = self.root.remove_dir(&stage);
            }
            return Err(err);
        }
        Ok(
            json!({"directory": folder, "files": ["sprite.png", "sheet.png", "atlas.json"], "frames": frames.len()}),
        )
    }

    fn check_revision(&self, revision: u32) -> Result<()> {
        if revision != self.snapshot.revision {
            return Err(Error::Conflict);
        }
        Ok(())
    }

    fn commit(&mut self, revision: u32, sprite: Option<Sprite>) -> Result<Option<Sprite>> {
        self.check_revision(revision)?;
        let next = Snapshot {
            version: 1,
            revision: revision
                .checked_add(1)
                .ok_or(Error::Invalid("revision exhausted"))?,
            sprite,
        };
        let bytes = serde_json::to_vec(&next)?;
        if bytes.len() as u64 > MAX_PROJECT_BYTES {
            return Err(Error::Invalid("project snapshot exceeds the byte limit"));
        }
        let stage = pending_name();
        let mut file = create(&self.root, &stage)?;
        let published = (|| -> Result<()> {
            file.write_all(&bytes)?;
            file.sync_all()?;
            self.root.rename(&stage, &self.root, SNAPSHOT_PATH)?;
            Ok(())
        })();
        if let Err(err) = published {
            let _ = self.root.remove_file(&stage);
            return Err(err);
        }
        // The rename has committed; keep memory consistent even if directory sync fails.
        let old = std::mem::replace(&mut self.snapshot, next);
        if let Err(error) = sync_dir(&self.root) {
            self.undo.clear();
            self.redo.clear();
            return Err(error.into());
        }
        Ok(old.sprite)
    }
}

fn create(dir: &Dir, name: &str) -> io::Result<cap_std::fs::File> {
    dir.open_with(name, OpenOptions::new().write(true).create_new(true))
}

fn sync_dir(dir: &Dir) -> io::Result<()> {
    directory_file(dir)?.sync_all()
}

fn directory_file(dir: &Dir) -> io::Result<File> {
    // cap-std directory handles may use O_PATH; flock and fsync need a real fd.
    openat(
        dir,
        ".",
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map(File::from)
    .map_err(io::Error::from)
}

fn pending_name() -> String {
    format!(".pending-{:016x}", rand::random::<u64>())
}

fn push_history(stack: &mut Vec<Option<Sprite>>, snapshot: Option<Sprite>) {
    if stack.len() == HISTORY {
        stack.remove(0);
    }
    stack.push(snapshot);
}
