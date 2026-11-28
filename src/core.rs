use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{Error, Result};

pub const MAX_EDGE: u16 = 256;
const MAX_LAYERS: usize = 16;
const MAX_FRAMES: usize = 64;
const MAX_CEL_BYTES: usize = 1_048_576;
const MAX_EDITS: usize = 256;
pub type Palette = Vec<[u8; 3]>;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub prompt: String,
    pub seed: u32,
    pub model_revision: String,
    pub model_sha256: String,
    pub vocab_sha256: String,
    pub rng: String,
    pub sampler: String,
    pub provider: String,
    pub runtime: String,
    pub steps: u8,
    pub guidance_rgb: f32,
    pub guidance_alpha: f32,
    pub t_stop: f32,
    pub palette: Palette,
}

impl Provenance {
    fn valid_for(&self, palette: &Palette) -> bool {
        self.palette == *palette
            && !self.prompt.is_empty()
            && self.prompt.len() <= 256
            && (1..=100).contains(&self.steps)
            && [self.guidance_rgb, self.guidance_alpha]
                .iter()
                .all(|scale| (0.0..=100.0).contains(scale))
            && (0.0..=1.0).contains(&self.t_stop)
            && [
                (&self.model_revision, 128),
                (&self.model_sha256, 64),
                (&self.vocab_sha256, 64),
                (&self.rng, 128),
                (&self.sampler, 128),
                (&self.provider, 128),
                (&self.runtime, 1024),
            ]
            .iter()
            .all(|(value, limit)| !value.is_empty() && value.len() <= *limit)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Layer {
    name: String,
    visible: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    duration_ms: u16,
    cels: Vec<Vec<u8>>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sprite {
    width: u16,
    height: u16,
    palette: Palette,
    layers: Vec<Layer>,
    frames: Vec<Frame>,
    provenance: Option<Provenance>,
}

#[derive(Deserialize)]
#[serde(remote = "Sprite", deny_unknown_fields)]
struct StoredSprite {
    width: u16,
    height: u16,
    palette: Palette,
    layers: Vec<Layer>,
    frames: Vec<Frame>,
    provenance: Option<Provenance>,
}

impl<'de> Deserialize<'de> for Sprite {
    fn deserialize<D: serde::Deserializer<'de>>(input: D) -> std::result::Result<Self, D::Error> {
        let sprite = StoredSprite::deserialize(input)?;
        sprite.validate().map_err(serde::de::Error::custom)?;
        Ok(sprite)
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Edit {
    /// Write consecutive palette indices on one row.
    Run {
        frame: usize,
        layer: usize,
        x: u16,
        y: u16,
        indices: Vec<u8>,
    },
    /// Fill a rectangle; index zero erases.
    Fill {
        frame: usize,
        layer: usize,
        x: u16,
        y: u16,
        width: u16,
        height: u16,
        index: u8,
    },
    /// Translate a cel; pixels outside the canvas are clipped.
    Translate {
        frame: usize,
        layer: usize,
        dx: i16,
        dy: i16,
    },
    /// Mirror a cel across the vertical centerline.
    FlipX {
        frame: usize,
        layer: usize,
    },
    /// Add a visible top layer to every frame.
    AddLayer {
        name: String,
    },
    Visibility {
        layer: usize,
        visible: bool,
    },
    /// Append a copy of a frame.
    DuplicateFrame {
        frame: usize,
        duration_ms: u16,
    },
    Duration {
        frame: usize,
        duration_ms: u16,
    },
}

pub fn validate_palette(palette: &Palette) -> Result<()> {
    if !(1..=255).contains(&palette.len()) {
        return Err(Error::Invalid("palette needs 1–255 opaque RGB colors"));
    }
    Ok(())
}

impl Sprite {
    pub fn new(width: u16, height: u16, palette: Palette) -> Result<Self> {
        let area = dimensions(width, height)?;
        validate_palette(&palette)?;
        Ok(Self {
            width,
            height,
            palette,
            layers: vec![Layer {
                name: "Base".into(),
                visible: true,
            }],
            frames: vec![Frame {
                duration_ms: 100,
                cels: vec![vec![0; area]],
            }],
            provenance: None,
        })
    }

    pub fn generated(palette: Palette, pixels: Vec<u8>, provenance: Provenance) -> Result<Self> {
        let mut sprite = Self::new(16, 16, palette)?;
        sprite.frames[0].cels[0] = pixels;
        sprite.provenance = Some(provenance);
        sprite.validate()?;
        Ok(sprite)
    }

    pub fn validate(&self) -> Result<()> {
        let area = dimensions(self.width, self.height)?;
        validate_palette(&self.palette)?;
        check_size(area, self.layers.len(), self.frames.len())?;
        for layer in &self.layers {
            check_name(&layer.name)?;
        }
        for frame in &self.frames {
            check_duration(frame.duration_ms)?;
            if frame.cels.len() != self.layers.len() {
                return Err(Error::Invalid("cel count does not match layer count"));
            }
            for cel in &frame.cels {
                if cel.len() != area || cel.iter().any(|&i| i as usize > self.palette.len()) {
                    return Err(Error::Invalid("invalid cel dimensions or palette index"));
                }
            }
        }
        if self
            .provenance
            .as_ref()
            .is_some_and(|source| !source.valid_for(&self.palette))
        {
            return Err(Error::Invalid("invalid generation provenance"));
        }
        Ok(())
    }

    pub fn width(&self) -> usize {
        self.width.into()
    }
    pub fn height(&self) -> usize {
        self.height.into()
    }
    pub fn palette(&self) -> &Palette {
        &self.palette
    }
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }
    pub fn duration(&self, frame: usize) -> u16 {
        self.frames[frame].duration_ms
    }

    pub fn summary(&self) -> serde_json::Value {
        serde_json::json!({
            "width": self.width, "height": self.height, "palette": self.palette,
            "layers": self.layers, "durations_ms": self.frames.iter().map(|f| f.duration_ms).collect::<Vec<_>>(),
            "provenance": self.provenance
        })
    }

    pub fn compose(&self, frame: usize) -> Result<Vec<u8>> {
        let frame = get(&self.frames, frame)?;
        let mut output = vec![0; self.width() * self.height()];
        for (layer, cel) in self.layers.iter().zip(&frame.cels) {
            if layer.visible {
                for (out, &index) in output.iter_mut().zip(cel) {
                    if index != 0 {
                        *out = index;
                    }
                }
            }
        }
        Ok(output)
    }

    pub fn edited(&self, operations: &[Edit]) -> Result<Self> {
        if operations.is_empty() || operations.len() > MAX_EDITS {
            return Err(Error::Invalid("batch needs 1–256 operations"));
        }
        let mut next = self.clone();
        for edit in operations {
            next.apply(edit)?;
        }
        Ok(next)
    }

    fn cel_mut(&mut self, frame: usize, layer: usize) -> Result<&mut Vec<u8>> {
        get_mut(&mut get_mut(&mut self.frames, frame)?.cels, layer)
    }

    fn apply(&mut self, edit: &Edit) -> Result<()> {
        let (w, h) = (self.width(), self.height());
        match *edit {
            Edit::Run {
                frame,
                layer,
                x,
                y,
                ref indices,
            } => {
                let (x, y) = (usize::from(x), usize::from(y));
                if y >= h
                    || x >= w
                    || indices.is_empty()
                    || indices.len() > w - x
                    || indices.iter().any(|&i| i as usize > self.palette.len())
                {
                    return Err(Error::Invalid(
                        "run is out of bounds or has an invalid index",
                    ));
                }
                let start = y * w + x;
                self.cel_mut(frame, layer)?[start..start + indices.len()].copy_from_slice(indices);
            }
            Edit::Fill {
                frame,
                layer,
                x,
                y,
                width,
                height,
                index,
            } => {
                let (x, y, width, height) =
                    (x as usize, y as usize, width as usize, height as usize);
                if width == 0
                    || height == 0
                    || x + width > w
                    || y + height > h
                    || index as usize > self.palette.len()
                {
                    return Err(Error::Invalid(
                        "rectangle is out of bounds or has an invalid index",
                    ));
                }
                let cel = self.cel_mut(frame, layer)?;
                for row in y..y + height {
                    cel[row * w + x..row * w + x + width].fill(index);
                }
            }
            Edit::Translate {
                frame,
                layer,
                dx,
                dy,
            } => {
                let cel = self.cel_mut(frame, layer)?;
                let mut shifted = vec![0; w * h];
                for (offset, &index) in cel.iter().enumerate() {
                    let x = (offset % w) as i32 + i32::from(dx);
                    let y = (offset / w) as i32 + i32::from(dy);
                    if (0..w as i32).contains(&x) && (0..h as i32).contains(&y) {
                        shifted[y as usize * w + x as usize] = index;
                    }
                }
                *cel = shifted;
            }
            Edit::FlipX { frame, layer } => {
                for row in self.cel_mut(frame, layer)?.chunks_exact_mut(w) {
                    row.reverse();
                }
            }
            Edit::AddLayer { ref name } => {
                check_name(name)?;
                check_size(w * h, self.layers.len() + 1, self.frames.len())?;
                self.layers.push(Layer {
                    name: name.clone(),
                    visible: true,
                });
                for frame in &mut self.frames {
                    frame.cels.push(vec![0; w * h]);
                }
            }
            Edit::Visibility { layer, visible } => {
                get_mut(&mut self.layers, layer)?.visible = visible
            }
            Edit::DuplicateFrame { frame, duration_ms } => {
                check_duration(duration_ms)?;
                check_size(w * h, self.layers.len(), self.frames.len() + 1)?;
                let mut next = get(&self.frames, frame)?.clone();
                next.duration_ms = duration_ms;
                self.frames.push(next);
            }
            Edit::Duration { frame, duration_ms } => {
                check_duration(duration_ms)?;
                get_mut(&mut self.frames, frame)?.duration_ms = duration_ms;
            }
        }
        Ok(())
    }
}

fn dimensions(w: u16, h: u16) -> Result<usize> {
    if !(1..=MAX_EDGE).contains(&w) || !(1..=MAX_EDGE).contains(&h) {
        return Err(Error::Invalid("canvas dimensions must be 1–256"));
    }
    Ok(usize::from(w) * usize::from(h))
}

fn check_size(area: usize, layers: usize, frames: usize) -> Result<()> {
    if !(1..=MAX_LAYERS).contains(&layers)
        || !(1..=MAX_FRAMES).contains(&frames)
        || area * layers * frames > MAX_CEL_BYTES
    {
        return Err(Error::Invalid("frame, layer, or total cel limit exceeded"));
    }
    Ok(())
}

fn check_name(name: &str) -> Result<()> {
    if name.trim().is_empty() || name.len() > 64 || name.chars().any(char::is_control) {
        return Err(Error::Invalid(
            "layer name must be 1–64 bytes without control characters",
        ));
    }
    Ok(())
}

fn check_duration(duration: u16) -> Result<()> {
    if !(1..=10_000).contains(&duration) {
        return Err(Error::Invalid("frame duration must be 1–10000 ms"));
    }
    Ok(())
}

fn get<T>(list: &[T], index: usize) -> Result<&T> {
    list.get(index)
        .ok_or(Error::Invalid("frame or layer does not exist"))
}

fn get_mut<T>(list: &mut [T], index: usize) -> Result<&mut T> {
    list.get_mut(index)
        .ok_or(Error::Invalid("frame or layer does not exist"))
}
