use std::io::Write;

use crate::{
    Result,
    core::{Palette, Sprite},
};

pub fn indexed(
    out: impl Write,
    width: usize,
    height: usize,
    palette: &Palette,
    indices: &[u8],
) -> Result<()> {
    let mut encoder = png::Encoder::new(out, width as u32, height as u32);
    encoder.set_color(png::ColorType::Indexed);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_palette(
        [0, 0, 0]
            .into_iter()
            .chain(palette.iter().flatten().copied())
            .collect::<Vec<_>>(),
    );
    encoder.set_trns(vec![0]);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(indices)?;
    writer.finish()?;
    Ok(())
}

pub fn preview(sprites: &[(&Sprite, usize)], scale: usize) -> Result<Vec<u8>> {
    let (first, _) = sprites[0];
    let (width, height) = (first.width() * scale, first.height() * scale);
    let gap = 2 * scale;
    let stride = width * sprites.len() + gap * (sprites.len() - 1);
    let mut indices = vec![0; stride * height];
    for (column, &(sprite, frame)) in sprites.iter().enumerate() {
        let native = sprite.compose(frame)?;
        for y in 0..height {
            let start = y * stride + column * (width + gap);
            for x in 0..width {
                indices[start + x] = native[(y / scale) * sprite.width() + x / scale];
            }
        }
    }
    let mut bytes = Vec::new();
    indexed(&mut bytes, stride, height, first.palette(), &indices)?;
    Ok(bytes)
}
