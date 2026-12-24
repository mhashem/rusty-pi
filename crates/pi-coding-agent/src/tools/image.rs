//! Recognising images and shrinking them to what providers accept.

use std::io::Cursor;

use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use image::{
    DynamicImage, GenericImageView, ImageFormat, ImageReader, codecs::jpeg::JpegEncoder, imageops::FilterType,
};
use pi_ai::Content;

const MAX_SIDE: u32 = 2000;
/// Base64 bytes. Anthropic's limit is 5 MB.
const MAX_ENCODED: usize = 4_718_592;

/// The type of an image, judged by its first bytes. File names lie.
pub(crate) fn detect(bytes: &[u8]) -> Option<&'static str> {
    match bytes {
        [0x89, b'P', b'N', b'G', ..] => Some("image/png"),
        [0xff, 0xd8, 0xff, ..] => Some("image/jpeg"),
        [b'G', b'I', b'F', b'8', ..] => Some("image/gif"),
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] => Some("image/webp"),
        [b'B', b'M', _, _, _, _, 0, 0, 0, 0, ..] => Some("image/bmp"),
        _ => None,
    }
}

/// An image block, plus a note when the size changed so the model can scale coordinates.
pub(crate) fn prepare(bytes: &[u8], mime_type: &str) -> Result<(Content, Option<String>), String> {
    let block = |bytes: &[u8], mime_type: &str| Content::Image {
        data: BASE64_STANDARD.encode(bytes),
        mime_type: mime_type.to_owned(),
    };
    let reader =
        ImageReader::new(Cursor::new(bytes)).with_guessed_format().map_err(|error| error.to_string())?;
    let (width, height) =
        reader.into_dimensions().map_err(|error| format!("The image is damaged: {error}"))?;
    let fits = width <= MAX_SIDE && height <= MAX_SIDE && bytes.len().div_ceil(3) * 4 <= MAX_ENCODED;
    if fits && mime_type != "image/bmp" {
        return Ok((block(bytes, mime_type), None));
    }
    let original =
        image::load_from_memory(bytes).map_err(|error| format!("The image is damaged: {error}"))?;
    let mut side = MAX_SIDE;
    loop {
        let picture = if width > side || height > side {
            original.resize(side, side, FilterType::Triangle)
        } else {
            original.clone()
        };
        let (encoded, mime_type) = encode(&picture)?;
        if encoded.len().div_ceil(3) * 4 <= MAX_ENCODED {
            let (new_width, new_height) = picture.dimensions();
            let note = (new_width != width).then(|| {
                format!("Scaled down from {width}x{height} to {new_width}x{new_height}. Multiply coordinates by {:.2} for the original.", f64::from(width) / f64::from(new_width))
            });
            return Ok((block(&encoded, mime_type), note));
        }
        side = side * 3 / 4;
        if side < 100 {
            return Err("The image is too large".into());
        }
    }
}

/// PNG keeps screenshots sharp. JPEG is used when it is much smaller, unless there is transparency.
fn encode(picture: &DynamicImage) -> Result<(Vec<u8>, &'static str), String> {
    let failed = |error: image::ImageError| error.to_string();
    let mut png = Vec::new();
    picture.write_to(&mut Cursor::new(&mut png), ImageFormat::Png).map_err(failed)?;
    if picture.color().has_alpha() && png.len() * 4 / 3 <= MAX_ENCODED {
        return Ok((png, "image/png"));
    }
    let mut jpeg = Vec::new();
    picture.to_rgb8().write_with_encoder(JpegEncoder::new_with_quality(&mut jpeg, 80)).map_err(failed)?;
    Ok(if jpeg.len() * 2 < png.len() { (jpeg, "image/jpeg") } else { (png, "image/png") })
}
