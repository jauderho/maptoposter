//! PNG file: 8-bit RGB, an optional tEXt "Software" chunk, pHYs at the dpi,
//! the IDAT parts of `idat::encode` (the encoder that the Python extension in
//! native/ also uses), IEND. The chunks are those of
//! maptoposter/render/png.py, in the same order.

use std::io::Write;

use thiserror::Error;

use crate::idat::{self, IdatError};

/// zlib level of the poster PNGs (maptoposter.render.png PNG_COMPRESS_LEVEL).
pub const COMPRESS_LEVEL: u32 = 1;

const SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

#[derive(Debug, Error)]
pub enum PngError {
    #[error("cannot encode the image: {0}")]
    Input(IdatError),
    #[error("PNG encoder failed: {0}")]
    Encoder(IdatError),
    #[error("PNG chunk of {0} bytes is too large")]
    ChunkTooLarge(usize),
    #[error("cannot write the PNG file: {0}")]
    Io(#[from] std::io::Error),
}

fn chunk(out: &mut impl Write, kind: &[u8; 4], data: &[u8]) -> Result<(), PngError> {
    let len = u32::try_from(data.len()).map_err(|_| PngError::ChunkTooLarge(data.len()))?;
    out.write_all(&len.to_be_bytes())?;
    out.write_all(kind)?;
    out.write_all(data)?;
    let crc = zlib_rs::crc32::crc32(zlib_rs::crc32::crc32(0, kind), data);
    out.write_all(&crc.to_be_bytes())?;
    Ok(())
}

/// The IDAT parts (compressed RGB scanlines) of an RGBA buffer; alpha is dropped.
pub fn encode(
    rgba: &[u8],
    width: u32,
    height: u32,
    threads: usize,
) -> Result<Vec<Vec<u8>>, PngError> {
    idat::encode(rgba, width, height, COMPRESS_LEVEL, threads).map_err(|e| {
        if e.is_invalid_input() {
            PngError::Input(e)
        } else {
            PngError::Encoder(e)
        }
    })
}

/// The PNG file bytes around the IDAT parts.
pub fn file_bytes(
    parts: &[Vec<u8>],
    width: u32,
    height: u32,
    dpi: f64,
) -> Result<Vec<u8>, PngError> {
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.len() + 12).sum::<usize>() + 64);
    write(&mut out, parts, width, height, dpi, None)?;
    Ok(out)
}

/// Write the PNG file around the IDAT parts. `software`: the text of a tEXt
/// chunk with the keyword "Software" (Latin-1 bytes), as png.py writes it.
pub fn write(
    out: &mut impl Write,
    parts: &[Vec<u8>],
    width: u32,
    height: u32,
    dpi: f64,
    software: Option<&[u8]>,
) -> Result<(), PngError> {
    out.write_all(SIGNATURE)?;
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB, deflate, adaptive filters, no interlace.
    chunk(out, b"IHDR", &ihdr)?;
    if let Some(text) = software {
        chunk(out, b"tEXt", &[b"Software\0", text].concat())?;
    }
    // Same rounding as Pillow's (and png.py's) pHYs chunk; unit 1: per meter.
    let ppm = (dpi / 0.0254 + 0.5) as u32;
    let mut phys = Vec::with_capacity(9);
    phys.extend_from_slice(&ppm.to_be_bytes());
    phys.extend_from_slice(&ppm.to_be_bytes());
    phys.push(1);
    chunk(out, b"pHYs", &phys)?;
    for part in parts {
        chunk(out, b"IDAT", part)?;
    }
    chunk(out, b"IEND", &[])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_to_the_rgb_pixels() {
        let (w, h) = (7_u32, 5_u32);
        let rgba: Vec<u8> = (0..w * h * 4).map(|i| (i * 37 % 251) as u8).collect();
        let parts = encode(&rgba, w, h, 2).unwrap();
        let bytes = file_bytes(&parts, w, h, 300.0).unwrap();
        let decoder = ::png::Decoder::new(std::io::Cursor::new(bytes.as_slice()));
        let mut reader = decoder.read_info().unwrap();
        let info = reader.info();
        assert_eq!((info.width, info.height), (w, h));
        assert_eq!(info.color_type, ::png::ColorType::Rgb);
        assert_eq!(info.bit_depth, ::png::BitDepth::Eight);
        let dims = info.pixel_dims.unwrap();
        assert_eq!(
            (dims.xppu, dims.yppu, dims.unit),
            (11_811, 11_811, ::png::Unit::Meter)
        );
        let mut out = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut out).unwrap();
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        assert_eq!(out, rgb);
    }

    #[test]
    fn iend_crc_is_the_known_value() {
        let mut out = Vec::new();
        chunk(&mut out, b"IEND", &[]).unwrap();
        assert_eq!(
            out,
            [0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82]
        );
    }
}
