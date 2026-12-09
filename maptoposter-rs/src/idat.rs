//! PNG IDAT data: the zlib stream of 8-bit RGB scanlines with filter type 0.
//!
//! The RGBA rows are cut into chunks of about `CHUNK_BYTES`. Each chunk is
//! converted to RGB scanlines and compressed on its own as a raw deflate
//! segment that ends with a sync flush (the last chunk: finish), so the
//! segments put one after the other make one deflate stream. The zlib header
//! goes before the segments and the Adler-32 of all scanlines (the chunk
//! checksums combined) after them. Only the chunks in work hold RGB data, never
//! the full image. The chunks do not depend on the thread count, so the output
//! bytes are the same for each thread count.
//!
//! `encode` compresses a whole RGBA image (matplotlib's canvas). The native
//! poster renderer (render.rs, coverage.rs) never holds a whole image: it
//! renders the rows of each chunk of `chunk_rows`, compresses them with
//! `compress_rows` and puts the segments together with `assemble`.

use flate2::{Compress, Compression, FlushCompress, Status};
use rayon::prelude::*;
use thiserror::Error;
use zlib_rs::adler32::{adler32, adler32_combine};

/// The highest zlib compression level.
pub const MAX_LEVEL: u32 = 9;

/// RGBA bytes per chunk (rounded down to whole rows, at least one row).
pub const CHUNK_BYTES: usize = 2 << 20;

/// Width and height must be at most 2^31 - 1 (PNG specification).
const MAX_DIMENSION: u32 = i32::MAX as u32;

/// An input that cannot be encoded, or a failure in the encoder.
#[derive(Debug, Error)]
pub enum IdatError {
    #[error("image size must be at least 1x1, got {width}x{height}")]
    Empty { width: u32, height: u32 },
    #[error("image size must be at most {MAX_DIMENSION} per side, got {width}x{height}")]
    TooLarge { width: u32, height: u32 },
    #[error("buffer is {actual} bytes, expected {expected} ({width}x{height} RGBA)")]
    BufferLength {
        actual: usize,
        expected: usize,
        width: u32,
        height: u32,
    },
    #[error("compression level must be 0 to {MAX_LEVEL}, got {0}")]
    Level(u32),
    #[error("thread count must be at least 1")]
    Threads,
    #[error("deflate failed: {0}")]
    Deflate(#[from] flate2::CompressError),
    #[error("cannot start the thread pool: {0}")]
    ThreadPool(#[from] rayon::ThreadPoolBuildError),
}

impl IdatError {
    /// True for a bad argument, false for a failure in the encoder.
    #[must_use]
    pub fn is_invalid_input(&self) -> bool {
        !matches!(self, Self::Deflate(_) | Self::ThreadPool(_))
    }
}

/// One compressed chunk: its deflate segment, the Adler-32 and the length of its scanlines.
#[derive(Debug)]
pub struct Segment {
    deflate: Vec<u8>,
    adler: u32,
    scanlines_len: u64,
}

/// The zlib stream of the RGB scanlines (filter type 0) of `rgba`, as one part per row chunk.
///
/// The parts put one after the other are the zlib stream.
///
/// `rgba` holds `height` rows of `width` RGBA pixels. The alpha bytes are
/// dropped. `threads` chunks are compressed at the same time.
pub fn encode(
    rgba: &[u8],
    width: u32,
    height: u32,
    level: u32,
    threads: usize,
) -> Result<Vec<Vec<u8>>, IdatError> {
    encode_in_chunks(rgba, width, height, level, threads, CHUNK_BYTES)
}

/// `encode` with chunks of `chunk_bytes` of RGBA rows (tests use small chunks).
pub(crate) fn encode_in_chunks(
    rgba: &[u8],
    width: u32,
    height: u32,
    level: u32,
    threads: usize,
    chunk_bytes: usize,
) -> Result<Vec<Vec<u8>>, IdatError> {
    if width == 0 || height == 0 {
        return Err(IdatError::Empty { width, height });
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(IdatError::TooLarge { width, height });
    }
    let row_bytes = width as usize * 4;
    let expected = row_bytes
        .checked_mul(height as usize)
        .ok_or(IdatError::TooLarge { width, height })?;
    if rgba.len() != expected {
        return Err(IdatError::BufferLength {
            actual: rgba.len(),
            expected,
            width,
            height,
        });
    }
    if level > MAX_LEVEL {
        return Err(IdatError::Level(level));
    }
    if threads == 0 {
        return Err(IdatError::Threads);
    }

    let chunks: Vec<&[u8]> = rgba
        .chunks(rows_per_chunk(width, chunk_bytes) as usize * row_bytes)
        .collect();
    let last = chunks.len() - 1;
    let compression = Compression::new(level);
    let compress = |(index, chunk): (usize, &[u8])| {
        compress_chunk(chunk, width as usize, compression, index == last)
    };
    let segments = if threads == 1 || chunks.len() == 1 {
        chunks
            .into_iter()
            .enumerate()
            .map(compress)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.min(chunks.len()))
            .build()?;
        pool.install(|| {
            chunks
                .into_par_iter()
                .enumerate()
                .map(compress)
                .collect::<Result<Vec<_>, _>>()
        })?
    };
    assemble(segments, level)
}

/// Rows of each chunk of an image `width` pixels wide (`chunk_bytes` of RGBA, at least one row).
fn rows_per_chunk(width: u32, chunk_bytes: usize) -> u32 {
    u32::try_from((chunk_bytes / (width as usize * 4).max(1)).max(1)).unwrap_or(u32::MAX)
}

/// Top row and row count of each chunk of a `width` x `height` image cut
/// into chunks of `chunk_bytes` (`CHUNK_BYTES` for `encode`). A caller that
/// renders these rows itself, compresses each chunk with `compress_rows` and
/// puts the segments together with `assemble` gets the parts of `encode`,
/// byte for byte. No chunk for a height of 0.
#[must_use]
pub fn chunk_rows(width: u32, height: u32, chunk_bytes: usize) -> Vec<(u32, u32)> {
    let per = rows_per_chunk(width, chunk_bytes);
    (0..height)
        .step_by(per as usize)
        .map(|top| (top, per.min(height - top)))
        .collect()
}

/// The segment of the RGBA rows of one chunk of `chunk_rows` (`last`: the last chunk).
pub fn compress_rows(
    rgba: &[u8],
    width: u32,
    level: u32,
    last: bool,
) -> Result<Segment, IdatError> {
    if level > MAX_LEVEL {
        return Err(IdatError::Level(level));
    }
    if width == 0 || rgba.is_empty() || !rgba.len().is_multiple_of(width as usize * 4) {
        return Err(IdatError::BufferLength {
            actual: rgba.len(),
            expected: width as usize * 4,
            width,
            height: 1,
        });
    }
    compress_chunk(rgba, width as usize, Compression::new(level), last)
}

/// The parts of the zlib stream (one per chunk) from the segments of all
/// chunks in row order: the zlib header before the first, the Adler-32 of
/// all scanlines after the last.
pub fn assemble(segments: Vec<Segment>, level: u32) -> Result<Vec<Vec<u8>>, IdatError> {
    let Some(first) = segments.first() else {
        return Err(IdatError::Empty {
            width: 0,
            height: 0,
        });
    };
    let adler = segments.iter().skip(1).fold(first.adler, |adler, segment| {
        adler32_combine(adler, segment.adler, segment.scanlines_len)
    });
    let mut parts: Vec<Vec<u8>> = segments
        .into_iter()
        .map(|segment| segment.deflate)
        .collect();
    if let Some(head) = parts.first_mut() {
        head.splice(0..0, zlib_header(level));
    }
    if let Some(tail) = parts.last_mut() {
        tail.extend_from_slice(&adler.to_be_bytes());
    }
    Ok(parts)
}

/// The two zlib header bytes: deflate with a 32 KiB window, and the level class of `level`.
fn zlib_header(level: u32) -> [u8; 2] {
    const CMF: u8 = 0x78;
    let level_class: u8 = match level {
        0 | 1 => 0,
        2..=5 => 1,
        6 => 2,
        _ => 3,
    };
    let flg = level_class << 6;
    // FCHECK: (CMF * 256 + FLG) must be a multiple of 31.
    let check = 31 - (u16::from(CMF) * 256 + u16::from(flg)) % 31;
    [CMF, flg + (check % 31) as u8]
}

/// Convert whole RGBA rows to RGB scanlines with filter type 0 and deflate them.
///
/// The segment ends with a sync flush (byte aligned, not final), or with the
/// final block if `last`.
fn compress_chunk(
    rgba: &[u8],
    width: usize,
    compression: Compression,
    last: bool,
) -> Result<Segment, IdatError> {
    let scanline_bytes = 1 + 3 * width;
    let rows = rgba.len() / (4 * width);
    // Zeroed: the first byte of each scanline is filter type 0.
    let mut scanlines = vec![0_u8; rows * scanline_bytes];
    for (src, dst) in rgba
        .chunks_exact(4 * width)
        .zip(scanlines.chunks_exact_mut(scanline_bytes))
    {
        for (&[r, g, b, _], rgb) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst[1..].as_chunks_mut::<3>().0)
        {
            *rgb = [r, g, b];
        }
    }

    let mut compress = Compress::new(compression, false);
    let flush = if last {
        FlushCompress::Finish
    } else {
        FlushCompress::Sync
    };
    let mut deflate = Vec::with_capacity(scanlines.len() / 2 + 1024);
    loop {
        if deflate.len() == deflate.capacity() {
            deflate.reserve(deflate.capacity());
        }
        let consumed = compress.total_in() as usize;
        let status = compress.compress_vec(&scanlines[consumed..], &mut deflate, flush)?;
        let done = match status {
            Status::StreamEnd => true,
            // A flush is complete when all input is used and output space is left.
            Status::Ok | Status::BufError => {
                !last
                    && compress.total_in() as usize == scanlines.len()
                    && deflate.len() < deflate.capacity()
            }
        };
        if done {
            break;
        }
    }
    // The capacity is about half the scanlines, the data often much less:
    // without this the segments of all chunks hold that space until the end.
    deflate.shrink_to_fit();
    Ok(Segment {
        deflate,
        adler: adler32(1, &scanlines),
        scanlines_len: scanlines.len() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::ZlibDecoder;
    use std::io::Read;

    /// Deterministic pixels with flat runs and noise, so deflate finds some matches.
    fn image(width: u32, height: u32) -> Vec<u8> {
        let mut state: u32 = 0x1234_5678;
        (0..width as usize * height as usize * 4)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if (i / 64) % 3 == 0 {
                    (i / 4 % 7) as u8
                } else {
                    (state >> 24) as u8
                }
            })
            .collect()
    }

    /// The RGB scanlines (filter type 0) that a PNG decoder must get back.
    fn scanlines(rgba: &[u8], width: u32) -> Vec<u8> {
        rgba.chunks_exact(width as usize * 4)
            .flat_map(|row| {
                let pixels = row.as_chunks::<4>().0;
                std::iter::once(0).chain(pixels.iter().flat_map(|&[r, g, b, _]| [r, g, b]))
            })
            .collect()
    }

    fn inflate(parts: &[Vec<u8>]) -> Vec<u8> {
        let stream = parts.concat();
        let mut out = Vec::new();
        // ZlibDecoder checks the header and the Adler-32 trailer.
        ZlibDecoder::new(stream.as_slice())
            .read_to_end(&mut out)
            .expect("valid zlib stream");
        out
    }

    #[test]
    fn round_trip_for_edge_sizes() {
        for (width, height) in [(1, 1), (1, 300), (300, 1), (7, 5), (33, 97)] {
            let rgba = image(width, height);
            for chunk_bytes in [1, 4 * width as usize * 3, CHUNK_BYTES] {
                for threads in [1, 4] {
                    let parts =
                        encode_in_chunks(&rgba, width, height, 1, threads, chunk_bytes).unwrap();
                    assert_eq!(
                        inflate(&parts),
                        scanlines(&rgba, width),
                        "{width}x{height}, chunk {chunk_bytes} B, {threads} threads"
                    );
                }
            }
        }
    }

    #[test]
    fn rows_not_a_multiple_of_the_chunk() {
        // 3 rows per chunk, 10 rows: chunks of 3, 3, 3 and 1 rows.
        let (width, height) = (16, 10);
        let rgba = image(width, height);
        let parts = encode_in_chunks(&rgba, width, height, 1, 3, 3 * 4 * 16 + 5).unwrap();
        assert_eq!(parts.len(), 4);
        assert_eq!(inflate(&parts), scanlines(&rgba, width));
    }

    #[test]
    fn same_bytes_for_each_thread_count() {
        let (width, height) = (64, 200);
        let rgba = image(width, height);
        let one = encode_in_chunks(&rgba, width, height, 1, 1, 4096).unwrap();
        for threads in [2, 3, 8, 64] {
            assert_eq!(
                encode_in_chunks(&rgba, width, height, 1, threads, 4096).unwrap(),
                one
            );
        }
    }

    #[test]
    fn every_level_round_trips() {
        let (width, height) = (40, 30);
        let rgba = image(width, height);
        for level in 0..=MAX_LEVEL {
            let parts = encode_in_chunks(&rgba, width, height, level, 2, 1000).unwrap();
            assert_eq!(inflate(&parts), scanlines(&rgba, width), "level {level}");
        }
    }

    #[test]
    fn default_chunks_round_trip() {
        // Several CHUNK_BYTES chunks with a short last chunk.
        let (width, height) = (1000, 1300);
        let rgba = image(width, height);
        let parts = encode(&rgba, width, height, 1, 4).unwrap();
        assert!(parts.len() > 1);
        assert_eq!(inflate(&parts), scanlines(&rgba, width));
    }

    #[test]
    fn header_matches_zlib() {
        for level in 0..=MAX_LEVEL {
            // The header that zlib-rs writes for a zlib stream at this level.
            let mut compress = Compress::new(Compression::new(level), true);
            let mut stream = Vec::with_capacity(64);
            compress
                .compress_vec(b"", &mut stream, FlushCompress::Finish)
                .unwrap();
            assert_eq!(zlib_header(level), stream[..2], "level {level}");
        }
    }

    #[test]
    fn adler32_combine_matches_one_pass() {
        let data = image(50, 50);
        for split in [0, 1, 4095, data.len() / 2, data.len()] {
            let (a, b) = data.split_at(split);
            let combined = adler32_combine(adler32(1, a), adler32(1, b), b.len() as u64);
            assert_eq!(combined, adler32(1, &data), "split at {split}");
        }
        // Known value: Adler-32 of "Wikipedia".
        assert_eq!(adler32(1, b"Wikipedia"), 0x11e6_0398);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let rgba = image(4, 4);
        let cases = [
            encode(&rgba, 0, 4, 1, 1),
            encode(&rgba, 4, 0, 1, 1),
            encode(&rgba, 4, 3, 1, 1),
            encode(&rgba[..63], 4, 4, 1, 1),
            encode(&rgba, 4, 4, 10, 1),
            encode(&rgba, 4, 4, 1, 0),
            encode(&rgba, u32::MAX, 1, 1, 1),
        ];
        for result in cases {
            let error = result.unwrap_err();
            assert!(error.is_invalid_input(), "{error}");
        }
        assert!(matches!(
            encode(&rgba, 4, 3, 1, 1),
            Err(IdatError::BufferLength {
                actual: 64,
                expected: 48,
                ..
            })
        ));
    }

    /// The parts of `chunk_rows`, `compress_rows` and `assemble`.
    fn chunked(rgba: &[u8], width: u32, height: u32, chunk_bytes: usize) -> Vec<Vec<u8>> {
        let rows = chunk_rows(width, height, chunk_bytes);
        let row_bytes = width as usize * 4;
        let last = rows.len() - 1;
        let segments = rows
            .iter()
            .enumerate()
            .map(|(i, &(top, n))| {
                let at = top as usize * row_bytes;
                compress_rows(&rgba[at..at + n as usize * row_bytes], width, 1, i == last).unwrap()
            })
            .collect();
        assemble(segments, 1).unwrap()
    }

    #[test]
    fn chunks_compressed_one_by_one_are_the_parts_of_encode() {
        for (width, height) in [(1, 1), (1, 300), (300, 1), (7, 5), (33, 97)] {
            let rgba = image(width, height);
            for chunk_bytes in [
                1,
                4 * width as usize * 3,
                4 * width as usize * 7 + 3,
                CHUNK_BYTES,
            ] {
                let rows = chunk_rows(width, height, chunk_bytes);
                // The chunks are adjacent and cover every row once.
                assert_eq!(rows[0].0, 0);
                for pair in rows.windows(2) {
                    assert_eq!(pair[0].0 + pair[0].1, pair[1].0);
                }
                let (top, n) = rows[rows.len() - 1];
                assert_eq!(top + n, height);
                assert_eq!(
                    chunked(&rgba, width, height, chunk_bytes),
                    encode_in_chunks(&rgba, width, height, 1, 2, chunk_bytes).unwrap(),
                    "{width}x{height}, chunk {chunk_bytes} B"
                );
            }
        }
        assert!(chunk_rows(5, 0, CHUNK_BYTES).is_empty());
    }

    #[test]
    fn no_segment_and_partial_rows_are_errors() {
        assert!(matches!(
            assemble(Vec::new(), 1),
            Err(IdatError::Empty { .. })
        ));
        let rgba = image(4, 2);
        for (bytes, width, level) in [(&rgba[..], 4, 10), (&rgba[..30], 4, 1), (&[][..], 4, 1)] {
            let error = compress_rows(bytes, width, level, true).unwrap_err();
            assert!(error.is_invalid_input(), "{error}");
        }
        assert!(compress_rows(&rgba, 0, 1, true).is_err());
    }
}
