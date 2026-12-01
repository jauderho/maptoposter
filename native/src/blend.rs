//! Agg buffer blends: the --topo hillshade (render.terrain) and the gradient
//! fades (render.fades).
//!
//! Each kernel changes a region of RGBA pixels in place. The region is given
//! as one mutable slice per pixel row, so a strided view of the canvas needs
//! no copy. The results are the bytes of the numpy code in maptoposter: the
//! same float32 operations in the same order (no fused multiply-add), the same
//! casts and the same integer arithmetic. The rows are cut into bands of
//! `band_rows` rows; with more than one thread the bands run on a rayon pool.
//! Each band writes only its own rows, so the pixels do not depend on the
//! thread count.

use rayon::prelude::*;
use thiserror::Error;

/// Bytes per pixel (RGBA).
const PIXEL_BYTES: usize = 4;

/// Entries of a fade lookup table: one RGB triple per 8-bit pixel value.
const TABLE_BYTES: usize = 256 * 3;

/// An input that the kernels cannot use, or a failure in them.
#[derive(Debug, Error)]
pub enum BlendError {
    #[error("{name} has {actual} values, expected {expected}")]
    Length {
        name: &'static str,
        actual: usize,
        expected: usize,
    },
    #[error("grid must be at least 1x1, got {width} columns and {values} values")]
    GridShape { width: usize, values: usize },
    #[error("grid value {value} at index {index} is not in 0 to 1")]
    GridValue { index: usize, value: f32 },
    #[error("{name} value {value} at index {index} is not finite")]
    Coordinate {
        name: &'static str,
        index: usize,
        value: f64,
    },
    #[error("run starts must begin at 0, increase and be less than {rows}")]
    RunStarts { rows: usize },
    #[error("band rows must be at least 1")]
    BandRows,
    #[error("thread count must be at least 1")]
    Threads,
    #[error("cannot start the thread pool: {0}")]
    ThreadPool(#[from] rayon::ThreadPoolBuildError),
}

impl BlendError {
    /// True for a bad argument, false for a failure in the kernel.
    #[must_use]
    pub fn is_invalid_input(&self) -> bool {
        !matches!(self, Self::ThreadPool(_))
    }
}

/// The hillshade overlay: an alpha grid and one color.
pub struct Hillshade<'a> {
    /// Overlay alpha (0 to 1), `grid_width` values per grid row, rows in order.
    pub grid: &'a [f32],
    pub grid_width: usize,
    /// Fractional grid column of each region column (pixel centre).
    pub u: &'a [f64],
    /// Fractional grid row of each region row (pixel centre).
    pub v: &'a [f64],
    pub rgb: [u8; 3],
}

/// Where a pixel coordinate samples the grid: two cells and the weight of the second.
#[derive(Clone, Copy)]
struct Sample {
    lo: usize,
    hi: usize,
    frac: f32,
}

impl Sample {
    /// numpy's `_upsample_bilinear` for one coordinate on an axis of `n` cells.
    ///
    /// Clip to 0..n-1 (np.clip: maximum, then minimum), truncate to an index
    /// (astype(intp)), clamp it to n-2, then the fraction in float64 cast to float32.
    fn new(x: f64, n: usize) -> Self {
        let x = x.max(0.0).min(n as f64 - 1.0);
        // x is finite and in 0..n-1: the cast truncates toward zero, as numpy.
        let lo = (x as usize).min(n.saturating_sub(2));
        Self {
            lo,
            hi: (lo + 1).min(n - 1),
            frac: (x - lo as f64) as f32,
        }
    }
}

/// Blend the hillshade color into `rows` with the bilinear alpha of `shade.grid`.
///
/// `rows` holds `shade.v.len()` rows of `shade.u.len()` RGBA pixels. For each
/// pixel: alpha = trunc(bilinear(grid) * 256 + 0.5) in float32, then for each
/// of R, G and B: p + (((c - p) * alpha) >> 8). The alpha byte is kept.
pub fn hillshade(
    rows: &mut [&mut [u8]],
    shade: &Hillshade<'_>,
    band_rows: usize,
    threads: usize,
) -> Result<(), BlendError> {
    let width = shade.u.len();
    check_rows(rows, shade.v.len(), width)?;
    let grid_width = shade.grid_width;
    if grid_width == 0 || shade.grid.is_empty() || !shade.grid.len().is_multiple_of(grid_width) {
        return Err(BlendError::GridShape {
            width: grid_width,
            values: shade.grid.len(),
        });
    }
    let grid_height = shade.grid.len() / grid_width;
    // Values in 0..1 keep alpha in 0..256, the range of the numpy table lookup.
    if let Some((index, &value)) = shade
        .grid
        .iter()
        .enumerate()
        .find(|&(_, value)| !(0.0..=1.0).contains(value))
    {
        return Err(BlendError::GridValue { index, value });
    }
    check_finite("u", shade.u)?;
    check_finite("v", shade.v)?;
    check_bands(band_rows, threads)?;

    let columns: Vec<Sample> = shade
        .u
        .iter()
        .map(|&u| Sample::new(u, grid_width))
        .collect();
    let rgb = shade.rgb.map(i32::from);
    let grid = shade.grid;
    run_bands(rows, band_rows, threads, |first, band| {
        // One grid row interpolated between two grid rows, for each pixel row.
        let mut line = vec![0.0_f32; grid_width];
        for (offset, row) in band.iter_mut().enumerate() {
            let at = Sample::new(shade.v[first + offset], grid_height);
            let (r0, r1) = (
                &grid[at.lo * grid_width..][..grid_width],
                &grid[at.hi * grid_width..][..grid_width],
            );
            // numpy: grid[r0] * (1 - fv) + grid[r1] * fv, in float32.
            let keep = 1.0_f32 - at.frac;
            for ((value, &a), &b) in line.iter_mut().zip(r0).zip(r1) {
                *value = a * keep + b * at.frac;
            }
            for (pixel, column) in row
                .as_chunks_mut::<PIXEL_BYTES>()
                .0
                .iter_mut()
                .zip(&columns)
            {
                // numpy: rows[c0] * (1 - fu) + rows[c1] * fu, then * 256 + 0.5, in float32.
                let value =
                    line[column.lo] * (1.0_f32 - column.frac) + line[column.hi] * column.frac;
                // In 0..=256.5 (grid values in 0..1): the cast truncates toward zero, as numpy.
                let alpha = (value * 256.0_f32 + 0.5_f32) as i32;
                for (channel, &color) in pixel.iter_mut().zip(&rgb) {
                    let old = i32::from(*channel);
                    // Between old and color, so in 0..=255; >> is an arithmetic shift.
                    *channel = (old + (((color - old) * alpha) >> 8)) as u8;
                }
            }
        }
    })
}

/// Apply one lookup table per run of rows to the R, G and B bytes of `rows`.
///
/// Run `i` is rows `starts[i]..starts[i + 1]` (the last run: to the end).
/// `tables` holds one table per run, `256 * 3` bytes each: the new (R, G, B)
/// of each 8-bit value, so a channel value `p` becomes `table[3 * p + channel]`.
/// The alpha byte is kept.
pub fn fade(
    rows: &mut [&mut [u8]],
    width: usize,
    tables: &[u8],
    starts: &[i64],
    band_rows: usize,
    threads: usize,
) -> Result<(), BlendError> {
    check_rows(rows, rows.len(), width)?;
    let count = rows.len();
    let starts: Vec<usize> = starts
        .iter()
        .map(|&start| usize::try_from(start).ok().filter(|&start| start < count))
        .collect::<Option<_>>()
        .ok_or(BlendError::RunStarts { rows: count })?;
    let ordered = starts.first() == Some(&0) && starts.is_sorted_by(|a, b| a < b);
    if !ordered && count > 0 {
        return Err(BlendError::RunStarts { rows: count });
    }
    if tables.len() != starts.len() * TABLE_BYTES {
        return Err(BlendError::Length {
            name: "tables",
            actual: tables.len(),
            expected: starts.len() * TABLE_BYTES,
        });
    }
    check_bands(band_rows, threads)?;

    let tables: &[[u8; TABLE_BYTES]] = tables.as_chunks().0;
    run_bands(rows, band_rows, threads, |first, band| {
        // The run of the first row of the band, then the next run at each start.
        let mut run = starts.partition_point(|&start| start <= first) - 1;
        for (row_index, row) in (first..).zip(band.iter_mut()) {
            while starts.get(run + 1).is_some_and(|&next| next <= row_index) {
                run += 1;
            }
            let table = &tables[run];
            for pixel in row.as_chunks_mut::<PIXEL_BYTES>().0 {
                for (channel, value) in pixel[..3].iter_mut().enumerate() {
                    *value = table[3 * usize::from(*value) + channel];
                }
            }
        }
    })
}

/// `rows` must be `count` rows of `width` RGBA pixels.
fn check_rows(rows: &[&mut [u8]], count: usize, width: usize) -> Result<(), BlendError> {
    if rows.len() != count {
        return Err(BlendError::Length {
            name: "rows",
            actual: rows.len(),
            expected: count,
        });
    }
    let row_bytes = width * PIXEL_BYTES;
    match rows.iter().find(|row| row.len() != row_bytes) {
        Some(row) => Err(BlendError::Length {
            name: "row",
            actual: row.len(),
            expected: row_bytes,
        }),
        None => Ok(()),
    }
}

fn check_finite(name: &'static str, values: &[f64]) -> Result<(), BlendError> {
    match values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        Some((index, &value)) => Err(BlendError::Coordinate { name, index, value }),
        None => Ok(()),
    }
}

fn check_bands(band_rows: usize, threads: usize) -> Result<(), BlendError> {
    if band_rows == 0 {
        return Err(BlendError::BandRows);
    }
    if threads == 0 {
        return Err(BlendError::Threads);
    }
    Ok(())
}

/// Call `blend(first row, band)` for each band of `band_rows` rows, on up to `threads` threads.
fn run_bands<F>(
    rows: &mut [&mut [u8]],
    band_rows: usize,
    threads: usize,
    blend: F,
) -> Result<(), BlendError>
where
    F: Fn(usize, &mut [&mut [u8]]) + Sync,
{
    let bands = rows.len().div_ceil(band_rows);
    if threads == 1 || bands < 2 {
        for (index, band) in rows.chunks_mut(band_rows).enumerate() {
            blend(index * band_rows, band);
        }
        return Ok(());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.min(bands))
        .build()?;
    pool.install(|| {
        rows.par_chunks_mut(band_rows)
            .enumerate()
            .for_each(|(index, band)| blend(index * band_rows, band));
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random numbers.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }

        fn byte(&mut self) -> u8 {
            (self.next() >> 8) as u8
        }

        fn unit(&mut self) -> f32 {
            (self.next() % 10_001) as f32 / 10_000.0
        }
    }

    /// A canvas of `width` x `height` pixels; the region starts at (`x0`, `y0`).
    struct Canvas {
        pixels: Vec<u8>,
        width: usize,
    }

    impl Canvas {
        fn new(width: usize, height: usize, rng: &mut Lcg, uniform: bool) -> Self {
            let pixels = (0..width * height * 4)
                .map(|i| match (uniform, i % 4) {
                    (_, 3) => 255,
                    (true, channel) => [200, 120, 40][channel],
                    (false, _) => rng.byte(),
                })
                .collect();
            Self { pixels, width }
        }

        fn rows(&mut self, x0: usize, y0: usize, columns: usize, count: usize) -> Vec<&mut [u8]> {
            self.pixels
                .chunks_exact_mut(self.width * 4)
                .skip(y0)
                .take(count)
                .map(|row| &mut row[x0 * 4..(x0 + columns) * 4])
                .collect()
        }
    }

    /// numpy's _upsample_bilinear and blend, written out pixel by pixel.
    fn hillshade_reference(rows: &mut [&mut [u8]], shade: &Hillshade<'_>) {
        let nx = shade.grid_width;
        let ny = shade.grid.len() / nx;
        let index = |x: f64, n: usize| {
            let x = x.max(0.0).min(n as f64 - 1.0);
            let lo = (x.trunc() as usize).min(n.saturating_sub(2));
            (lo, (lo + 1).min(n - 1), (x - lo as f64) as f32)
        };
        for (row, &v) in rows.iter_mut().zip(shade.v) {
            let (r0, r1, fv) = index(v, ny);
            for (x, &u) in shade.u.iter().enumerate() {
                let (c0, c1, fu) = index(u, nx);
                let at = |r: usize, c: usize| shade.grid[r * nx + c];
                let left = at(r0, c0) * (1.0 - fv) + at(r1, c0) * fv;
                let right = at(r0, c1) * (1.0 - fv) + at(r1, c1) * fv;
                let alpha = (left * (1.0 - fu) + right * fu) * 256.0 + 0.5;
                let alpha = alpha.trunc() as i64;
                for channel in 0..3 {
                    let old = i64::from(row[4 * x + channel]);
                    let color = i64::from(shade.rgb[channel]);
                    row[4 * x + channel] = (old + (((color - old) * alpha) >> 8)) as u8;
                }
            }
        }
    }

    fn coordinates(rng: &mut Lcg, count: usize, cells: usize) -> Vec<f64> {
        // Past both grid edges, so the clipping and the index clamp are used.
        (0..count)
            .map(|_| f64::from(rng.next() % 100_000) / 100_000.0 * (cells as f64 + 3.0) - 1.5)
            .collect()
    }

    #[test]
    fn hillshade_matches_the_reference() {
        let mut rng = Lcg(1);
        // (canvas width, height, region x0, y0, columns, rows, grid columns, grid rows)
        let cases = [
            (40, 30, 3, 2, 31, 25, 7, 5),
            (17, 1, 0, 0, 17, 1, 3, 2),
            (9, 70, 2, 1, 5, 69, 1, 1),
            (64, 200, 1, 5, 61, 190, 2, 33),
            (33, 129, 0, 0, 33, 129, 11, 1),
        ];
        for (width, height, x0, y0, columns, count, nx, ny) in cases {
            let grid: Vec<f32> = (0..nx * ny).map(|_| rng.unit()).collect();
            let u = coordinates(&mut rng, columns, nx);
            let v = coordinates(&mut rng, count, ny);
            let shade = Hillshade {
                grid: &grid,
                grid_width: nx,
                u: &u,
                v: &v,
                rgb: [rng.byte(), rng.byte(), rng.byte()],
            };
            for uniform in [true, false] {
                let mut expected = Canvas::new(width, height, &mut Lcg(9), uniform);
                hillshade_reference(&mut expected.rows(x0, y0, columns, count), &shade);
                for (band_rows, threads) in [(64, 1), (7, 1), (1, 8), (3, 64), (1000, 4)] {
                    let mut canvas = Canvas::new(width, height, &mut Lcg(9), uniform);
                    hillshade(
                        &mut canvas.rows(x0, y0, columns, count),
                        &shade,
                        band_rows,
                        threads,
                    )
                    .unwrap();
                    assert!(
                        canvas.pixels == expected.pixels,
                        "{width}x{height} region {columns}x{count} grid {nx}x{ny}, \
                         uniform {uniform}, bands {band_rows}, {threads} threads"
                    );
                }
            }
        }
    }

    #[test]
    fn hillshade_alpha_bounds() {
        // Grid values 0 and 1 give alpha 0 (pixel kept) and 256 (the color).
        for (value, expected) in [(0.0, [10, 20, 30, 255]), (1.0, [250, 5, 99, 255])] {
            let mut pixels = [10, 20, 30, 255];
            let mut rows = vec![&mut pixels[..]];
            let shade = Hillshade {
                grid: &[value; 4],
                grid_width: 2,
                u: &[0.5],
                v: &[0.5],
                rgb: [250, 5, 99],
            };
            hillshade(&mut rows, &shade, 64, 1).unwrap();
            assert_eq!(pixels, expected);
        }
    }

    /// One table per run: each value maps to a value that depends on the run and the channel.
    fn fade_tables(rng: &mut Lcg, runs: usize) -> Vec<u8> {
        (0..runs * TABLE_BYTES).map(|_| rng.byte()).collect()
    }

    fn fade_reference(rows: &mut [&mut [u8]], tables: &[u8], starts: &[i64]) {
        for (index, row) in rows.iter_mut().enumerate() {
            let run = starts
                .iter()
                .rposition(|&start| start as usize <= index)
                .unwrap();
            for pixel in row.as_chunks_mut::<4>().0 {
                for channel in 0..3 {
                    pixel[channel] =
                        tables[run * TABLE_BYTES + 3 * usize::from(pixel[channel]) + channel];
                }
            }
        }
    }

    /// (canvas width, height, region x0, y0, columns, rows, run starts)
    type FadeCase<'a> = (usize, usize, usize, usize, usize, usize, &'a [i64]);

    #[test]
    fn fade_matches_the_reference() {
        let mut rng = Lcg(2);
        let cases: [FadeCase<'_>; 5] = [
            (40, 30, 3, 2, 31, 25, &[0, 1, 2, 10, 24]),
            (17, 1, 0, 0, 17, 1, &[0]),
            (9, 300, 2, 1, 5, 256, &[0, 3, 64, 65, 128, 200, 255]),
            (64, 100, 0, 0, 64, 100, &[0]),
            (5, 70, 1, 0, 3, 70, &[0, 69]),
        ];
        for (width, height, x0, y0, columns, count, starts) in cases {
            let tables = fade_tables(&mut rng, starts.len());
            let mut expected = Canvas::new(width, height, &mut Lcg(5), false);
            fade_reference(&mut expected.rows(x0, y0, columns, count), &tables, starts);
            for (band_rows, threads) in [(64, 1), (3, 1), (1, 8), (3, 64), (1000, 4)] {
                let mut canvas = Canvas::new(width, height, &mut Lcg(5), false);
                fade(
                    &mut canvas.rows(x0, y0, columns, count),
                    columns,
                    &tables,
                    starts,
                    band_rows,
                    threads,
                )
                .unwrap();
                assert!(
                    canvas.pixels == expected.pixels,
                    "{width}x{height} region {columns}x{count} starts {starts:?}, \
                     bands {band_rows}, {threads} threads"
                );
            }
        }
    }

    #[test]
    fn empty_regions_are_unchanged() {
        let shade = Hillshade {
            grid: &[0.5],
            grid_width: 1,
            u: &[],
            v: &[],
            rgb: [1, 2, 3],
        };
        hillshade(&mut [], &shade, 64, 4).unwrap();
        fade(&mut [], 3, &[], &[], 64, 4).unwrap();
        let mut row = [];
        fade(&mut [&mut row[..]], 0, &[0; TABLE_BYTES], &[0], 64, 4).unwrap();
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let mut pixels = [0_u8; 16];
        let shade =
            |grid: &'static [f32], grid_width, u: &'static [f64], v: &'static [f64]| Hillshade {
                grid,
                grid_width,
                u,
                v,
                rgb: [0; 3],
            };
        let good = shade(&[0.5; 4], 2, &[0.0, 1.0], &[0.0, 1.0]);
        let bad_shades = [
            shade(&[0.5; 4], 0, &[0.0, 1.0], &[0.0, 1.0]),
            shade(&[0.5; 4], 3, &[0.0, 1.0], &[0.0, 1.0]),
            shade(&[], 2, &[0.0, 1.0], &[0.0, 1.0]),
            shade(&[0.5, 1.5, 0.0, 0.0], 2, &[0.0, 1.0], &[0.0, 1.0]),
            shade(&[0.5, -0.1, 0.0, 0.0], 2, &[0.0, 1.0], &[0.0, 1.0]),
            shade(&[0.5, f32::NAN, 0.0, 0.0], 2, &[0.0, 1.0], &[0.0, 1.0]),
            shade(&[0.5; 4], 2, &[0.0, f64::NAN], &[0.0, 1.0]),
            shade(&[0.5; 4], 2, &[0.0, 1.0], &[f64::INFINITY, 1.0]),
            shade(&[0.5; 4], 2, &[0.0, 1.0, 2.0], &[0.0, 1.0]),
            shade(&[0.5; 4], 2, &[0.0, 1.0], &[0.0]),
        ];
        for bad in &bad_shades {
            let (top, bottom) = pixels.split_at_mut(8);
            let error = hillshade(&mut [top, bottom], bad, 64, 1).unwrap_err();
            assert!(error.is_invalid_input(), "{error}");
        }
        for (band_rows, threads) in [(0, 1), (64, 0)] {
            let (top, bottom) = pixels.split_at_mut(8);
            let error = hillshade(&mut [top, bottom], &good, band_rows, threads).unwrap_err();
            assert!(error.is_invalid_input(), "{error}");
        }
        let (top, bottom) = pixels.split_at_mut(8);
        hillshade(&mut [top, bottom], &good, 64, 1).unwrap();
        // A row of the wrong length.
        let (top, bottom) = pixels.split_at_mut(4);
        assert!(matches!(
            hillshade(&mut [top, bottom], &good, 64, 1),
            Err(BlendError::Length { name: "row", .. })
        ));
        assert_eq!(pixels, [0; 16]);

        let table = [0_u8; TABLE_BYTES];
        let tables2 = [0_u8; 2 * TABLE_BYTES];
        let bad_fades: [(&[u8], &[i64], usize, usize); 9] = [
            (&table, &[1], 64, 1),
            (&tables2, &[0, 0], 64, 1),
            (&tables2, &[1, 0], 64, 1),
            (&tables2, &[0, 2], 64, 1),
            (&tables2, &[0, -1], 64, 1),
            (&table, &[], 64, 1),
            (&table[1..], &[0], 64, 1),
            (&table, &[0], 0, 1),
            (&table, &[0], 64, 0),
        ];
        for (tables, starts, band_rows, threads) in bad_fades {
            let (top, bottom) = pixels.split_at_mut(8);
            let error =
                fade(&mut [top, bottom], 2, tables, starts, band_rows, threads).unwrap_err();
            assert!(error.is_invalid_input(), "{error} for {starts:?}");
        }
        let (top, bottom) = pixels.split_at_mut(8);
        fade(&mut [top, bottom], 2, &tables2, &[0, 1], 64, 1).unwrap();
        let (top, bottom) = pixels.split_at_mut(8);
        assert!(fade(&mut [top, bottom], 3, &table, &[0], 64, 1).is_err());
    }
}
