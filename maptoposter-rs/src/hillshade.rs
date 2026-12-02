//! The --topo hillshade blend (maptoposter/render/terrain.py, `_HillshadeImage`):
//! the bilinear upsample of an alpha grid to pixel centres, then the theme
//! color blended into opaque pixels with integer math. The bytes are those of
//! the numpy code: the same float32 operations in the same order (no fused
//! multiply-add), the same casts and the same integer arithmetic.
//!
//! Used by the poster renderer (a scene HILLSHADE record, render.rs) and by
//! the `blend_hillshade` kernel of the Python extension (native/src/blend.rs).

use thiserror::Error;

/// Bytes per pixel (RGBA).
const PIXEL_BYTES: usize = 4;

/// A hillshade the blend cannot use.
#[derive(Debug, Error)]
pub enum HillshadeError {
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
}

/// The hillshade overlay: an alpha grid and one color.
#[derive(Clone, Copy, Debug)]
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
#[derive(Clone, Copy, Debug)]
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

/// A checked hillshade, ready to blend rows.
#[derive(Debug)]
pub struct Blender<'a> {
    shade: Hillshade<'a>,
    grid_height: usize,
    columns: Vec<Sample>,
    rgb: [i32; 3],
}

impl<'a> Blender<'a> {
    /// Check the grid (shape, values in 0..1) and the coordinates (finite).
    pub fn new(shade: &Hillshade<'a>) -> Result<Self, HillshadeError> {
        let grid_width = shade.grid_width;
        if grid_width == 0 || shade.grid.is_empty() || !shade.grid.len().is_multiple_of(grid_width)
        {
            return Err(HillshadeError::GridShape {
                width: grid_width,
                values: shade.grid.len(),
            });
        }
        // Values in 0..1 keep alpha in 0..256, the range of the numpy table lookup.
        if let Some((index, &value)) = shade
            .grid
            .iter()
            .enumerate()
            .find(|&(_, value)| !(0.0..=1.0).contains(value))
        {
            return Err(HillshadeError::GridValue { index, value });
        }
        check_finite("u", shade.u)?;
        check_finite("v", shade.v)?;
        Ok(Self {
            shade: *shade,
            grid_height: shade.grid.len() / grid_width,
            columns: shade
                .u
                .iter()
                .map(|&u| Sample::new(u, grid_width))
                .collect(),
            rgb: shade.rgb.map(i32::from),
        })
    }

    /// Pixels per row (`u.len()`).
    #[must_use]
    pub fn width(&self) -> usize {
        self.columns.len()
    }

    /// Rows (`v.len()`).
    #[must_use]
    pub fn rows(&self) -> usize {
        self.shade.v.len()
    }

    /// A scratch line for `blend_row` (one interpolated grid row).
    #[must_use]
    pub fn line(&self) -> Vec<f32> {
        vec![0.0; self.shade.grid_width]
    }

    /// Blend region row `index` (`row`: `width()` RGBA pixels). For each
    /// pixel: alpha = trunc(bilinear(grid) * 256 + 0.5) in float32, then for
    /// each of R, G and B: p + (((c - p) * alpha) >> 8). The alpha byte is kept.
    /// Panics if `index >= rows()` or `line` is not from `line()`.
    pub fn blend_row(&self, index: usize, line: &mut [f32], row: &mut [u8]) {
        let (grid, grid_width) = (self.shade.grid, self.shade.grid_width);
        let at = Sample::new(self.shade.v[index], self.grid_height);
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
            .zip(&self.columns)
        {
            // numpy: rows[c0] * (1 - fu) + rows[c1] * fu, then * 256 + 0.5, in float32.
            let value = line[column.lo] * (1.0_f32 - column.frac) + line[column.hi] * column.frac;
            // In 0..=256.5 (grid values in 0..1): the cast truncates toward zero, as numpy.
            let alpha = (value * 256.0_f32 + 0.5_f32) as i32;
            for (channel, &color) in pixel.iter_mut().zip(&self.rgb) {
                let old = i32::from(*channel);
                // Between old and color, so in 0..=255; >> is an arithmetic shift.
                *channel = (old + (((color - old) * alpha) >> 8)) as u8;
            }
        }
    }
}

fn check_finite(name: &'static str, values: &[f64]) -> Result<(), HillshadeError> {
    match values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        Some((index, &value)) => Err(HillshadeError::Coordinate { name, index, value }),
        None => Ok(()),
    }
}
