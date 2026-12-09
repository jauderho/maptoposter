//! Reader of the scene display list (`scene.bin`, FORMAT.md version 1).
//!
//! The reader borrows the file bytes: coordinates, path codes and pixel
//! arrays stay slices of the input (no copy). Every length is checked against
//! the bytes that are left, so a truncated or corrupt file is an error, never
//! a panic.

use anyhow::{Context, Result, bail, ensure};

use crate::hillshade::{Blender, Hillshade};

pub const MAGIC: &[u8; 8] = b"MTPSCENE";
pub const VERSION: u16 = 1;
pub const HEADER_BYTES: usize = 32;

pub const TAG_PATH: u8 = 1;
pub const TAG_IMAGE: u8 = 2;
pub const TAG_FADE: u8 = 3;
pub const TAG_TEXT: u8 = 4;
pub const TAG_HILLSHADE: u8 = 5;

pub const PATH_FILL: u8 = 1 << 0;
pub const PATH_STROKE: u8 = 1 << 1;
pub const PATH_ANTIALIASED: u8 = 1 << 2;
pub const PATH_CLIP_RECT: u8 = 1 << 3;
pub const PATH_CLIP_PATH: u8 = 1 << 4;

pub const MOVETO: u8 = 1;
pub const LINETO: u8 = 2;
pub const CLOSEPOLY: u8 = 79;

/// The largest canvas side. Above it f32 coordinates on the 1/1024 px grid
/// (geom.rs) are no longer exact.
pub const MAX_SIDE: u32 = 16_384;

/// A little-endian array of float32 or float64 values in the file.
#[derive(Clone, Copy, Debug)]
pub struct Coords<'a> {
    bytes: &'a [u8],
    wide: bool,
}

impl<'a> Coords<'a> {
    /// Coordinates held as f64 values in memory (the bundle reader already
    /// requires a little-endian target).
    #[must_use]
    pub fn from_f64(values: &'a [f64]) -> Self {
        Self {
            bytes: bytemuck::cast_slice(values),
            wide: true,
        }
    }

    /// Value `i` as f64. Panics if `i >= len()` (callers index within the parsed length).
    #[must_use]
    pub fn get(&self, i: usize) -> f64 {
        if self.wide {
            let b = &self.bytes[i * 8..i * 8 + 8];
            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        } else {
            let b = &self.bytes[i * 4..i * 4 + 4];
            f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
    }
}

/// x0, y0, x1, y1 in canvas pixels.
pub type Rect = [f64; 4];

#[derive(Debug)]
pub struct PathRecord<'a> {
    pub fill: Option<[f64; 4]>,
    pub stroke: Option<[f64; 4]>,
    pub stroke_width: f64,
    pub cap: u8,
    pub join: u8,
    pub antialiased: bool,
    pub clip: Option<Rect>,
    /// x0, y0, x1, y1, ... (2 values per vertex).
    pub xy: Coords<'a>,
    pub codes: &'a [u8],
}

#[derive(Debug)]
pub struct FadeRecord<'a> {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    /// RGBA per region row.
    pub rows: &'a [u8],
    pub left_x: i32,
    pub left_w: u32,
    /// RGBA, (y1 - y0) rows of left_w pixels.
    pub left: &'a [u8],
    pub right_x: i32,
    pub right_w: u32,
    pub right: &'a [u8],
}

#[derive(Debug)]
pub struct Glyph<'a> {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
    pub coverage: &'a [u8],
}

#[derive(Debug)]
pub struct TextRecord<'a> {
    pub size_px: f64,
    pub x: f64,
    pub y: f64,
    pub color: [f64; 4],
    pub clip: Option<Rect>,
    pub text: &'a str,
    pub font_path: &'a str,
    pub glyphs: Vec<Glyph<'a>>,
}

/// The --topo hillshade blended into the region [x0, x1) x [y0, y1)
/// (hillshade.rs), with owned arrays (the payload has no alignment).
#[derive(Debug)]
pub struct HillshadeRecord {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    pub rgb: [u8; 3],
    pub grid_width: usize,
    /// Alpha grid, `grid_width` values per row.
    pub grid: Vec<f32>,
    /// Fractional grid column of each region column (pixel centre).
    pub u: Vec<f64>,
    /// Fractional grid row of each region row, top row first.
    pub v: Vec<f64>,
}

impl HillshadeRecord {
    /// The blend input (hillshade.rs).
    #[must_use]
    pub fn shade(&self) -> Hillshade<'_> {
        Hillshade {
            grid: &self.grid,
            grid_width: self.grid_width,
            u: &self.u,
            v: &self.v,
            rgb: self.rgb,
        }
    }
}

#[derive(Debug)]
pub enum Record<'a> {
    Path(PathRecord<'a>),
    Fade(FadeRecord<'a>),
    Text(TextRecord<'a>),
    Hillshade(HillshadeRecord),
}

#[derive(Debug)]
pub struct Scene<'a> {
    pub width: u32,
    pub height: u32,
    pub dpi: f32,
    pub coord_bytes: u16,
    pub layers: Vec<&'a str>,
    pub records: Vec<Record<'a>>,
}

/// Little-endian cursor over a byte slice; every read checks the remaining length.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    wide: bool,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8], wide: bool) -> Self {
        Self { data, pos: 0, wide }
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&end| end <= self.data.len())
            .with_context(|| {
                format!(
                    "truncated: need {n} bytes at offset {}, {} left",
                    self.pos,
                    self.data.len() - self.pos
                )
            })?;
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0_u8; N];
        out.copy_from_slice(self.bytes(N)?);
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.array()?))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.array()?))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.array()?))
    }

    fn f64s<const N: usize>(&mut self) -> Result<[f64; N]> {
        let mut out = [0.0; N];
        for v in &mut out {
            *v = self.f64()?;
        }
        Ok(out)
    }

    fn coords(&mut self, count: usize) -> Result<Coords<'a>> {
        let size = if self.wide { 8 } else { 4 };
        let n = count
            .checked_mul(size)
            .context("coordinate count overflows")?;
        Ok(Coords {
            bytes: self.bytes(n)?,
            wide: self.wide,
        })
    }

    fn rect(&mut self) -> Result<Rect> {
        let c = self.coords(4)?;
        Ok([c.get(0), c.get(1), c.get(2), c.get(3)])
    }

    fn string(&mut self) -> Result<&'a str> {
        let n = self.u32()? as usize;
        std::str::from_utf8(self.bytes(n)?).context("string is not UTF-8")
    }

    fn pixels(&mut self, w: u64, h: u64, channels: u64) -> Result<&'a [u8]> {
        let n = w
            .checked_mul(h)
            .and_then(|v| v.checked_mul(channels))
            .and_then(|v| usize::try_from(v).ok())
            .context("pixel array size overflows")?;
        self.bytes(n)
    }

    fn finish(&self) -> Result<()> {
        ensure!(
            self.pos == self.data.len(),
            "{} trailing bytes",
            self.data.len() - self.pos
        );
        Ok(())
    }
}

/// Parse a scene file (FORMAT.md).
pub fn parse(data: &[u8]) -> Result<Scene<'_>> {
    let mut r = Reader::new(data, false);
    ensure!(
        data.len() >= HEADER_BYTES,
        "file is {} bytes, shorter than the header",
        data.len()
    );
    ensure!(&r.array::<8>()? == MAGIC, "not a scene file (bad magic)");
    let version = r.u16()?;
    ensure!(
        version == VERSION,
        "scene version {version}, expected {VERSION}"
    );
    let coord_bytes = r.u16()?;
    ensure!(
        coord_bytes == 4 || coord_bytes == 8,
        "coordinate size {coord_bytes}, expected 4 or 8"
    );
    let width = r.u32()?;
    let height = r.u32()?;
    ensure!(
        (1..=MAX_SIDE).contains(&width) && (1..=MAX_SIDE).contains(&height),
        "canvas {width}x{height} outside 1..={MAX_SIDE}"
    );
    let dpi = r.f32()?;
    ensure!(dpi.is_finite() && dpi > 0.0, "dpi {dpi} is not positive");
    let n_layers = r.u32()?;
    let n_records = r.u32()?;
    r.wide = coord_bytes == 8;

    let mut layers = Vec::new();
    for i in 0..n_layers {
        layers.push(r.string().with_context(|| format!("layer name {i}"))?);
    }
    let mut records = Vec::new();
    for i in 0..n_records {
        let start = r.pos;
        let record = (|| {
            let tag = r.u8()?;
            let _sub = r.u8()?;
            let layer = r.u16()?;
            ensure!(
                u32::from(layer) < n_layers,
                "layer {layer} out of range ({n_layers} layers)"
            );
            let len = r.u32()? as usize;
            let payload = r.bytes(len)?;
            let mut p = Reader::new(payload, r.wide);
            let record = match tag {
                TAG_PATH => Record::Path(parse_path(&mut p)?),
                TAG_FADE => Record::Fade(parse_fade(&mut p, width, height)?),
                TAG_TEXT => Record::Text(parse_text(&mut p)?),
                TAG_HILLSHADE => Record::Hillshade(parse_hillshade(&mut p, width, height)?),
                TAG_IMAGE => bail!("IMAGE records are not supported by this renderer"),
                _ => bail!("unknown record tag {tag}"),
            };
            p.finish()?;
            Ok(record)
        })()
        .with_context(|| format!("record {i} at offset {start}"))?;
        records.push(record);
    }
    r.finish()?;
    Ok(Scene {
        width,
        height,
        dpi,
        coord_bytes,
        layers,
        records,
    })
}

fn parse_path<'a>(r: &mut Reader<'a>) -> Result<PathRecord<'a>> {
    let flags = r.u8()?;
    let cap = r.u8()?;
    let join = r.u8()?;
    let _pad = r.u8()?;
    ensure!(
        cap <= 2 && join <= 2,
        "cap {cap} or join {join} out of range"
    );
    let _source_vertices = r.u32()?;
    let fill = r.f64s::<4>()?;
    let stroke = r.f64s::<4>()?;
    let stroke_width = r.f64()?;
    let clip = r.rect()?;
    let _dash_offset = r.f64()?;
    let n_dashes = r.u32()?;
    ensure!(n_dashes == 0, "dashed strokes are not supported");
    ensure!(flags & PATH_CLIP_PATH == 0, "clip paths are not supported");
    let n = r.u32()? as usize;
    let xy = r.coords(n.checked_mul(2).context("vertex count overflows")?)?;
    let codes = r.bytes(n)?;
    if let Some(&code) = codes
        .iter()
        .find(|&&c| !matches!(c, MOVETO | LINETO | CLOSEPOLY))
    {
        bail!("path code {code} is not supported (MOVETO, LINETO, CLOSEPOLY only)");
    }
    let has = |bit: u8| flags & bit != 0;
    if has(PATH_STROKE) {
        ensure!(
            stroke_width.is_finite() && stroke_width >= 0.0,
            "stroke width {stroke_width}"
        );
    }
    Ok(PathRecord {
        fill: has(PATH_FILL).then_some(fill),
        stroke: has(PATH_STROKE).then_some(stroke),
        stroke_width,
        cap,
        join,
        antialiased: has(PATH_ANTIALIASED),
        clip: has(PATH_CLIP_RECT).then_some(clip),
        xy,
        codes,
    })
}

fn parse_fade<'a>(r: &mut Reader<'a>, width: u32, height: u32) -> Result<FadeRecord<'a>> {
    let _flags = r.array::<4>()?;
    let (x0, y0, x1, y1) = (r.i32()?, r.i32()?, r.i32()?, r.i32()?);
    let inside =
        |lo: i32, hi: i32, size: u32| 0 <= lo && lo <= hi && i64::from(hi) <= i64::from(size);
    ensure!(
        inside(x0, x1, width) && inside(y0, y1, height),
        "fade region [{x0}, {x1}) x [{y0}, {y1}) outside the {width}x{height} canvas"
    );
    let _clip = r.rect()?;
    let h = (y1 - y0) as u64;
    let rows = r.pixels(1, h, 4)?;
    let left_x = r.i32()?;
    let left_w = r.u32()?;
    let left = r.pixels(u64::from(left_w), h, 4)?;
    let right_x = r.i32()?;
    let right_w = r.u32()?;
    let right = r.pixels(u64::from(right_w), h, 4)?;
    for (ex, ew) in [(left_x, left_w), (right_x, right_w)] {
        ensure!(
            ew == 0 || (x0 <= ex && i64::from(ex) + i64::from(ew) <= i64::from(x1)),
            "fade edge columns [{ex}, +{ew}) outside the region"
        );
    }
    Ok(FadeRecord {
        x0,
        y0,
        x1,
        y1,
        rows,
        left_x,
        left_w,
        left,
        right_x,
        right_w,
        right,
    })
}

/// `count` little-endian values of `N` bytes each.
fn values<const N: usize, T>(
    r: &mut Reader<'_>,
    count: usize,
    from: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>> {
    let n = count.checked_mul(N).context("array size overflows")?;
    Ok(r.bytes(n)?
        .as_chunks::<N>()
        .0
        .iter()
        .map(|&b| from(b))
        .collect())
}

fn parse_hillshade(r: &mut Reader<'_>, width: u32, height: u32) -> Result<HillshadeRecord> {
    let _flags = r.array::<4>()?;
    let (x0, y0, x1, y1) = (r.i32()?, r.i32()?, r.i32()?, r.i32()?);
    let inside =
        |lo: i32, hi: i32, size: u32| 0 <= lo && lo <= hi && i64::from(hi) <= i64::from(size);
    ensure!(
        inside(x0, x1, width) && inside(y0, y1, height),
        "hillshade region [{x0}, {x1}) x [{y0}, {y1}) outside the {width}x{height} canvas"
    );
    let rgb = r.array::<3>()?;
    let _pad = r.u8()?;
    let grid_width = r.u32()? as usize;
    let grid_height = r.u32()? as usize;
    let cells = grid_width
        .checked_mul(grid_height)
        .context("grid size overflows")?;
    let grid = values(r, cells, f32::from_le_bytes)?;
    // The region is inside the canvas: x1 >= x0 and y1 >= y0.
    let u = values(r, (x1 - x0) as usize, f64::from_le_bytes)?;
    let v = values(r, (y1 - y0) as usize, f64::from_le_bytes)?;
    let record = HillshadeRecord {
        x0,
        y0,
        x1,
        y1,
        rgb,
        grid_width,
        grid,
        u,
        v,
    };
    Blender::new(&record.shade())?;
    Ok(record)
}

fn parse_text<'a>(r: &mut Reader<'a>) -> Result<TextRecord<'a>> {
    let flags = r.u8()?;
    let _pad = r.array::<3>()?;
    let _size_pt = r.f64()?;
    let size_px = r.f64()?;
    let angle = r.f64()?;
    ensure!(
        angle == 0.0,
        "rotated text ({angle} degrees) is not supported"
    );
    ensure!(
        size_px.is_finite() && size_px > 0.0,
        "text size {size_px} px"
    );
    let anchor = r.coords(2)?;
    let color = r.f64s::<4>()?;
    let clip = r.rect()?;
    let text = r.string()?;
    let font_path = r.string()?;
    let n_glyphs = r.u32()?;
    let mut glyphs = Vec::new();
    for _ in 0..n_glyphs {
        let (x, y, w, h) = (r.i32()?, r.i32()?, r.u32()?, r.u32()?);
        let coverage = r.pixels(u64::from(w), u64::from(h), 1)?;
        glyphs.push(Glyph {
            x,
            y,
            w,
            h,
            coverage,
        });
    }
    Ok(TextRecord {
        size_px,
        x: anchor.get(0),
        y: anchor.get(1),
        color,
        clip: (flags & 1 != 0).then_some(clip),
        text,
        font_path,
        glyphs,
    })
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Builder of scene files for tests (the FORMAT.md layout, written by hand).
    pub struct SceneWriter {
        pub width: u32,
        pub height: u32,
        pub wide: bool,
        records: Vec<u8>,
        count: u32,
    }

    pub struct PathSpec<'a> {
        pub fill: Option<[f64; 4]>,
        pub stroke: Option<[f64; 4]>,
        pub width: f64,
        pub cap: u8,
        pub join: u8,
        pub antialiased: bool,
        pub clip: Option<Rect>,
        pub xy: &'a [[f64; 2]],
        pub codes: &'a [u8],
    }

    impl SceneWriter {
        pub fn new(width: u32, height: u32, wide: bool) -> Self {
            Self {
                width,
                height,
                wide,
                records: Vec::new(),
                count: 0,
            }
        }

        fn coord(&self, out: &mut Vec<u8>, v: f64) {
            if self.wide {
                out.extend_from_slice(&v.to_le_bytes());
            } else {
                out.extend_from_slice(&(v as f32).to_le_bytes());
            }
        }

        fn record(&mut self, tag: u8, payload: &[u8]) {
            self.records.push(tag);
            self.records.push(0);
            self.records.extend_from_slice(&0_u16.to_le_bytes());
            self.records
                .extend_from_slice(&(payload.len() as u32).to_le_bytes());
            self.records.extend_from_slice(payload);
            self.count += 1;
        }

        pub fn path(&mut self, spec: &PathSpec<'_>) {
            let mut p = Vec::new();
            let flags = spec.fill.map_or(0, |_| PATH_FILL)
                | spec.stroke.map_or(0, |_| PATH_STROKE)
                | if spec.antialiased {
                    PATH_ANTIALIASED
                } else {
                    0
                }
                | spec.clip.map_or(0, |_| PATH_CLIP_RECT);
            p.extend_from_slice(&[flags, spec.cap, spec.join, 0]);
            p.extend_from_slice(&(spec.codes.len() as u32).to_le_bytes());
            for v in spec
                .fill
                .unwrap_or_default()
                .into_iter()
                .chain(spec.stroke.unwrap_or_default())
            {
                p.extend_from_slice(&v.to_le_bytes());
            }
            p.extend_from_slice(&spec.width.to_le_bytes());
            for v in spec.clip.unwrap_or_default() {
                self.coord(&mut p, v);
            }
            p.extend_from_slice(&0.0_f64.to_le_bytes());
            p.extend_from_slice(&0_u32.to_le_bytes());
            p.extend_from_slice(&(spec.codes.len() as u32).to_le_bytes());
            for &[x, y] in spec.xy {
                self.coord(&mut p, x);
                self.coord(&mut p, y);
            }
            p.extend_from_slice(spec.codes);
            self.record(TAG_PATH, &p);
        }

        /// A fade over [x0, x1) x [y0, y1) with one color per row and edge blocks of `edge` columns.
        pub fn fade(&mut self, region: [i32; 4], rows: &[[u8; 4]], edge: u32, edge_color: [u8; 4]) {
            let [x0, y0, x1, y1] = region;
            let h = (y1 - y0) as usize;
            assert_eq!(rows.len(), h);
            let mut p = vec![1, 0, 0, 0];
            for v in region {
                p.extend_from_slice(&v.to_le_bytes());
            }
            for v in [0.0, 0.0, 0.0, 0.0] {
                self.coord(&mut p, v);
            }
            for row in rows {
                p.extend_from_slice(row);
            }
            for x in [x0, x1 - edge as i32] {
                p.extend_from_slice(&x.to_le_bytes());
                p.extend_from_slice(&edge.to_le_bytes());
                for _ in 0..h * edge as usize {
                    p.extend_from_slice(&edge_color);
                }
            }
            self.record(TAG_FADE, &p);
        }

        /// A text record with glyph bitmaps given as (x, y, w, h, coverage).
        pub fn text(
            &mut self,
            text: &str,
            font: &str,
            size_px: f64,
            anchor: [f64; 2],
            color: [f64; 4],
            glyphs: &[(i32, i32, u32, u32, Vec<u8>)],
        ) {
            let mut p = vec![2, 0, 0, 0];
            for v in [size_px * 72.0 / 300.0, size_px, 0.0] {
                p.extend_from_slice(&v.to_le_bytes());
            }
            self.coord(&mut p, anchor[0]);
            self.coord(&mut p, anchor[1]);
            for v in color {
                p.extend_from_slice(&v.to_le_bytes());
            }
            for v in [0.0, 0.0, 0.0, 0.0] {
                self.coord(&mut p, v);
            }
            for s in [text, font] {
                p.extend_from_slice(&(s.len() as u32).to_le_bytes());
                p.extend_from_slice(s.as_bytes());
            }
            p.extend_from_slice(&(glyphs.len() as u32).to_le_bytes());
            for (x, y, w, h, cov) in glyphs {
                for v in [*x, *y] {
                    p.extend_from_slice(&v.to_le_bytes());
                }
                for v in [*w, *h] {
                    p.extend_from_slice(&v.to_le_bytes());
                }
                p.extend_from_slice(cov);
            }
            self.record(TAG_TEXT, &p);
        }

        /// A hillshade over [x0, x1) x [y0, y1): the alpha grid (`grid_width`
        /// values per row), u (one per column) and v (one per row).
        pub fn hillshade(
            &mut self,
            region: [i32; 4],
            rgb: [u8; 3],
            grid_width: u32,
            grid: &[f32],
            u: &[f64],
            v: &[f64],
        ) {
            let mut p = vec![0, 0, 0, 0];
            for value in region {
                p.extend_from_slice(&value.to_le_bytes());
            }
            p.extend_from_slice(&rgb);
            p.push(0);
            p.extend_from_slice(&grid_width.to_le_bytes());
            p.extend_from_slice(&(grid.len() as u32 / grid_width.max(1)).to_le_bytes());
            for value in grid {
                p.extend_from_slice(&value.to_le_bytes());
            }
            for value in u.iter().chain(v) {
                p.extend_from_slice(&value.to_le_bytes());
            }
            self.record(TAG_HILLSHADE, &p);
        }

        pub fn finish(&self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(MAGIC);
            out.extend_from_slice(&VERSION.to_le_bytes());
            out.extend_from_slice(&(if self.wide { 8_u16 } else { 4 }).to_le_bytes());
            out.extend_from_slice(&self.width.to_le_bytes());
            out.extend_from_slice(&self.height.to_le_bytes());
            out.extend_from_slice(&300.0_f32.to_le_bytes());
            out.extend_from_slice(&1_u32.to_le_bytes());
            out.extend_from_slice(&self.count.to_le_bytes());
            out.extend_from_slice(&4_u32.to_le_bytes());
            out.extend_from_slice(b"test");
            out.extend_from_slice(&self.records);
            out
        }
    }

    fn square(writer: &mut SceneWriter) {
        writer.path(&PathSpec {
            fill: Some([0.25, 0.5, 0.75, 1.0]),
            stroke: Some([1.0, 0.0, 0.0, 0.5]),
            width: 2.5,
            cap: 2,
            join: 1,
            antialiased: true,
            clip: Some([1.0, 2.0, 30.0, 31.0]),
            xy: &[[1.5, 2.5], [10.0, 2.5], [10.0, 9.0], [0.0, 0.0]],
            codes: &[MOVETO, LINETO, LINETO, CLOSEPOLY],
        });
    }

    #[test]
    fn round_trip_both_coordinate_sizes() {
        for wide in [false, true] {
            let mut w = SceneWriter::new(40, 30, wide);
            square(&mut w);
            w.fade(
                [0, 10, 40, 12],
                &[[1, 2, 3, 4], [5, 6, 7, 8]],
                2,
                [9, 9, 9, 9],
            );
            w.text(
                "A B",
                "fonts/x.ttf",
                12.5,
                [3.25, 20.0],
                [1.0, 1.0, 1.0, 0.7],
                &[(3, 10, 2, 1, vec![7, 200])],
            );
            let data = w.finish();
            let scene = parse(&data).unwrap();
            assert_eq!((scene.width, scene.height, scene.dpi), (40, 30, 300.0));
            assert_eq!(scene.coord_bytes, if wide { 8 } else { 4 });
            assert_eq!(scene.layers, vec!["test"]);
            assert_eq!(scene.records.len(), 3);
            let Record::Path(p) = &scene.records[0] else {
                panic!("not a path")
            };
            assert_eq!(p.fill, Some([0.25, 0.5, 0.75, 1.0]));
            assert_eq!(p.stroke, Some([1.0, 0.0, 0.0, 0.5]));
            assert_eq!(
                (p.stroke_width, p.cap, p.join, p.antialiased),
                (2.5, 2, 1, true)
            );
            assert_eq!(p.clip, Some([1.0, 2.0, 30.0, 31.0]));
            assert_eq!(p.xy.get(7), 0.0);
            assert_eq!((p.xy.get(0), p.xy.get(1), p.xy.get(4)), (1.5, 2.5, 10.0));
            assert_eq!(p.codes, &[MOVETO, LINETO, LINETO, CLOSEPOLY]);
            let Record::Fade(f) = &scene.records[1] else {
                panic!("not a fade")
            };
            assert_eq!((f.x0, f.y0, f.x1, f.y1), (0, 10, 40, 12));
            assert_eq!(f.rows, &[1, 2, 3, 4, 5, 6, 7, 8]);
            assert_eq!((f.left_x, f.left_w, f.right_x, f.right_w), (0, 2, 38, 2));
            assert_eq!(f.left.len(), 16);
            let Record::Text(t) = &scene.records[2] else {
                panic!("not a text")
            };
            assert_eq!(
                (t.text, t.font_path, t.size_px, t.x, t.y),
                ("A B", "fonts/x.ttf", 12.5, 3.25, 20.0)
            );
            assert_eq!(t.color, [1.0, 1.0, 1.0, 0.7]);
            assert_eq!(t.glyphs.len(), 1);
            assert_eq!(
                (t.glyphs[0].x, t.glyphs[0].w, t.glyphs[0].coverage),
                (3, 2, &[7_u8, 200][..])
            );
        }
    }

    #[test]
    fn hillshade_round_trip_and_invalid_records() {
        let write = |region: [i32; 4], grid: &[f32], u: &[f64], v: &[f64]| {
            let mut w = SceneWriter::new(40, 30, true);
            w.hillshade(region, [10, 20, 30], 2, grid, u, v);
            w.finish()
        };
        let good = write(
            [3, 4, 6, 6],
            &[0.0, 0.25, 0.5, 1.0],
            &[0.0, 0.5, 1.0],
            &[1.0, 0.0],
        );
        let scene = parse(&good).unwrap();
        let Record::Hillshade(h) = &scene.records[0] else {
            panic!("not a hillshade")
        };
        assert_eq!((h.x0, h.y0, h.x1, h.y1, h.rgb), (3, 4, 6, 6, [10, 20, 30]));
        assert_eq!(
            (h.grid_width, h.grid.as_slice()),
            (2, &[0.0, 0.25, 0.5, 1.0][..])
        );
        assert_eq!(
            (h.u.as_slice(), h.v.as_slice()),
            (&[0.0, 0.5, 1.0][..], &[1.0, 0.0][..])
        );
        for len in 0..good.len() {
            assert!(parse(&good[..len]).is_err(), "truncated at {len} parsed");
        }
        let error = |data: Vec<u8>| format!("{:#}", parse(&data).unwrap_err());
        assert!(error(write([30, 4, 41, 6], &[0.5; 4], &[0.0; 11], &[0.0; 2])).contains("outside"));
        assert!(error(write([3, 4, 2, 6], &[0.5; 4], &[], &[0.0; 2])).contains("outside"));
        assert!(
            error(write(
                [3, 4, 6, 6],
                &[0.5, 1.5, 0.0, 0.0],
                &[0.0; 3],
                &[0.0; 2]
            ))
            .contains("not in 0 to 1")
        );
        assert!(
            error(write(
                [3, 4, 6, 6],
                &[0.5; 4],
                &[0.0, f64::NAN, 0.0],
                &[0.0; 2]
            ))
            .contains("not finite")
        );
        assert!(error(write([3, 4, 6, 6], &[], &[0.0; 3], &[0.0; 2])).contains("at least 1x1"));
    }

    #[test]
    fn every_truncation_is_an_error() {
        let mut w = SceneWriter::new(40, 30, false);
        square(&mut w);
        w.fade(
            [0, 10, 40, 12],
            &[[1, 2, 3, 4], [5, 6, 7, 8]],
            2,
            [9, 9, 9, 9],
        );
        w.text(
            "A",
            "f.ttf",
            12.0,
            [3.0, 20.0],
            [1.0; 4],
            &[(3, 10, 2, 1, vec![7, 200])],
        );
        let data = w.finish();
        for len in 0..data.len() {
            assert!(parse(&data[..len]).is_err(), "truncated at {len} parsed");
        }
        let mut longer = data.clone();
        longer.push(0);
        assert!(parse(&longer).is_err(), "trailing byte accepted");
    }

    #[test]
    fn invalid_headers_and_records_are_errors() {
        let mut w = SceneWriter::new(40, 30, false);
        square(&mut w);
        let good = w.finish();
        assert!(parse(&good).is_ok());
        let patch = |offset: usize, bytes: &[u8]| {
            let mut d = good.clone();
            d[offset..offset + bytes.len()].copy_from_slice(bytes);
            parse(&d).unwrap_err().to_string()
        };
        assert!(patch(0, b"X").contains("magic"));
        assert!(patch(8, &2_u16.to_le_bytes()).contains("version"));
        assert!(patch(10, &3_u16.to_le_bytes()).contains("coordinate size"));
        assert!(patch(12, &0_u32.to_le_bytes()).contains("canvas"));
        assert!(patch(16, &99_999_u32.to_le_bytes()).contains("canvas"));
        // First record: header after the 32-byte header and the layer name (4 + 4 bytes).
        let rec = HEADER_BYTES + 8;
        assert!(
            format!(
                "{:#}",
                parse(&{
                    let mut d = good.clone();
                    d[rec] = 9;
                    d
                })
                .unwrap_err()
            )
            .contains("unknown record tag")
        );
        // Payload length one byte longer than the file.
        let len = u32::from_le_bytes(good[rec + 4..rec + 8].try_into().unwrap());
        assert!(
            format!(
                "{:#}",
                parse(&{
                    let mut d = good.clone();
                    d[rec + 4..rec + 8].copy_from_slice(&(len + 1).to_le_bytes());
                    d
                })
                .unwrap_err()
            )
            .contains("truncated")
        );
        // An unsupported path code.
        let last = good.len() - 1;
        let mut d = good.clone();
        d[last] = 4;
        assert!(format!("{:#}", parse(&d).unwrap_err()).contains("path code 4"));
    }
}
