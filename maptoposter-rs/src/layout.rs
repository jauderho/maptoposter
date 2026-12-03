//! The map layout of a poster (LAYOUT.md), written by `export_layout.py`:
//! canvas, dpi and, in draw order, each map layer's geometry source,
//! data-to-pixel affine and Agg drawing style.

use std::path::Path;

use serde::Deserialize;
use thiserror::Error;

use crate::cleanup::Snap;
use crate::scene::MAX_SIDE;

pub const FORMAT: &str = "maptoposter-layout";
/// Version 2 adds `extras_at`, version 3 the `roads_separate` geometry;
/// version 1 and 2 layouts are still read.
pub const VERSION: u32 = 3;
/// Road classes in the bundle (`ROAD_CLASSES`, bundle.rs `LAYOUT`).
pub const ROAD_CLASSES: usize = 6;

#[derive(Debug, Error)]
pub enum LayoutError {
    #[error("cannot read the layout: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid layout JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("not a layout file (format {0:?})")]
    Format(String),
    #[error("layout version {0}, expected 1 to {VERSION}")]
    Version(u32),
    #[error("canvas {0}x{1} outside 1..={MAX_SIDE}")]
    Canvas(u32, u32),
    #[error("dpi {0} is not positive")]
    Dpi(f64),
    #[error("extras_at: {0}")]
    ExtrasAt(&'static str),
    #[error("layer {index} ({label}): {reason}")]
    Layer {
        index: usize,
        label: String,
        reason: String,
    },
}

/// Where a layer's paths come from.
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Geometry {
    /// One path given in the layout (figure and axes backgrounds); codes
    /// None: a Path without codes.
    Path {
        vertices: Vec<[f64; 2]>,
        codes: Option<Vec<u8>>,
    },
    /// Bundle `polygons/<layer>/*`: one path per polygon, with codes.
    Polygons { layer: String },
    /// Bundle `lines/<layer>/*`: one path per line, without codes.
    Lines { layer: String },
    /// The combined path of one road class (render/roads.py
    /// `_combined_road_paths`): `road_class` indexes ROAD_CLASSES.
    Roads { road_class: u8, twins: Twins },
    /// Version 3: one path per road edge in edge order (render/roads.py,
    /// `--road-render separate`), each drawn with the stroke and width of
    /// its class (indexed by road class; null stroke: line width 0).
    RoadsSeparate {
        twins: Twins,
        strokes: Vec<Option<[f64; 4]>>,
        stroke_widths: Vec<f64>,
    },
}

/// `--road-twins`.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Twins {
    Keep,
    Drop,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    DrawPath,
    DrawPathCollection,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Cap {
    Butt,
    Round,
    Projecting,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Join {
    Miter,
    Round,
    Bevel,
}

/// One drawn map layer.
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub label: String,
    pub geometry: Geometry,
    pub source: Source,
    /// matplotlib affine `[a, b, c, d, e, f]`: data to canvas pixels, y down.
    pub affine: [f64; 6],
    /// Straight RGBA in [0, 1], as matplotlib passes it to Agg.
    pub fill: Option<[f64; 4]>,
    pub stroke: Option<[f64; 4]>,
    /// Pixels (points * dpi / 72); used for snapping even without a stroke.
    pub stroke_width: f64,
    pub cap: Cap,
    pub join: Join,
    pub antialiased: bool,
    /// x0, y0, x1, y1 in canvas pixels, y down.
    pub clip_rect: Option<[f64; 4]>,
    /// `gc.get_snap()`: null auto, true, false.
    pub snap: Option<bool>,
    /// Agg would simplify the path (not supported: always false in posters).
    pub simplify: bool,
}

impl Layer {
    #[must_use]
    pub fn snap_mode(&self) -> Snap {
        match self.snap {
            None => Snap::Auto,
            Some(true) => Snap::On,
            Some(false) => Snap::Off,
        }
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Layout {
    pub format: String,
    pub version: u32,
    pub width: u32,
    pub height: u32,
    pub dpi: f64,
    pub layers: Vec<Layer>,
    /// Version 2: for each extra record, the map layers drawn before it (not
    /// decreasing, at most the layer count). None: every extra record after the map.
    #[serde(default)]
    pub extras_at: Option<Vec<usize>>,
}

impl Layout {
    /// Read and validate a layout file.
    pub fn open(path: &Path) -> Result<Self, LayoutError> {
        Self::parse(&std::fs::read_to_string(path)?)
    }

    /// Parse and validate layout JSON (extra top-level keys, such as
    /// `crop_inches`, `bundle` and `cli_args`, are information only).
    pub fn parse(text: &str) -> Result<Self, LayoutError> {
        let layout: Self = serde_json::from_str(text)?;
        if layout.format != FORMAT {
            return Err(LayoutError::Format(layout.format));
        }
        if !(1..=VERSION).contains(&layout.version) {
            return Err(LayoutError::Version(layout.version));
        }
        if let Some(at) = &layout.extras_at {
            if layout.version < 2 {
                return Err(LayoutError::ExtrasAt("needs layout version 2"));
            }
            if !at.is_sorted() || at.last().is_some_and(|&n| n > layout.layers.len()) {
                return Err(LayoutError::ExtrasAt(
                    "must not decrease and must be at most the layer count",
                ));
            }
        }
        let side = 1..=MAX_SIDE;
        if !side.contains(&layout.width) || !side.contains(&layout.height) {
            return Err(LayoutError::Canvas(layout.width, layout.height));
        }
        if !(layout.dpi.is_finite() && layout.dpi > 0.0) {
            return Err(LayoutError::Dpi(layout.dpi));
        }
        for (index, layer) in layout.layers.iter().enumerate() {
            let fail = |reason: &str| LayoutError::Layer {
                index,
                label: layer.label.clone(),
                reason: reason.to_owned(),
            };
            if layer.simplify {
                return Err(fail("path simplification is not supported"));
            }
            if !layer.affine.iter().all(|v| v.is_finite()) {
                return Err(fail("affine is not finite"));
            }
            if !(layer.stroke_width.is_finite() && layer.stroke_width >= 0.0) {
                return Err(fail("stroke width is not finite and >= 0"));
            }
            match &layer.geometry {
                Geometry::Path {
                    vertices,
                    codes: Some(codes),
                } if codes.len() != vertices.len() => {
                    return Err(fail("path codes and vertices differ in length"));
                }
                Geometry::RoadsSeparate {
                    strokes,
                    stroke_widths,
                    ..
                } => {
                    if layout.version < 3 {
                        return Err(fail("roads_separate needs layout version 3"));
                    }
                    if strokes.len() != ROAD_CLASSES || stroke_widths.len() != ROAD_CLASSES {
                        return Err(fail("not one stroke and stroke width per road class"));
                    }
                    if !stroke_widths.iter().all(|w| w.is_finite() && *w >= 0.0) {
                        return Err(fail("class stroke widths are not finite and >= 0"));
                    }
                }
                _ => {}
            }
        }
        Ok(layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = r#"{"format": "maptoposter-layout", "version": 1, "width": 40, "height": 30,
        "dpi": 300.0, "crop_inches": [0, 0, 1, 1], "layers": [
        {"label": "bg", "geometry": {"kind": "path", "vertices": [[0, 0], [1, 0], [1, 1]], "codes": [1, 2, 79]},
         "source": "draw_path", "affine": [40, 0, 0, -30, 0, 30], "fill": [0, 0, 0, 1], "stroke": null,
         "stroke_width": 0, "cap": "butt", "join": "miter", "antialiased": false, "clip_rect": null,
         "snap": null, "simplify": false},
        {"label": "roads", "geometry": {"kind": "roads", "road_class": 5, "twins": "drop"},
         "source": "draw_path_collection", "affine": [0.9, 0, 0, -0.9, 1.5, 2.5], "fill": null,
         "stroke": [0.5, 0.5, 0.5, 1], "stroke_width": 1.9666666666666666, "cap": "projecting",
         "join": "round", "antialiased": true, "clip_rect": [1, 2, 39, 29], "snap": true, "simplify": false}]}"#;

    #[test]
    fn parses_every_field() {
        let layout = Layout::parse(GOOD).expect("layout");
        assert_eq!((layout.width, layout.height, layout.dpi), (40, 30, 300.0));
        let [bg, roads] = &layout.layers[..] else {
            panic!("two layers");
        };
        assert_eq!(
            bg.geometry,
            Geometry::Path {
                vertices: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
                codes: Some(vec![1, 2, 79])
            }
        );
        assert_eq!((bg.source, bg.snap_mode()), (Source::DrawPath, Snap::Auto));
        assert_eq!(
            roads.geometry,
            Geometry::Roads {
                road_class: 5,
                twins: Twins::Drop
            }
        );
        assert_eq!(roads.stroke_width, 1.9666666666666666);
        assert_eq!((roads.cap, roads.join), (Cap::Projecting, Join::Round));
        assert_eq!(roads.clip_rect, Some([1.0, 2.0, 39.0, 29.0]));
        assert_eq!(roads.snap_mode(), Snap::On);
    }

    #[test]
    fn rejects_invalid_layouts() {
        let bad = |from: &str, to: &str| {
            let text = GOOD.replacen(from, to, 1);
            assert_ne!(text, GOOD, "{from}");
            Layout::parse(&text).unwrap_err().to_string()
        };
        assert!(bad("maptoposter-layout", "x").contains("not a layout"));
        assert!(bad(r#""version": 1"#, r#""version": 4"#).contains("version 4"));
        assert!(bad(r#""version": 1"#, r#""version": 0"#).contains("version 0"));
        assert!(bad(r#""version": 1"#, r#""version": 1, "extras_at": [2]"#).contains("version 2"));
        let v2 = |at: &str| {
            GOOD.replacen(
                r#""version": 1"#,
                &format!(r#""version": 2, "extras_at": {at}"#),
                1,
            )
        };
        assert!(Layout::parse(&v2("[0, 2, 2]")).is_ok());
        assert!(
            Layout::parse(&v2("[1, 0]"))
                .unwrap_err()
                .to_string()
                .contains("decrease")
        );
        assert!(
            Layout::parse(&v2("[3]"))
                .unwrap_err()
                .to_string()
                .contains("layer count")
        );
        assert!(bad(r#""width": 40"#, r#""width": 0"#).contains("canvas"));
        assert!(bad(r#""dpi": 300.0"#, r#""dpi": -1"#).contains("dpi"));
        assert!(bad(r#""simplify": false}"#, r#""simplify": true}"#).contains("simplification"));
        assert!(bad(r#""codes": [1, 2, 79]"#, r#""codes": [1, 2]"#).contains("differ in length"));
        assert!(bad(r#""kind": "roads""#, r#""kind": "circles""#).contains("JSON"));
        assert!(bad(r#""cap": "butt""#, r#""cap": "flat""#).contains("JSON"));
        assert!(bad(r#""snap": null,"#, r#""snap": null, "extra": 1,"#).contains("JSON"));
        assert!(Layout::parse("{").is_err());
    }

    /// GOOD as version 3, its road layer `roads_separate` with these class strokes and widths.
    fn separate(strokes: &str, widths: &str) -> String {
        GOOD.replacen(r#""version": 1"#, r#""version": 3"#, 1).replacen(
            r#"{"kind": "roads", "road_class": 5, "twins": "drop"}"#,
            &format!(
                r#"{{"kind": "roads_separate", "twins": "keep", "strokes": {strokes}, "stroke_widths": {widths}}}"#
            ),
            1,
        )
    }

    const STROKES: &str =
        "[[1, 0, 0, 1], [0, 1, 0, 1], null, [0, 0, 1, 0.5], [1, 1, 1, 1], [0, 0, 0, 1]]";
    const WIDTHS: &str = "[4.5, 3.25, 0, 1, 0.5, 0.25]";

    #[test]
    fn parses_separate_roads() {
        let layout = Layout::parse(&separate(STROKES, WIDTHS)).expect("layout");
        assert_eq!(
            layout.layers[1].geometry,
            Geometry::RoadsSeparate {
                twins: Twins::Keep,
                strokes: vec![
                    Some([1.0, 0.0, 0.0, 1.0]),
                    Some([0.0, 1.0, 0.0, 1.0]),
                    None,
                    Some([0.0, 0.0, 1.0, 0.5]),
                    Some([1.0, 1.0, 1.0, 1.0]),
                    Some([0.0, 0.0, 0.0, 1.0]),
                ],
                stroke_widths: vec![4.5, 3.25, 0.0, 1.0, 0.5, 0.25],
            }
        );
    }

    #[test]
    fn rejects_invalid_separate_roads() {
        let error = |text: &str| Layout::parse(text).unwrap_err().to_string();
        // Version 1 and 2 layouts have no roads_separate.
        for version in [1, 2] {
            let text = separate(STROKES, WIDTHS).replacen(
                r#""version": 3"#,
                &format!(r#""version": {version}"#),
                1,
            );
            assert!(error(&text).contains("needs layout version 3"), "{version}");
        }
        // One stroke and one width per road class.
        assert!(error(&separate("[null]", WIDTHS)).contains("per road class"));
        assert!(error(&separate(STROKES, "[1, 2, 3, 4, 5, 6, 7]")).contains("per road class"));
        assert!(error(&separate("[]", "[]")).contains("per road class"));
        assert!(error(&separate(STROKES, "[1, 2, 3, 4, 5, -1]")).contains("finite"));
        assert!(error(&separate(STROKES, "[1, 2, 3, 4, 5, 1e999]")).contains("JSON"));
        assert!(
            error(&separate(
                "[[1, 0, 0], null, null, null, null, null]",
                WIDTHS
            ))
            .contains("JSON")
        );
        let missing = separate(STROKES, WIDTHS).replacen(
            r#", "stroke_widths": [4.5, 3.25, 0, 1, 0.5, 0.25]"#,
            "",
            1,
        );
        assert!(error(&missing).contains("JSON"));
        let road_class = separate(STROKES, WIDTHS).replacen(
            r#""twins": "keep""#,
            r#""twins": "keep", "road_class": 1"#,
            1,
        );
        assert!(error(&road_class).contains("JSON"));
    }
}
