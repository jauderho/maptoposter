//! The map part of the display list, built from a prepared bundle
//! (`maptoposter/BUNDLE_FORMAT.md`) and a layout (LAYOUT.md): one path per
//! polygon, line or combined road class, cleaned as Agg cleans it
//! (cleanup.rs), in the layout's draw order. Each path is a scene
//! `PathRecord` (FORMAT.md), so it renders as a recorded scene does.

use rayon::prelude::*;
use thiserror::Error;

use crate::bundle::{Bundle, BundleError};
use crate::cleanup::{Cleanup, CleanupError};
use crate::layout::{Cap, Geometry, Join, Layer, Layout, Twins};
use crate::scene::{Coords, LINETO, MOVETO, PathRecord};

/// Road classes in the bundle (`ROAD_CLASSES`, bundle.rs `LAYOUT`).
pub const ROAD_CLASS_COUNT: u8 = 6;

#[derive(Debug, Error)]
pub enum MapError {
    #[error(transparent)]
    Bundle(#[from] BundleError),
    #[error("layer {index} ({label}): {source}")]
    Cleanup {
        index: usize,
        label: String,
        source: CleanupError,
    },
    #[error("bundle arrays {0}: {1}")]
    Arrays(String, &'static str),
    #[error("layer {0}: road class {1} out of range")]
    RoadClass(usize, u8),
}

/// One cleaned path and its style: a scene PATH record with owned arrays.
#[derive(Debug, Clone, PartialEq)]
pub struct MapPath {
    /// Index of its layer in the layout.
    pub layer: usize,
    pub fill: Option<[f64; 4]>,
    pub stroke: Option<[f64; 4]>,
    pub stroke_width: f64,
    /// FORMAT.md codes: 0 butt, 1 round, 2 projecting.
    pub cap: u8,
    /// FORMAT.md codes: 0 miter, 1 round, 2 bevel.
    pub join: u8,
    pub antialiased: bool,
    pub clip: Option<[f64; 4]>,
    /// x0, y0, x1, y1, ... in canvas pixels, y down.
    pub xy: Vec<f64>,
    pub codes: Vec<u8>,
}

impl MapPath {
    /// The path as a scene record (borrows the arrays).
    #[must_use]
    pub fn record(&self) -> PathRecord<'_> {
        PathRecord {
            fill: self.fill,
            stroke: self.stroke,
            stroke_width: self.stroke_width,
            cap: self.cap,
            join: self.join,
            antialiased: self.antialiased,
            clip: self.clip,
            xy: Coords::from_f64(&self.xy),
            codes: &self.codes,
        }
    }
}

/// A source path: interleaved coordinates and codes (None: MOVETO then LINETOs).
enum Source<'a> {
    Borrowed(&'a [f64], Option<&'a [u8]>),
    Owned(Vec<f64>, Vec<u8>),
}

/// Offsets that cut `len` items into runs: from 0 to len, not decreasing.
fn check_offsets(name: &str, offsets: &[i64], len: usize) -> Result<Vec<usize>, MapError> {
    let bad = || MapError::Arrays(name.to_owned(), "offsets out of range");
    let out: Vec<usize> = offsets
        .iter()
        .map(|&o| usize::try_from(o).map_err(|_| bad()))
        .collect::<Result<_, _>>()?;
    if out.first() != Some(&0) || out.last() != Some(&len) || out.windows(2).any(|w| w[0] > w[1]) {
        return Err(bad());
    }
    Ok(out)
}

/// The combined path of one road class (render/roads.py `_combined_road_paths`):
/// the drawn edges of the class in edge order, each a MOVETO and LINETOs.
fn road_path(bundle: &Bundle, class: u8, twins: Twins) -> Result<(Vec<f64>, Vec<u8>), MapError> {
    let coords = bundle.f64("road_coords")?;
    let classes = bundle.u8("road_classes")?;
    let twin = bundle.bool("road_twins")?;
    let offsets = check_offsets(
        "road_offsets",
        bundle.i64("road_offsets")?,
        coords.len() / 2,
    )?;
    if classes.len() + 1 != offsets.len() || twin.len() != classes.len() {
        return Err(MapError::Arrays(
            "road_*".to_owned(),
            "lengths do not match",
        ));
    }
    let (mut xy, mut codes) = (Vec::new(), Vec::new());
    for (e, (&c, &t)) in classes.iter().zip(twin).enumerate() {
        if c != class || (twins == Twins::Drop && t != 0) {
            continue;
        }
        let (a, b) = (offsets[e], offsets[e + 1]);
        xy.extend_from_slice(&coords[2 * a..2 * b]);
        codes.extend((a..b).map(|k| if k == a { MOVETO } else { LINETO }));
    }
    Ok((xy, codes))
}

/// The source paths of a layer, in matplotlib's order.
fn sources<'a>(
    bundle: &'a Bundle,
    layer: &'a Layer,
    index: usize,
) -> Result<Vec<Source<'a>>, MapError> {
    Ok(match &layer.geometry {
        Geometry::Path { vertices, codes } => vec![Source::Owned(
            vertices.iter().flatten().copied().collect(),
            codes.clone().unwrap_or_default(),
        )],
        Geometry::Polygons { layer: name } => {
            let prefix = format!("polygons/{name}");
            let vertices = bundle.f64(&format!("{prefix}/vertices"))?;
            let codes = bundle.u8(&format!("{prefix}/codes"))?;
            if codes.len() * 2 != vertices.len() {
                return Err(MapError::Arrays(
                    prefix,
                    "codes and vertices differ in length",
                ));
            }
            let offsets = check_offsets(
                &prefix,
                bundle.i64(&format!("{prefix}/offsets"))?,
                codes.len(),
            )?;
            offsets
                .windows(2)
                .map(|w| Source::Borrowed(&vertices[2 * w[0]..2 * w[1]], Some(&codes[w[0]..w[1]])))
                .collect()
        }
        Geometry::Lines { layer: name } => {
            let prefix = format!("lines/{name}");
            let coords = bundle.f64(&format!("{prefix}/coords"))?;
            let offsets = check_offsets(
                &prefix,
                bundle.i64(&format!("{prefix}/offsets"))?,
                coords.len() / 2,
            )?;
            offsets
                .windows(2)
                .map(|w| Source::Borrowed(&coords[2 * w[0]..2 * w[1]], None))
                .collect()
        }
        Geometry::Roads { road_class, twins } => {
            if *road_class >= ROAD_CLASS_COUNT {
                return Err(MapError::RoadClass(index, *road_class));
            }
            let (xy, codes) = road_path(bundle, *road_class, *twins)?;
            vec![Source::Owned(xy, codes)]
        }
    })
}

fn has_codes(geometry: &Geometry) -> bool {
    match geometry {
        Geometry::Path { codes, .. } => codes.is_some(),
        Geometry::Polygons { .. } | Geometry::Roads { .. } => true,
        Geometry::Lines { .. } => false,
    }
}

/// The map paths of every layer, in draw order (paths cleaned in parallel).
pub fn build(bundle: &Bundle, layout: &Layout) -> Result<Vec<MapPath>, MapError> {
    let canvas = [f64::from(layout.width), f64::from(layout.height)];
    let mut jobs = Vec::new();
    for (index, layer) in layout.layers.iter().enumerate() {
        for source in sources(bundle, layer, index)? {
            jobs.push((index, layer, source));
        }
    }
    jobs.into_par_iter()
        .map(|(index, layer, source)| {
            let cleanup = Cleanup {
                affine: layer.affine,
                has_codes: has_codes(&layer.geometry),
                // As Agg: stroke-only paths are clipped to the canvas.
                clip: layer.fill.is_none().then_some(canvas),
                snap: layer.snap_mode(),
                stroke_width: layer.stroke_width,
            };
            let (xy, codes) = match &source {
                Source::Borrowed(xy, codes) => (*xy, *codes),
                Source::Owned(xy, codes) => (
                    xy.as_slice(),
                    has_codes(&layer.geometry).then_some(codes.as_slice()),
                ),
            };
            let (mut out_xy, mut out_codes) = (Vec::new(), Vec::new());
            cleanup
                .run(xy, codes, &mut out_xy, &mut out_codes)
                .map_err(|source| MapError::Cleanup {
                    index,
                    label: layer.label.clone(),
                    source,
                })?;
            Ok(MapPath {
                layer: index,
                fill: layer.fill,
                stroke: layer.stroke,
                stroke_width: layer.stroke_width,
                cap: match layer.cap {
                    Cap::Butt => 0,
                    Cap::Round => 1,
                    Cap::Projecting => 2,
                },
                join: match layer.join {
                    Join::Miter => 0,
                    Join::Round => 1,
                    Join::Bevel => 2,
                },
                antialiased: layer.antialiased,
                clip: layer.clip_rect,
                xy: out_xy,
                codes: out_codes,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::CLOSEPOLY;
    use std::path::PathBuf;

    fn fixture() -> Bundle {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../test/fixtures/bundle/small.mtpb");
        Bundle::open(&path).expect("fixture")
    }

    /// A layout of the given geometries: identity affine, 100x100 canvas.
    fn layout(geometries: &[&str], fill: bool) -> Layout {
        let layers: Vec<String> = geometries
            .iter()
            .map(|g| {
                format!(
                    r#"{{"label": "l", "geometry": {g}, "source": "draw_path_collection",
                    "affine": [1, 0, 0, 1, 0, 0], "fill": {}, "stroke": [1, 1, 1, 1],
                    "stroke_width": 1, "cap": "butt", "join": "round", "antialiased": true,
                    "clip_rect": [0, 0, 100, 100], "snap": false, "simplify": false}}"#,
                    if fill { "[0, 0, 0, 1]" } else { "null" }
                )
            })
            .collect();
        Layout::parse(&format!(
            r#"{{"format": "maptoposter-layout", "version": 1, "width": 100, "height": 100,
            "dpi": 300, "layers": [{}]}}"#,
            layers.join(",")
        ))
        .expect("layout")
    }

    #[test]
    fn combined_road_paths_follow_class_and_twins() {
        let b = fixture();
        // Edges: [0, 2) class 0, [2, 5) class 1 (a twin), [5, 9) class 5.
        let (xy, codes) = road_path(&b, 1, Twins::Keep).expect("keep");
        assert_eq!(xy, [2.0, 2.5, 3.0, 3.5, 4.0, 4.5]);
        assert_eq!(codes, [MOVETO, LINETO, LINETO]);
        let (xy, codes) = road_path(&b, 1, Twins::Drop).expect("drop");
        assert!(xy.is_empty() && codes.is_empty());
        let (xy, codes) = road_path(&b, 5, Twins::Drop).expect("class 5");
        assert_eq!(xy.len(), 8);
        assert_eq!(codes, [MOVETO, LINETO, LINETO, LINETO]);
    }

    #[test]
    fn builds_one_path_per_polygon_and_line_in_layer_order() {
        let b = fixture();
        let l = layout(
            &[
                r#"{"kind": "lines", "layer": "rail"}"#,
                r#"{"kind": "polygons", "layer": "water"}"#,
                r#"{"kind": "roads", "road_class": 0, "twins": "drop"}"#,
            ],
            false,
        );
        let paths = build(&b, &l).expect("build");
        let layers: Vec<usize> = paths.iter().map(|p| p.layer).collect();
        assert_eq!(layers, [0, 0, 1, 2]);
        // Lines have no codes: MOVETO then LINETOs.
        assert_eq!(paths[0].codes, [MOVETO, LINETO]);
        assert_eq!(paths[0].xy, [1.0, 2.0, 3.0, 4.0]);
        // Stroke-only paths are clipped to the canvas (grown by 1 px): the
        // water polygon is inside it and keeps its two CLOSEPOLYs.
        assert_eq!(
            paths[2].codes.iter().filter(|&&c| c == CLOSEPOLY).count(),
            2
        );
        let record = paths[1].record();
        assert_eq!((record.xy.get(0), record.codes.len()), (5.0, 3));
        assert_eq!(record.clip, Some([0.0, 0.0, 100.0, 100.0]));
    }

    #[test]
    fn missing_arrays_and_bad_classes_are_errors() {
        let b = fixture();
        let missing = layout(&[r#"{"kind": "polygons", "layer": "parks"}"#], true);
        assert!(matches!(
            build(&b, &missing),
            Err(MapError::Bundle(BundleError::Missing(_)))
        ));
        let class = layout(
            &[r#"{"kind": "roads", "road_class": 6, "twins": "keep"}"#],
            false,
        );
        assert!(matches!(build(&b, &class), Err(MapError::RoadClass(0, 6))));
    }

    #[test]
    fn offsets_must_cover_the_array() {
        assert!(check_offsets("x", &[0, 2, 5], 5).is_ok());
        for bad in [&[1, 5][..], &[0, 4], &[0, 3, 2, 5], &[0, -1, 5], &[]] {
            assert!(check_offsets("x", bad, 5).is_err(), "{bad:?}");
        }
    }
}
