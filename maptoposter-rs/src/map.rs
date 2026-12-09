//! The map part of the display list, built from a prepared bundle
//! (`maptoposter/BUNDLE_FORMAT.md`) and a layout (LAYOUT.md): one path per
//! polygon, line, combined road class or road edge, cleaned as Agg cleans
//! it (cleanup.rs), in the layout's draw order. Each path is a scene
//! `PathRecord` (FORMAT.md), so it renders as a recorded scene does.

use rayon::prelude::*;
use thiserror::Error;

use crate::bundle::{Bundle, BundleError};
use crate::cleanup::{Cleanup, CleanupError};
use crate::layout::{Cap, Geometry, Join, Layer, Layout, ROAD_CLASSES, Twins};
use crate::scene::{Coords, LINETO, MOVETO, PathRecord};

/// Road classes in the bundle (`ROAD_CLASSES`, bundle.rs `LAYOUT`).
pub const ROAD_CLASS_COUNT: u8 = ROAD_CLASSES as u8;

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
    #[error("layer {0}: road edge {1} has class {2}, out of range")]
    EdgeClass(usize, usize, u8),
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
    /// The road class whose stroke the path has (`roads_separate`), else None: the layer's stroke.
    pub road_class: Option<u8>,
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

/// The road arrays of a bundle (BUNDLE_FORMAT.md), lengths checked.
struct Roads<'a> {
    /// x0, y0, x1, y1, ...
    coords: &'a [f64],
    /// Edge e is vertices `offsets[e]..offsets[e + 1]`.
    offsets: Vec<usize>,
    classes: &'a [u8],
    /// Reverse twin flags (0 or 1).
    twins: &'a [u8],
}

impl<'a> Roads<'a> {
    fn open(bundle: &'a Bundle) -> Result<Self, MapError> {
        let coords = bundle.f64("road_coords")?;
        let classes = bundle.u8("road_classes")?;
        let twins = bundle.bool("road_twins")?;
        let offsets = check_offsets(
            "road_offsets",
            bundle.i64("road_offsets")?,
            coords.len() / 2,
        )?;
        if classes.len() + 1 != offsets.len() || twins.len() != classes.len() {
            return Err(MapError::Arrays(
                "road_*".to_owned(),
                "lengths do not match",
            ));
        }
        Ok(Self {
            coords,
            offsets,
            classes,
            twins,
        })
    }

    /// The drawn edges in edge order (twins left out with `Drop`): index and class.
    fn drawn(&self, twins: Twins) -> impl Iterator<Item = (usize, u8)> + '_ {
        self.classes
            .iter()
            .zip(self.twins)
            .enumerate()
            .filter(move |&(_, (_, &t))| twins == Twins::Keep || t == 0)
            .map(|(e, (&c, _))| (e, c))
    }

    /// The coordinates of edge `e`.
    fn edge(&self, e: usize) -> &'a [f64] {
        &self.coords[2 * self.offsets[e]..2 * self.offsets[e + 1]]
    }
}

/// The combined path of one road class (render/roads.py `_combined_road_paths`):
/// the drawn edges of the class in edge order, each a MOVETO and LINETOs.
fn road_path(bundle: &Bundle, class: u8, twins: Twins) -> Result<(Vec<f64>, Vec<u8>), MapError> {
    let roads = Roads::open(bundle)?;
    let (mut xy, mut codes) = (Vec::new(), Vec::new());
    for (e, c) in roads.drawn(twins) {
        if c != class {
            continue;
        }
        let edge = roads.edge(e);
        xy.extend_from_slice(edge);
        codes.extend((0..edge.len() / 2).map(|k| if k == 0 { MOVETO } else { LINETO }));
    }
    Ok((xy, codes))
}

/// The paths of `--road-render separate` (render/roads.py: one LineCollection
/// path per edge): the drawn edges in edge order, without codes, each with
/// the stroke of its class. Edges of fewer than two points are left out:
/// Agg strokes nothing for them.
fn separate_road_sources<'a>(
    bundle: &'a Bundle,
    index: usize,
    twins: Twins,
    strokes: &[Option<[f64; 4]>],
    widths: &[f64],
) -> Result<Vec<(Source<'a>, Stroke)>, MapError> {
    let roads = Roads::open(bundle)?;
    let mut out = Vec::new();
    for (e, c) in roads.drawn(twins) {
        let class = usize::from(c);
        if class >= strokes.len() || class >= widths.len() {
            return Err(MapError::EdgeClass(index, e, c));
        }
        let edge = roads.edge(e);
        if edge.len() >= 4 {
            out.push((
                Source::Borrowed(edge, None),
                Stroke {
                    color: strokes[class],
                    width: widths[class],
                    road_class: Some(c),
                },
            ));
        }
    }
    Ok(out)
}

/// The stroke of a path: its layer's, or its road class's (`roads_separate`).
#[derive(Clone, Copy)]
struct Stroke {
    color: Option<[f64; 4]>,
    /// Pixels; also sets the snap offset.
    width: f64,
    /// The road class of a `roads_separate` path.
    road_class: Option<u8>,
}

/// The source paths of a layer and their strokes, in matplotlib's order.
fn sources<'a>(
    bundle: &'a Bundle,
    layer: &'a Layer,
    index: usize,
) -> Result<Vec<(Source<'a>, Stroke)>, MapError> {
    let stroke = Stroke {
        color: layer.stroke,
        width: layer.stroke_width,
        road_class: None,
    };
    let paths = match &layer.geometry {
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
        Geometry::RoadsSeparate {
            twins,
            strokes,
            stroke_widths,
        } => {
            return separate_road_sources(bundle, index, *twins, strokes, stroke_widths);
        }
    };
    Ok(paths.into_iter().map(|p| (p, stroke)).collect())
}

fn has_codes(geometry: &Geometry) -> bool {
    match geometry {
        Geometry::Path { codes, .. } => codes.is_some(),
        Geometry::Polygons { .. } | Geometry::Roads { .. } => true,
        Geometry::Lines { .. } | Geometry::RoadsSeparate { .. } => false,
    }
}

/// The map paths of every layer, in draw order (paths cleaned in parallel).
pub fn build(bundle: &Bundle, layout: &Layout) -> Result<Vec<MapPath>, MapError> {
    build_each(bundle, layout, |path| path)
}

/// `each` of every map path, in draw order: each path is cleaned and handed
/// to `each` in one parallel job, so the cleaned paths need not all be kept.
pub fn build_each<T: Send>(
    bundle: &Bundle,
    layout: &Layout,
    each: impl Fn(MapPath) -> T + Sync,
) -> Result<Vec<T>, MapError> {
    let canvas = [f64::from(layout.width), f64::from(layout.height)];
    let mut jobs = Vec::new();
    for (index, layer) in layout.layers.iter().enumerate() {
        for (source, stroke) in sources(bundle, layer, index)? {
            jobs.push((index, layer, source, stroke));
        }
    }
    jobs.into_par_iter()
        .map(|(index, layer, source, stroke)| {
            let cleanup = Cleanup {
                affine: layer.affine,
                has_codes: has_codes(&layer.geometry),
                // As Agg: stroke-only paths are clipped to the canvas.
                clip: layer.fill.is_none().then_some(canvas),
                snap: layer.snap_mode(),
                stroke_width: stroke.width,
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
            Ok(each(MapPath {
                layer: index,
                fill: layer.fill,
                stroke: stroke.color,
                stroke_width: stroke.width,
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
                road_class: stroke.road_class,
                xy: out_xy,
                codes: out_codes,
            }))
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
            r#"{{"format": "maptoposter-layout", "version": 3, "width": 100, "height": 100,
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

    /// The fixture with `patch` applied to its bytes (given the fixture, for the array offsets).
    fn patched(tag: &str, patch: impl Fn(&Bundle, &mut [u8])) -> Bundle {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../test/fixtures/bundle/small.mtpb");
        let mut bytes = std::fs::read(&path).expect("fixture");
        patch(&fixture(), &mut bytes);
        let dir = std::env::temp_dir().join(format!("mtp-map-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let out = dir.join(format!("{tag}.mtpb"));
        std::fs::write(&out, &bytes).expect("write");
        let bundle = Bundle::open(&out).expect("patched bundle");
        std::fs::remove_file(&out).expect("remove");
        bundle
    }

    /// Write `values` over the array `name` (little-endian bytes of each).
    fn put<const N: usize>(b: &Bundle, bytes: &mut [u8], name: &str, values: &[[u8; N]]) {
        let at = b.info(name).expect("array").offset;
        for (i, v) in values.iter().enumerate() {
            bytes[at + i * N..at + (i + 1) * N].copy_from_slice(v);
        }
    }

    /// A roads_separate geometry: class c has stroke (c / 10, 0, 0, 1) and width c + 1 (class 2: no stroke).
    fn separate(twins: &str) -> String {
        format!(
            r#"{{"kind": "roads_separate", "twins": "{twins}", "strokes": [[0, 0, 0, 1], [0.1, 0, 0, 1],
            null, [0.3, 0, 0, 1], [0.4, 0, 0, 1], [0.5, 0, 0, 1]], "stroke_widths": [1, 2, 3, 4, 5, 6]}}"#
        )
    }

    #[test]
    fn separate_roads_draw_each_edge_with_its_class_stroke() {
        let b = fixture();
        // Edges: [0, 2) class 0, [2, 5) class 1 (a twin), [5, 9) class 5.
        let paths = build(&b, &layout(&[&separate("keep")], false)).expect("keep");
        let style: Vec<_> = paths
            .iter()
            .map(|p| (p.layer, p.stroke, p.stroke_width))
            .collect();
        assert_eq!(
            style,
            [
                (0, Some([0.0, 0.0, 0.0, 1.0]), 1.0),
                (0, Some([0.1, 0.0, 0.0, 1.0]), 2.0),
                (0, Some([0.5, 0.0, 0.0, 1.0]), 6.0),
            ]
        );
        assert_eq!(paths[0].xy, [0.0, 0.5, 1.0, 1.5]);
        assert_eq!(paths[0].codes, [MOVETO, LINETO]);
        assert_eq!(paths[1].codes, [MOVETO, LINETO, LINETO]);
        assert_eq!(paths[2].codes, [MOVETO, LINETO, LINETO, LINETO]);
        assert!(
            paths
                .iter()
                .all(|p| p.fill.is_none() && p.clip == Some([0.0, 0.0, 100.0, 100.0]))
        );
        // drop leaves out the twin.
        let paths = build(&b, &layout(&[&separate("drop")], false)).expect("drop");
        let widths: Vec<f64> = paths.iter().map(|p| p.stroke_width).collect();
        assert_eq!(widths, [1.0, 6.0]);
    }

    #[test]
    fn separate_roads_skip_short_edges_and_break_at_nans() {
        // Offsets [0, 0, 1, 9]: no point, one point, then 8 points with a NaN at vertex 4.
        let b = patched("short", |f, bytes| {
            put(
                f,
                bytes,
                "road_offsets",
                &[0_i64, 0, 1, 9].map(i64::to_le_bytes),
            );
            let at = f.info("road_coords").expect("coords").offset + 4 * 16;
            bytes[at..at + 8].copy_from_slice(&f64::NAN.to_le_bytes());
        });
        let paths = build(&b, &layout(&[&separate("keep")], false)).expect("build");
        let [path] = &paths[..] else {
            panic!("one path, not {}", paths.len());
        };
        // A Path without codes: the vertex after a NaN starts a new subpath (Agg's NaN removal).
        assert_eq!(
            path.codes,
            [MOVETO, LINETO, LINETO, MOVETO, LINETO, LINETO, LINETO]
        );
        assert_eq!(path.xy[..6], [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]);
        assert_eq!(path.xy[6..8], [5.0, 5.5]);
        assert_eq!(path.stroke_width, 6.0);
    }

    #[test]
    fn separate_roads_refuse_bad_classes() {
        let b = patched("class", |f, bytes| {
            put(f, bytes, "road_classes", &[[0], [7], [5]]);
        });
        let keep = layout(&[&separate("keep")], false);
        assert!(matches!(
            build(&b, &keep),
            Err(MapError::EdgeClass(0, 1, 7))
        ));
        // Edge 1 is a twin: left out with drop, so its class is not read.
        assert_eq!(
            build(&b, &layout(&[&separate("drop")], false))
                .expect("drop")
                .len(),
            2
        );
        // A last edge with no point: two paths.
        let b = patched("empty", |f, bytes| {
            put(
                f,
                bytes,
                "road_offsets",
                &[0_i64, 2, 9, 9].map(i64::to_le_bytes),
            );
        });
        assert_eq!(build(&b, &keep).expect("empty edge").len(), 2);
        // Offsets that end before the last vertex.
        let b = patched("offsets", |f, bytes| {
            put(
                f,
                bytes,
                "road_offsets",
                &[0_i64, 2, 5, 8].map(i64::to_le_bytes),
            );
        });
        assert!(matches!(build(&b, &keep), Err(MapError::Arrays(..))));
    }

    #[test]
    fn same_paths_for_any_thread_count() {
        let b = fixture();
        let l = layout(
            &[
                r#"{"kind": "polygons", "layer": "water"}"#,
                &separate("keep"),
                r#"{"kind": "lines", "layer": "rail"}"#,
            ],
            false,
        );
        let on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| build(&b, &l))
                .expect("build")
        };
        let one = on(1);
        assert_eq!(one.len(), 1 + 3 + 2);
        for threads in [2, 3, 8] {
            assert_eq!(on(threads), one, "{threads} threads");
        }
    }

    #[test]
    fn offsets_must_cover_the_array() {
        assert!(check_offsets("x", &[0, 2, 5], 5).is_ok());
        for bad in [&[1, 5][..], &[0, 4], &[0, 3, 2, 5], &[0, -1, 5], &[]] {
            assert!(check_offsets("x", bad, 5).is_err(), "{bad:?}");
        }
    }
}
