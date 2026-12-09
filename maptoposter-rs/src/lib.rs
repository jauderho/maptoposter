//! maptoposter's renderer: the prepared bundle reader, the Agg rasterizer and
//! stroker (pixel-identical to matplotlib's Agg), fades, glyph bitmaps, banded
//! rendering and the PNG writer, and the whole poster PNG from a bundle
//! (`poster`; `coverage`: the map computed once for posters that differ in
//! colors only). The `mtp-render` binary and the `native/` Python extension
//! both use this library.

pub mod agg;
pub mod arith;
pub mod bundle;
pub mod cleanup;
pub mod coverage;
pub mod geom;
pub mod hillshade;
pub mod idat;
pub mod layout;
pub mod map;
pub mod png;
pub mod poster;
pub mod prepare;
pub mod render;
pub mod scene;
pub mod stroke;
