//! maptoposter's renderer: the prepared bundle reader, the Agg rasterizer and
//! stroker (pixel-identical to matplotlib's Agg), fades, glyph bitmaps, banded
//! rendering and the PNG writer, and the whole poster PNG from a bundle
//! (`poster`). The `mtp-render` binary and the `native/` Python extension
//! both use this library.
//!
//! Cargo features (both on by default; the binary needs both):
//!
//! - `skia`: the tiny-skia rasterizer (`Raster::Skia`).
//! - `shaped-text`: text shaped with rustybuzz from the font (`TextMode::Shaped`).
//!
//! Without them the library has the Agg path only, with no renderer dependency.

pub mod agg;
pub mod bundle;
pub mod cleanup;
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
pub mod twins;
pub mod utm;
