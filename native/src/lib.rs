//! Optional native kernels for maptoposter.
//!
//! maptoposter uses a kernel when this module is importable, else its pure
//! Python code path. See the README, "Native extension (optional)".

use pyo3::prelude::*;

#[pymodule]
mod maptoposter_native {}
