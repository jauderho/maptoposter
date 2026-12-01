//! Optional native kernels for maptoposter.
//!
//! maptoposter uses a kernel when this module is importable, else its pure
//! Python code path. See the README, "Native extension (optional)".

mod idat;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

impl From<idat::IdatError> for PyErr {
    fn from(error: idat::IdatError) -> Self {
        if error.is_invalid_input() {
            PyValueError::new_err(error.to_string())
        } else {
            PyRuntimeError::new_err(error.to_string())
        }
    }
}

#[pymodule]
mod maptoposter_native {
    use super::idat;
    use pyo3::buffer::PyBuffer;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyList};

    /// encode_idat(rgba, width, height, level, threads)
    /// --
    ///
    /// The data of the PNG IDAT chunks, one bytes object per chunk: the zlib
    /// stream of the 8-bit RGB scanlines (filter type 0) of rgba, a C-contiguous buffer of height rows
    /// of width RGBA pixels (alpha is dropped). level is the zlib level (0-9);
    /// up to threads row chunks are compressed at the same time. The GIL is
    /// released while it works; do not change rgba during the call.
    /// Raises ValueError for a bad argument.
    #[pyfunction]
    fn encode_idat<'py>(
        py: Python<'py>,
        rgba: PyBuffer<u8>,
        width: u32,
        height: u32,
        level: u32,
        threads: usize,
    ) -> PyResult<Bound<'py, PyList>> {
        let pixels = rgba
            .as_slice_ptr()
            .ok_or_else(|| PyValueError::new_err("rgba must be a C-contiguous buffer"))?;
        // SAFETY: the pointer and length come from the buffer protocol and
        // `rgba` keeps the buffer alive until this function returns. The
        // caller must not write to the buffer during the call (documented
        // above); maptoposter passes a view of a finished Agg canvas.
        let pixels: &[u8] = unsafe { pixels.as_ref() };
        let parts = py.detach(|| idat::encode(pixels, width, height, level, threads))?;
        // Each part is dropped once its bytes object exists, so the compressed
        // data is held about once, not twice.
        let list = PyList::empty(py);
        for part in parts {
            list.append(PyBytes::new(py, &part))?;
        }
        Ok(list)
    }
}
