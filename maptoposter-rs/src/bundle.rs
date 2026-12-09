//! Reader of the prepared render bundle (`prepared_v5_*.mtpb`) that
//! `maptoposter/bundle.py` writes; the format is `maptoposter/BUNDLE_FORMAT.md`.
//!
//! `Bundle::open` maps the file read-only and validates the header, the array
//! table (names, dtypes, shapes, bounds, 64-byte alignment) and the metadata
//! encoding before any array is handed out. Arrays are typed slices into the
//! mapping (no copy).

use std::collections::HashSet;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use thiserror::Error;

pub const MAGIC: &[u8; 8] = b"MTPBNDL\0";
pub const FORMAT_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 80;
pub const ENTRY_SIZE: usize = 48;
pub const ALIGN: usize = 64;

/// `bundle.LAYOUT` of the Python writer; its FNV-1a 64 hash is in the header.
pub const LAYOUT: &str = concat!(
    "maptoposter.prepared/1;",
    "road_coords:f8[V,2];road_offsets:i8[E+1];road_classes:u1[E];road_twins:b1[E];",
    "polygons/{name}/vertices:f8[N,2];polygons/{name}/codes:u1[N];polygons/{name}/offsets:i8[P+1];",
    "lines/{name}/coords:f8[N,2];lines/{name}/offsets:i8[L+1];",
    "meta:crs,polygons,lines;",
    "road_classes=motorway,primary,secondary,tertiary,residential,default",
);
pub const LAYOUT_FINGERPRINT: u64 = fnv1a64(LAYOUT.as_bytes());

/// 64-bit FNV-1a hash.
#[must_use]
pub const fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < data.len() {
        h = (h ^ data[i] as u64).wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    h
}

#[derive(Debug, Error)]
pub enum BundleError {
    #[error("cannot read the bundle: {0}")]
    Io(#[from] std::io::Error),
    #[error("truncated: {0} bytes, header needs {HEADER_SIZE}")]
    Truncated(usize),
    #[error("bad magic")]
    Magic,
    #[error("format version {0}, expected {FORMAT_VERSION}")]
    Version(u32),
    #[error("header size {0}, expected {HEADER_SIZE}")]
    HeaderSize(u64),
    #[error("layout fingerprint {0:#018x}, expected {LAYOUT_FINGERPRINT:#018x}")]
    Fingerprint(u64),
    #[error("file is {size} bytes, header says {header}")]
    Length { size: usize, header: u64 },
    #[error("header sections out of bounds")]
    Sections,
    #[error("metadata is not UTF-8")]
    Metadata,
    #[error("array {0}: {1}")]
    Array(String, &'static str),
    #[error("no array {0:?}")]
    Missing(String),
    #[error("array {0:?} is {1:?}, not {2:?}")]
    Dtype(String, Dtype, Dtype),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F64,
    I64,
    U8,
    Bool,
}

impl Dtype {
    fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::F64),
            2 => Some(Self::I64),
            3 => Some(Self::U8),
            4 => Some(Self::Bool),
            _ => None,
        }
    }

    #[must_use]
    pub fn item_size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::U8 | Self::Bool => 1,
        }
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::Bool => "bool",
        }
    }
}

/// One row of the array table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrayInfo {
    pub name: String,
    pub dtype: Dtype,
    /// Shape: one or two dimensions.
    pub shape: Vec<usize>,
    pub offset: usize,
    pub length: usize,
}

/// A validated, memory-mapped bundle.
pub struct Bundle {
    data: Mmap,
    arrays: Vec<ArrayInfo>,
    meta: (usize, usize),
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    let mut v = [0u8; 4];
    v.copy_from_slice(&b[at..at + 4]);
    u32::from_le_bytes(v)
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    let mut v = [0u8; 8];
    v.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(v)
}

/// u64 from the file as usize; values that do not fit cannot be in bounds.
fn size_at(b: &[u8], at: usize) -> Result<usize, BundleError> {
    usize::try_from(u64_at(b, at)).map_err(|_| BundleError::Sections)
}

/// Validate the header and table of a whole bundle file held in `b`.
/// Returns the array table and the metadata byte range.
pub fn parse(b: &[u8]) -> Result<(Vec<ArrayInfo>, (usize, usize)), BundleError> {
    let size = b.len();
    if size < HEADER_SIZE {
        return Err(BundleError::Truncated(size));
    }
    if &b[0..8] != MAGIC {
        return Err(BundleError::Magic);
    }
    let version = u32_at(b, 8);
    if version != FORMAT_VERSION {
        return Err(BundleError::Version(version));
    }
    let header_size = u32_at(b, 12);
    if header_size as usize != HEADER_SIZE {
        return Err(BundleError::HeaderSize(header_size.into()));
    }
    let fingerprint = u64_at(b, 16);
    if fingerprint != LAYOUT_FINGERPRINT {
        return Err(BundleError::Fingerprint(fingerprint));
    }
    let file_length = u64_at(b, 72);
    if file_length != size as u64 {
        return Err(BundleError::Length {
            size,
            header: file_length,
        });
    }
    let count = u32_at(b, 24) as usize;
    let table = size_at(b, 32)?;
    let names = size_at(b, 40)?;
    let names_len = size_at(b, 48)?;
    let meta = size_at(b, 56)?;
    let meta_len = size_at(b, 64)?;
    let table_end = count
        .checked_mul(ENTRY_SIZE)
        .and_then(|n| n.checked_add(HEADER_SIZE));
    let names_end = names.checked_add(names_len);
    let data_start = meta.checked_add(meta_len);
    if table != HEADER_SIZE
        || table_end != Some(names)
        || names_end != Some(meta)
        || data_start.is_none_or(|end| end > size)
    {
        return Err(BundleError::Sections);
    }
    let data_start = meta + meta_len;
    if std::str::from_utf8(&b[meta..data_start]).is_err() {
        return Err(BundleError::Metadata);
    }
    let names_blob = &b[names..meta];
    let mut arrays = Vec::with_capacity(count);
    let mut seen = HashSet::new();
    for i in 0..count {
        let e = &b[table + i * ENTRY_SIZE..table + (i + 1) * ENTRY_SIZE];
        let label = || format!("{i}");
        let name_off = size_at(e, 0)?;
        let name_len = u32_at(e, 8) as usize;
        let name = name_off
            .checked_add(name_len)
            .and_then(|end| names_blob.get(name_off..end))
            .ok_or_else(|| BundleError::Array(label(), "name out of bounds"))?;
        let name = std::str::from_utf8(name)
            .map_err(|_| BundleError::Array(label(), "name is not UTF-8"))?
            .to_owned();
        if !seen.insert(name.clone()) {
            return Err(BundleError::Array(name, "duplicate name"));
        }
        let dtype =
            Dtype::from_code(e[12]).ok_or(BundleError::Array(name.clone(), "unknown dtype"))?;
        let (dim0, dim1) = (size_at(e, 16)?, size_at(e, 24)?);
        let shape = match (e[13], dim1) {
            (1, 0) => vec![dim0],
            (2, _) => vec![dim0, dim1],
            _ => return Err(BundleError::Array(name, "bad shape")),
        };
        let offset = size_at(e, 32)?;
        let length = size_at(e, 40)?;
        if offset % ALIGN != 0 {
            return Err(BundleError::Array(name, "offset not 64-byte aligned"));
        }
        let expected = shape
            .iter()
            .try_fold(dtype.item_size(), |acc, &d| acc.checked_mul(d));
        if expected != Some(length) {
            return Err(BundleError::Array(name, "length does not match the shape"));
        }
        if offset < data_start || offset.checked_add(length).is_none_or(|end| end > size) {
            return Err(BundleError::Array(name, "data out of bounds"));
        }
        arrays.push(ArrayInfo {
            name,
            dtype,
            shape,
            offset,
            length,
        });
    }
    Ok((arrays, (meta, data_start)))
}

impl Bundle {
    /// Map and validate a bundle file.
    pub fn open(path: &Path) -> Result<Self, BundleError> {
        let file = File::open(path)?;
        // SAFETY: the mapping is read-only. maptoposter replaces bundle files
        // atomically (write to a temporary file, then rename) and never
        // writes into an existing one, so the mapped bytes do not change.
        let data = unsafe { Mmap::map(&file)? };
        let (arrays, meta) = parse(&data)?;
        Ok(Self { data, arrays, meta })
    }

    /// The array table, in file order.
    #[must_use]
    pub fn arrays(&self) -> &[ArrayInfo] {
        &self.arrays
    }

    /// The metadata JSON text (UTF-8 checked, not parsed).
    #[must_use]
    pub fn meta_json(&self) -> &str {
        std::str::from_utf8(&self.data[self.meta.0..self.meta.1]).unwrap_or_default()
    }

    /// Table row of an array.
    pub fn info(&self, name: &str) -> Result<&ArrayInfo, BundleError> {
        self.arrays
            .iter()
            .find(|a| a.name == name)
            .ok_or_else(|| BundleError::Missing(name.to_owned()))
    }

    fn bytes(&self, name: &str, dtype: Dtype) -> Result<&[u8], BundleError> {
        let info = self.info(name)?;
        if info.dtype != dtype {
            return Err(BundleError::Dtype(name.to_owned(), info.dtype, dtype));
        }
        Ok(&self.data[info.offset..info.offset + info.length])
    }

    fn cast<T: bytemuck::Pod>(&self, name: &str, dtype: Dtype) -> Result<&[T], BundleError> {
        // The file offset is 64-byte aligned and the mapping is page aligned;
        // try_cast_slice still checks the address.
        bytemuck::try_cast_slice(self.bytes(name, dtype)?)
            .map_err(|_| BundleError::Array(name.to_owned(), "misaligned in memory"))
    }

    /// An f64 array, flat (row-major for 2-D arrays). Little-endian targets only.
    pub fn f64(&self, name: &str) -> Result<&[f64], BundleError> {
        self.cast(name, Dtype::F64)
    }

    /// An i64 array.
    pub fn i64(&self, name: &str) -> Result<&[i64], BundleError> {
        self.cast(name, Dtype::I64)
    }

    /// A u8 array.
    pub fn u8(&self, name: &str) -> Result<&[u8], BundleError> {
        self.bytes(name, Dtype::U8)
    }

    /// A bool array, one byte per value; every byte is checked to be 0 or 1.
    pub fn bool(&self, name: &str) -> Result<&[u8], BundleError> {
        let b = self.bytes(name, Dtype::Bool)?;
        if b.iter().any(|&v| v > 1) {
            return Err(BundleError::Array(name.to_owned(), "bool value not 0 or 1"));
        }
        Ok(b)
    }

    /// The array table as text, one line per array (the `bundle-info`
    /// command). Every array is first read through its typed accessor, so
    /// a bool value other than 0 or 1 is an error here too.
    pub fn table_text(&self) -> Result<String, BundleError> {
        let mut out = format!(
            "{} arrays, layout {LAYOUT_FINGERPRINT:#018x}\n",
            self.arrays.len()
        );
        for a in self.arrays() {
            match a.dtype {
                Dtype::F64 => self.f64(&a.name).map(|_| ())?,
                Dtype::I64 => self.i64(&a.name).map(|_| ())?,
                Dtype::U8 => self.u8(&a.name).map(|_| ())?,
                Dtype::Bool => self.bool(&a.name).map(|_| ())?,
            }
            let shape = a
                .shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("x");
            out.push_str(&format!(
                "{:28} {:4} {:>12} offset {:>10} length {:>10}\n",
                a.name,
                a.dtype.name(),
                shape,
                a.offset,
                a.length
            ));
        }
        out.push_str(&format!("meta {}\n", self.meta_json()));
        Ok(out)
    }
}

#[cfg(target_endian = "big")]
compile_error!(
    "the bundle reader returns little-endian arrays in place; big-endian targets are not supported"
);

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../test/fixtures/bundle/small.mtpb")
    }

    fn fixture_bytes() -> Vec<u8> {
        std::fs::read(fixture()).expect("fixture")
    }

    /// Write `bytes` to a fresh temporary file and open it.
    fn open_bytes(tag: &str, bytes: &[u8]) -> Result<Bundle, BundleError> {
        let dir = std::env::temp_dir().join(format!("mtp-bundle-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join(format!("{tag}.mtpb"));
        std::fs::write(&path, bytes).expect("write");
        let result = Bundle::open(&path);
        std::fs::remove_file(&path).expect("remove");
        result
    }

    type Corrupt = fn(&mut Vec<u8>);
    type BoxedCorrupt = Box<dyn Fn(&mut Vec<u8>)>;

    fn put_u32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put_u64(b: &mut [u8], at: usize, v: u64) {
        b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn layout_fingerprint_matches_python() {
        // maptoposter.bundle.LAYOUT_FINGERPRINT
        assert_eq!(LAYOUT_FINGERPRINT, 0x6281_3867_2492_71c0);
    }

    #[test]
    fn reads_the_python_fixture() {
        let b = Bundle::open(&fixture()).expect("open");
        let names: Vec<&str> = b.arrays().iter().map(|a| a.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "road_coords",
                "road_offsets",
                "road_classes",
                "road_twins",
                "polygons/water/vertices",
                "polygons/water/codes",
                "polygons/water/offsets",
                "lines/rail/coords",
                "lines/rail/offsets",
            ]
        );
        assert!(b.arrays().iter().all(|a| a.offset % ALIGN == 0));
        assert_eq!(b.info("road_coords").expect("info").shape, [9, 2]);

        let coords = b.f64("road_coords").expect("coords");
        let want: Vec<f64> = (0..9).flat_map(|i| [i as f64, i as f64 + 0.5]).collect();
        assert_eq!(coords, want.as_slice());
        assert_eq!(b.i64("road_offsets").expect("offsets"), [0, 2, 5, 9]);
        assert_eq!(b.u8("road_classes").expect("classes"), [0, 1, 5]);
        assert_eq!(b.bool("road_twins").expect("twins"), [0, 1, 0]);

        let ring = |pts: [[f64; 2]; 5]| pts.into_iter().flatten().collect::<Vec<_>>();
        let mut water = ring([[0., 0.], [10., 0.], [10., 10.], [0., 10.], [0., 0.]]);
        water.extend(ring([[2., 2.], [2., 4.], [4., 4.], [4., 2.], [2., 2.]]));
        assert_eq!(
            b.f64("polygons/water/vertices").expect("v"),
            water.as_slice()
        );
        assert_eq!(
            b.u8("polygons/water/codes").expect("codes"),
            [1, 2, 2, 2, 79, 1, 2, 2, 2, 79]
        );
        assert_eq!(b.i64("polygons/water/offsets").expect("o"), [0, 10]);
        assert_eq!(
            b.f64("lines/rail/coords").expect("rail"),
            [1., 2., 3., 4., 5., 6., 7., 8., 9., 10.]
        );
        assert_eq!(b.i64("lines/rail/offsets").expect("o"), [0, 2, 5]);
        assert!(matches!(
            b.info("polygons/parks/vertices"),
            Err(BundleError::Missing(_))
        ));
        let meta = b.meta_json();
        assert!(
            meta.contains(r#""crs":{"type":"pyproj","srs":"EPSG:32633"}"#),
            "{meta}"
        );
        assert!(meta.contains(r#"["parks",false]"#), "{meta}");
        assert!(b.table_text().expect("table").contains("road_coords"));
    }

    #[test]
    fn typed_access_checks_the_dtype() {
        let b = Bundle::open(&fixture()).expect("open");
        assert!(matches!(
            b.i64("road_coords"),
            Err(BundleError::Dtype(_, Dtype::F64, Dtype::I64))
        ));
        assert!(matches!(b.u8("road_twins"), Err(BundleError::Dtype(..))));
    }

    #[test]
    fn rejects_truncated_files() {
        let good = fixture_bytes();
        for at in [
            0,
            7,
            HEADER_SIZE - 1,
            HEADER_SIZE + 5,
            good.len() / 2,
            good.len() - 1,
        ] {
            let err = open_bytes(&format!("trunc{at}"), &good[..at]).err();
            assert!(
                matches!(
                    err,
                    Some(BundleError::Truncated(_) | BundleError::Length { .. })
                ),
                "{at}: {err:?}"
            );
        }
    }

    #[test]
    fn rejects_bad_headers() {
        let good = fixture_bytes();
        let cases: [(&str, Corrupt); 6] = [
            ("magic", |b| b[0] = b'X'),
            ("version", |b| put_u32(b, 8, 2)),
            ("header", |b| put_u32(b, 12, 88)),
            ("fingerprint", |b| put_u64(b, 16, 0)),
            ("count", |b| put_u32(b, 24, 1_000_000)),
            ("meta", |b| put_u64(b, 64, u64::MAX)),
        ];
        for (tag, corrupt) in cases {
            let mut b = good.clone();
            corrupt(&mut b);
            let err = open_bytes(tag, &b).err();
            let ok = match tag {
                "magic" => matches!(err, Some(BundleError::Magic)),
                "version" => matches!(err, Some(BundleError::Version(2))),
                "header" => matches!(err, Some(BundleError::HeaderSize(88))),
                "fingerprint" => matches!(err, Some(BundleError::Fingerprint(0))),
                _ => matches!(err, Some(BundleError::Sections)),
            };
            assert!(ok, "{tag}: {err:?}");
        }
    }

    #[test]
    fn rejects_bad_table_entries() {
        let good = fixture_bytes();
        let entry = HEADER_SIZE; // first entry: road_coords
        let offset = u64::from_le_bytes(good[entry + 32..entry + 40].try_into().expect("8"));
        let cases: Vec<(&str, BoxedCorrupt, &str)> = vec![
            (
                "dtype",
                Box::new(move |b| b[entry + 12] = 99),
                "unknown dtype",
            ),
            ("ndim", Box::new(move |b| b[entry + 13] = 3), "bad shape"),
            (
                "misaligned",
                Box::new(move |b| put_u64(b, entry + 32, offset + 8)),
                "offset not 64-byte aligned",
            ),
            (
                "out of bounds",
                Box::new(move |b| put_u64(b, entry + 32, 1 << 40)),
                "data out of bounds",
            ),
            (
                "into header",
                Box::new(move |b| put_u64(b, entry + 32, 0)),
                "data out of bounds",
            ),
            (
                "length",
                Box::new(move |b| put_u64(b, entry + 40, 8)),
                "length does not match the shape",
            ),
            (
                "name",
                Box::new(move |b| put_u64(b, entry, 1 << 30)),
                "name out of bounds",
            ),
            (
                "dims overflow",
                Box::new(move |b| put_u64(b, entry + 16, u64::MAX / 2)),
                "length does not match the shape",
            ),
        ];
        for (tag, corrupt, want) in cases {
            let mut b = good.clone();
            corrupt(&mut b);
            match open_bytes(tag, &b) {
                Err(BundleError::Array(_, got)) => assert_eq!(got, want, "{tag}"),
                Err(e) => panic!("{tag}: {e}"),
                Ok(_) => panic!("{tag}: accepted"),
            }
        }
    }

    #[test]
    fn rejects_bool_values_other_than_0_and_1() {
        let mut b = fixture_bytes();
        let twins = parse(&b).expect("parse").0[3].offset;
        b[twins] = 7;
        let bundle = open_bytes("bool", &b).expect("structure is valid");
        assert!(matches!(
            bundle.bool("road_twins"),
            Err(BundleError::Array(_, "bool value not 0 or 1"))
        ));
        assert!(bundle.table_text().is_err());
    }

    #[test]
    fn missing_file_is_an_io_error() {
        let err = Bundle::open(Path::new("/nonexistent/bundle.mtpb")).err();
        assert!(matches!(err, Some(BundleError::Io(_))));
    }
}
