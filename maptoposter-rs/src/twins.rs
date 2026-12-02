//! Reverse twin flags of the road edges of a prepared bundle, the same flags
//! as maptoposter.prepare._road_twin_flags computes with numpy.
//!
//! A twin is an edge whose coordinates are exactly (bit for bit) the reverse
//! of an earlier edge of the same road class. The steps are those of the
//! Python code, so a hash collision has the same effect in both: hash each
//! edge forward and reversed, group the edges by one key of (class, length,
//! hash pair), pair the members of each group greedily in edge order by the
//! orientation of their hashes, and confirm each pair with an exact compare.

use std::collections::VecDeque;

use rayon::prelude::*;
use thiserror::Error;

/// Golden-ratio step that mixes a vertex's position into its hash.
const STEP: u64 = 0x9E37_79B9_7F4A_7C15;
/// The orientation that pairs with each orientation: 0 (forward hash < reverse
/// hash) with 1, 1 with 0, 2 (equal) with 2.
const PARTNER: [u8; 3] = [1, 0, 2];

#[derive(Debug, Error, PartialEq, Eq)]
pub enum TwinError {
    #[error("offsets must start at 0, not decrease and end at the vertex count {vertices}")]
    Offsets { vertices: usize },
    #[error("classes must have one value per edge: {edges} edges, {classes} classes")]
    Classes { edges: usize, classes: usize },
}

/// splitmix64 finalizer (maptoposter.prepare._mix64).
#[inline]
fn mix64(x: u64) -> u64 {
    let x = x ^ (x >> 30);
    let x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = x ^ (x >> 27);
    let x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// One non-empty edge: its index, vertex range, group key and orientation.
#[derive(Clone, Copy, Debug)]
struct Edge {
    index: usize,
    start: usize,
    len: usize,
    key: u64,
    orientation: u8,
}

/// The twin flag of each edge.
///
/// `coords` is the (V, 2) float64 vertex array, x and y of each vertex in
/// turn (compared by their bits); edge i is the vertices
/// `offsets[i]..offsets[i + 1]`; `classes` has one road class per edge. The
/// work runs on the current rayon pool.
pub fn road_twin_flags(
    coords: &[f64],
    offsets: &[i64],
    classes: &[u8],
) -> Result<Vec<bool>, TwinError> {
    let vertices = coords.len() / 2;
    let bad_offsets = TwinError::Offsets { vertices };
    if !coords.len().is_multiple_of(2) || offsets.first().is_none_or(|&o| o != 0) {
        return Err(bad_offsets);
    }
    let bounds: Vec<usize> = offsets
        .iter()
        .map(|&o| usize::try_from(o).map_err(|_| TwinError::Offsets { vertices }))
        .collect::<Result<_, _>>()?;
    if bounds.windows(2).any(|w| w[0] > w[1]) || bounds.last() != Some(&vertices) {
        return Err(bad_offsets);
    }
    let edges = bounds.len() - 1;
    if classes.len() != edges {
        return Err(TwinError::Classes {
            edges,
            classes: classes.len(),
        });
    }
    let mut twins = vec![false; edges];
    let nonempty: Vec<usize> = (0..edges).filter(|&i| bounds[i + 1] > bounds[i]).collect();
    if nonempty.len() < 2 {
        return Ok(twins);
    }

    let mut hashed: Vec<Edge> = nonempty
        .par_iter()
        .map(|&index| {
            edge_hash(
                coords,
                index,
                bounds[index],
                bounds[index + 1],
                classes[index],
            )
        })
        .collect();
    // Edge order within a group, as numpy's stable argsort of the keys.
    hashed.par_sort_unstable_by_key(|e| (e.key, e.index));

    let mut pairs: Vec<(Edge, Edge)> = Vec::new();
    for group in hashed.chunk_by(|a, b| a.key == b.key) {
        pair_group(group, &mut pairs);
    }
    let confirmed: Vec<usize> = pairs
        .par_iter()
        .filter(|(kept, dropped)| {
            classes[kept.index] == classes[dropped.index]
                && kept.len == dropped.len
                && is_reverse(coords, kept, dropped)
        })
        .map(|(_, dropped)| dropped.index)
        .collect();
    for index in confirmed {
        twins[index] = true;
    }
    Ok(twins)
}

/// The hashes of edge `index` (vertices start..end, end > start).
fn edge_hash(coords: &[f64], index: usize, start: usize, end: usize, class: u8) -> Edge {
    let len = end - start;
    let (mut fwd, mut rev) = (0u64, 0u64);
    for v in start..end {
        let point = mix64(coords[2 * v].to_bits() ^ mix64(coords[2 * v + 1].to_bits()));
        let pos = (v - start) as u64;
        let rpos = (len as u64 - 1).wrapping_sub(pos);
        fwd = fwd.wrapping_add(mix64(point.wrapping_add(pos.wrapping_mul(STEP))));
        rev = rev.wrapping_add(mix64(point.wrapping_add(rpos.wrapping_mul(STEP))));
    }
    let orientation = match fwd.cmp(&rev) {
        std::cmp::Ordering::Less => 0,
        std::cmp::Ordering::Greater => 1,
        std::cmp::Ordering::Equal => 2,
    };
    let (low, high) = (fwd.min(rev), fwd.max(rev));
    let meta = (u64::from(class) << 32) | len as u64;
    let key = mix64(low.wrapping_add(mix64(high.wrapping_add(mix64(meta)))));
    Edge {
        index,
        start,
        len,
        key,
        orientation,
    }
}

/// Greedy one-to-one pairing in edge order: each member pairs with the
/// earliest waiting member of the partner orientation, else waits.
fn pair_group(group: &[Edge], pairs: &mut Vec<(Edge, Edge)>) {
    if group.len() < 2 {
        return;
    }
    let mut unpaired: [VecDeque<Edge>; 3] = Default::default();
    for &member in group {
        let partner = usize::from(PARTNER[usize::from(member.orientation)]);
        if let Some(kept) = unpaired[partner].pop_front() {
            pairs.push((kept, member));
        } else {
            unpaired[usize::from(member.orientation)].push_back(member);
        }
    }
}

/// Whether the vertices of `b` are exactly those of `a` in reverse order.
fn is_reverse(coords: &[f64], a: &Edge, b: &Edge) -> bool {
    let n = b.len;
    let same = |p: usize, q: usize| coords[p].to_bits() == coords[q].to_bits();
    (0..n).all(|k| {
        let (vb, va) = (b.start + k, a.start + n - 1 - k);
        same(2 * vb, 2 * va) && same(2 * vb + 1, 2 * va + 1)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Edges as point lists to (coords, offsets).
    fn flat(edges: &[&[[f64; 2]]]) -> (Vec<f64>, Vec<i64>) {
        let mut points = Vec::new();
        let mut offsets = vec![0i64];
        for edge in edges {
            points.extend_from_slice(edge);
            offsets.push(points.len() as i64);
        }
        (points.into_flattened(), offsets)
    }

    #[test]
    fn mix64_matches_splitmix64() {
        assert_eq!(mix64(0), 0);
        // The first output of splitmix64 seeded with 0.
        assert_eq!(mix64(STEP), 0xE220_A839_7B1D_CDAF);
    }

    #[test]
    fn later_reverse_edge_is_the_twin() {
        let ab: &[[f64; 2]] = &[[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]];
        let ba: &[[f64; 2]] = &[[3.0, 4.0], [1.0, 2.0], [0.0, 0.0]];
        let other: &[[f64; 2]] = &[[5.0, 5.0], [6.0, 6.0]];
        let (coords, offsets) = flat(&[ab, other, ba]);
        assert_eq!(
            road_twin_flags(&coords, &offsets, &[1, 1, 1]).unwrap(),
            [false, false, true]
        );
        // Another class: no twin.
        assert_eq!(
            road_twin_flags(&coords, &offsets, &[1, 1, 2]).unwrap(),
            [false, false, false]
        );
    }

    #[test]
    fn pairs_are_one_to_one_and_duplicates_are_not_twins() {
        let ab: &[[f64; 2]] = &[[0.0, 0.0], [1.0, 1.0]];
        let ba: &[[f64; 2]] = &[[1.0, 1.0], [0.0, 0.0]];
        let (coords, offsets) = flat(&[ab, ab, ba, ba, ba]);
        assert_eq!(
            road_twin_flags(&coords, &offsets, &[0; 5]).unwrap(),
            [false, false, true, true, false]
        );
    }

    #[test]
    fn palindromes_pair_with_each_other() {
        let p: &[[f64; 2]] = &[[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]];
        let (coords, offsets) = flat(&[p, p, p]);
        assert_eq!(
            road_twin_flags(&coords, &offsets, &[0; 3]).unwrap(),
            [false, true, false]
        );
    }

    #[test]
    fn signed_zeros_and_nan_compare_by_bits() {
        let a: &[[f64; 2]] = &[[0.0, f64::NAN], [1.0, 1.0]];
        let b: &[[f64; 2]] = &[[1.0, 1.0], [-0.0, f64::NAN]];
        let c: &[[f64; 2]] = &[[1.0, 1.0], [0.0, f64::NAN]];
        let (coords, offsets) = flat(&[a, b, c]);
        assert_eq!(
            road_twin_flags(&coords, &offsets, &[0; 3]).unwrap(),
            [false, false, true]
        );
    }

    #[test]
    fn empty_and_single_vertex_edges() {
        let one: &[[f64; 2]] = &[[1.0, 1.0]];
        let none: &[[f64; 2]] = &[];
        // A single vertex is its own reverse; empty edges are never twins.
        let (coords, offsets) = flat(&[none, one, none, one, none]);
        assert_eq!(
            road_twin_flags(&coords, &offsets, &[0; 5]).unwrap(),
            [false, false, false, true, false]
        );
        assert_eq!(road_twin_flags(&[], &[0], &[]).unwrap(), Vec::<bool>::new());
        let (coords, offsets) = flat(&[one]);
        assert_eq!(road_twin_flags(&coords, &offsets, &[0]).unwrap(), [false]);
    }

    #[test]
    fn bad_inputs_are_errors() {
        let (coords, offsets) = flat(&[&[[0.0, 0.0], [1.0, 1.0]]]);
        let bad = TwinError::Offsets { vertices: 2 };
        assert_eq!(road_twin_flags(&coords, &[], &[]).unwrap_err(), bad);
        assert_eq!(road_twin_flags(&coords, &[1, 2], &[0]).unwrap_err(), bad);
        assert_eq!(road_twin_flags(&coords, &[0, 3], &[0]).unwrap_err(), bad);
        assert_eq!(
            road_twin_flags(&coords, &[0, 2, 1], &[0, 0]).unwrap_err(),
            TwinError::Offsets { vertices: 2 }
        );
        assert_eq!(
            road_twin_flags(&coords, &[0, -1, 2], &[0, 0]).unwrap_err(),
            bad
        );
        assert_eq!(
            road_twin_flags(&coords[1..], &offsets, &[0]).unwrap_err(),
            TwinError::Offsets { vertices: 1 }
        );
        assert_eq!(
            road_twin_flags(&coords, &offsets, &[0, 0]).unwrap_err(),
            TwinError::Classes {
                edges: 1,
                classes: 2
            }
        );
    }
}
