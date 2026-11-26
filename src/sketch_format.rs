//! The versioned standalone nucleotide sketch layout used by upstream skani 0.4.
use crate::params::SketchParams;
use crate::types::{KmerSeeds, MMHashSet, MarkerBits, SeedBits, SeedPosition, Sketch};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

const MAGIC: &[u8; 8] = b"SKANIsk\xff";
const VERSION: [u8; 4] = 1u32.to_le_bytes();

#[derive(Debug)]
pub(crate) enum ReadError {
    Legacy,
    Flat(String),
}

#[derive(Clone, Copy, Ord, PartialOrd, Eq, PartialEq, Deserialize, Serialize)]
pub(crate) struct FlatPosition {
    pos: u32,
    contig_strand: u32,
}

impl FlatPosition {
    pub(crate) fn seed(self) -> SeedPosition {
        SeedPosition {
            pos: self.pos,
            contig_index: self.contig_strand >> 1,
            phase: 0,
            canonical: self.contig_strand & 1 != 0,
        }
    }
}

#[derive(Deserialize, Serialize)]
pub(crate) struct FlatIndex {
    keys: Vec<SeedBits>,
    positions: Vec<FlatPosition>,
    distinct: u32,
}

impl FlatIndex {
    pub(crate) fn len(&self) -> usize {
        self.distinct as usize
    }

    pub(crate) fn position_count(&self) -> usize {
        self.keys.len()
    }

    pub(crate) fn runs(&self) -> impl Iterator<Item = (SeedBits, &[FlatPosition])> {
        let mut start = 0;
        self.keys
            .chunk_by(|left, right| left == right)
            .map(move |keys| {
                let end = start + keys.len();
                let positions = &self.positions[start..end];
                start = end;
                (keys[0], positions)
            })
    }
}

pub(crate) struct LoadedSketch {
    pub(crate) sketch: Sketch,
    pub(crate) flat: Option<FlatIndex>,
}

impl LoadedSketch {
    pub(crate) fn into_sketch(mut self) -> Sketch {
        if let Some(index) = self.flat {
            let mut seeds = KmerSeeds::with_capacity_and_hasher(index.len(), Default::default());
            for (key, positions) in index.runs() {
                seeds.insert(key, positions.iter().map(|p| p.seed()).collect());
            }
            self.sketch.kmer_seeds_k = Some(seeds);
        }
        self.sketch
    }
}

// bincode uses field order. Keep this layout aligned with upstream's SketchNative.
#[derive(Deserialize, Serialize)]
struct FlatSketch {
    file_name: String,
    index: Option<FlatIndex>,
    contigs: Vec<String>,
    total_sequence_length: usize,
    contig_lengths: Vec<u32>,
    repetitive_kmers: usize,
    marker_seeds: MMHashSet<MarkerBits>,
    marker_c: usize,
    c: usize,
    k: usize,
    contig_order: usize,
    individual_contig: bool,
    amino_acid: bool,
}

fn unpack(
    version: [u8; 4],
    decode: impl FnOnce() -> bincode::Result<(SketchParams, FlatSketch)>,
) -> Result<(SketchParams, LoadedSketch), ReadError> {
    if version != VERSION {
        return Err(ReadError::Flat(format!(
            "unsupported sketch format version {}",
            u32::from_le_bytes(version)
        )));
    }
    let (params, flat) = decode().map_err(|e| ReadError::Flat(e.to_string()))?;
    if params.use_aa || flat.amino_acid {
        return Err(ReadError::Flat(
            "flat amino-acid sketches omit the reading frames required by MetaRef chaining".into(),
        ));
    }
    if let Some(index) = &flat.index {
        if index.keys.len() != index.positions.len()
            || index.keys.windows(2).any(|keys| keys[0] > keys[1])
            || index.runs().count() != index.len()
            || flat.contigs.len() != flat.contig_lengths.len()
        {
            return Err(ReadError::Flat(
                "inconsistent seed index or contig lengths".into(),
            ));
        }
        if index
            .positions
            .iter()
            .any(|p| (p.contig_strand >> 1) as usize >= flat.contigs.len())
        {
            return Err(ReadError::Flat("seed references a missing contig".into()));
        }
    }
    let sketch = Sketch {
        file_name: flat.file_name,
        kmer_seeds_k: None,
        contigs: flat.contigs,
        total_sequence_length: flat.total_sequence_length,
        contig_lengths: flat.contig_lengths,
        repetitive_kmers: flat.repetitive_kmers,
        marker_seeds: flat.marker_seeds,
        marker_c: flat.marker_c,
        c: flat.c,
        k: flat.k,
        contig_order: flat.contig_order,
        amino_acid: flat.amino_acid,
    };
    Ok((
        params,
        LoadedSketch {
            sketch,
            flat: flat.index,
        },
    ))
}

fn legacy(
    decoded: bincode::Result<(SketchParams, Sketch)>,
) -> Result<(SketchParams, LoadedSketch), ReadError> {
    decoded
        .map(|(params, sketch)| (params, LoadedSketch { sketch, flat: None }))
        .map_err(|_| ReadError::Legacy)
}

pub(crate) fn from_bytes(bytes: &[u8]) -> Result<(SketchParams, LoadedSketch), ReadError> {
    let Some(body) = bytes.strip_prefix(MAGIC) else {
        return legacy(bincode::deserialize(bytes));
    };
    let (version, data) = body
        .split_first_chunk::<4>()
        .ok_or_else(|| ReadError::Flat("truncated sketch header".into()))?;
    unpack(*version, || bincode::deserialize(data))
}

pub(crate) fn from_reader(
    mut reader: impl Read,
) -> Result<(SketchParams, LoadedSketch), ReadError> {
    let mut magic = [0; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|_| ReadError::Legacy)?;
    if &magic != MAGIC {
        return legacy(bincode::deserialize_from(magic.as_slice().chain(reader)));
    }
    let mut version = [0; 4];
    reader
        .read_exact(&mut version)
        .map_err(|_| ReadError::Flat("truncated sketch header".into()))?;
    unpack(version, || bincode::deserialize_from(reader))
}

pub(crate) fn write_flat(
    mut writer: impl Write,
    params: &SketchParams,
    sketch: &Sketch,
    individual_contig: bool,
) -> bincode::Result<()> {
    if params.use_aa || sketch.amino_acid {
        return Err(Box::new(bincode::ErrorKind::Custom(
            "flat sketches support nucleotide input only".into(),
        )));
    }
    let index = if let Some(seeds) = &sketch.kmer_seeds_k {
        let distinct = seeds.len() as u32;
        let mut entries = Vec::with_capacity(seeds.values().map(|v| v.len()).sum());
        for (&key, positions) in seeds {
            for position in positions {
                if position.phase != 0 || position.contig_index >= 1 << 30 {
                    return Err(Box::new(bincode::ErrorKind::Custom(
                        "seed does not fit the flat nucleotide layout".into(),
                    )));
                }
                entries.push((
                    key,
                    FlatPosition {
                        pos: position.pos,
                        contig_strand: (position.contig_index << 1) | u32::from(position.canonical),
                    },
                ));
            }
        }
        entries.sort_unstable();
        let (keys, positions) = entries.into_iter().unzip();
        Some(FlatIndex {
            keys,
            positions,
            distinct,
        })
    } else {
        None
    };
    let flat = FlatSketch {
        file_name: sketch.file_name.clone(),
        index,
        contigs: sketch.contigs.clone(),
        total_sequence_length: sketch.total_sequence_length,
        contig_lengths: sketch.contig_lengths.clone(),
        repetitive_kmers: sketch.repetitive_kmers,
        marker_seeds: sketch.marker_seeds.clone(),
        marker_c: sketch.marker_c,
        c: sketch.c,
        k: sketch.k,
        contig_order: sketch.contig_order,
        individual_contig,
        amino_acid: sketch.amino_acid,
    };
    writer.write_all(MAGIC)?;
    writer.write_all(&VERSION)?;
    bincode::serialize_into(writer, &(params, flat))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_sketch_preserves_repeats_strands_and_metadata() {
        let params = SketchParams::new(1000, 125, 15, false, false);
        let mut seeds = KmerSeeds::default();
        seeds.insert(
            4,
            [
                SeedPosition {
                    pos: 10,
                    canonical: false,
                    contig_index: 0,
                    phase: 0,
                },
                SeedPosition {
                    pos: 20,
                    canonical: true,
                    contig_index: 1,
                    phase: 0,
                },
            ]
            .into_iter()
            .collect(),
        );
        seeds.insert(
            5,
            [SeedPosition {
                pos: 12,
                canonical: true,
                contig_index: 0,
                phase: 0,
            }]
            .into_iter()
            .collect(),
        );
        let sketch = Sketch {
            file_name: "assembly.fa".into(),
            contigs: vec!["a".into(), "b".into()],
            contig_lengths: vec![2000, 1000],
            total_sequence_length: 3000,
            marker_seeds: [19, 41, 99].into_iter().collect(),
            kmer_seeds_k: Some(seeds),
            c: 125,
            k: 15,
            ..Sketch::default()
        };
        let mut bytes = Vec::new();
        write_flat(&mut bytes, &params, &sketch, false).unwrap();
        for decoded in [from_bytes(&bytes), from_reader(bytes.as_slice())] {
            let (decoded_params, loaded) = decoded.unwrap();
            assert_eq!(decoded_params, params);
            assert!(loaded.sketch.kmer_seeds_k.is_none());
            assert_eq!(loaded.flat.as_ref().unwrap().position_count(), 3);
            assert!(loaded.into_sketch() == sketch);
        }
    }

    #[test]
    fn rejects_incompatible_flat_sketches() {
        let bytes = [MAGIC.as_slice(), &2u32.to_le_bytes()].concat();
        assert!(matches!(from_bytes(&bytes), Err(ReadError::Flat(_))));
        assert!(matches!(
            from_reader(bytes.as_slice()),
            Err(ReadError::Flat(_))
        ));

        let params = SketchParams::new(1000, 125, 15, false, true);
        assert!(write_flat(Vec::new(), &params, &Sketch::default(), false).is_err());
    }
}
