//! Position counts for binpacks that have no known count.
//!
//! Walks the chunk headers (8 bytes per ~1 MB chunk, so this is quick even on a
//! 40 GB file), decodes an evenly spaced sample of chunks, and scales positions per
//! byte up to the whole file.  Files with at most `SAMPLE_CHUNKS` chunks are
//! decoded completely, which makes their count exact.

use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    thread,
};

use sfbinpack::ChunkReader;

const SAMPLE_CHUNKS: usize = 256;
const HEADER_LEN: u64 = 8;

pub struct Count {
    pub positions: u64,
    pub sampled: usize,
    pub chunks: usize,
}

impl Count {
    pub fn is_exact(&self) -> bool { self.sampled == self.chunks }
}

fn bad(msg: String) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, msg) }

/// (payload offset, payload length) of every chunk.  Fails on a truncated or
/// malformed file, which would otherwise panic the data loader hours later.
fn chunk_table(path: &str) -> io::Result<Vec<(u64, usize)>> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut chunks = Vec::new();
    let mut at = 0;
    while at < len {
        let mut header = [0u8; HEADER_LEN as usize];
        file.seek(SeekFrom::Start(at))?;
        file.read_exact(&mut header).map_err(|e| bad(format!("truncated chunk header at byte {at}: {e}")))?;
        if &header[..4] != b"BINP" {
            return Err(bad(format!("no chunk header at byte {at}: not a binpack, or corrupt")));
        }
        let size = u32::from_le_bytes(header[4..].try_into().unwrap());
        let end = at + HEADER_LEN + u64::from(size);
        if end > len {
            return Err(bad(format!("truncated: chunk at byte {at} ends at {end}, file is {len} bytes")));
        }
        chunks.push((at + HEADER_LEN, size as usize));
        at = end;
    }
    if chunks.is_empty() { return Err(bad("empty file".into())); }
    Ok(chunks)
}

/// (positions, bytes) over `chunks`.
fn decode(path: &str, chunks: &[(u64, usize)]) -> io::Result<(u64, u64)> {
    let mut file = File::open(path)?;
    let mut buf = Vec::new();
    let (mut positions, mut bytes) = (0, 0);
    for &(offset, size) in chunks {
        buf.resize(size, 0);
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut buf)?;
        let mut reader = ChunkReader::default();
        while reader.has_next(&buf) {
            reader.next(&buf);
            positions += 1;
        }
        bytes += size as u64;
    }
    Ok((positions, bytes))
}

pub fn count_positions(path: &str, threads: usize) -> io::Result<Count> {
    count_sampled(path, threads, SAMPLE_CHUNKS)
}

fn count_sampled(path: &str, threads: usize, max_sample: usize) -> io::Result<Count> {
    let chunks = chunk_table(path)?;
    let n = chunks.len().min(max_sample);
    let sample: Vec<_> = (0..n).map(|i| chunks[i * chunks.len() / n]).collect();

    let parts: Vec<io::Result<(u64, u64)>> = thread::scope(|s| {
        let handles: Vec<_> = sample
            .chunks(n.div_ceil(threads.max(1)))
            .map(|group| s.spawn(move || decode(path, group)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err(bad("malformed chunk data".into()))))
            .collect()
    });

    let (mut positions, mut bytes) = (0, 0);
    for part in parts {
        let (p, b) = part?;
        positions += p;
        bytes += b;
    }
    if n < chunks.len() {
        let total: u64 = chunks.iter().map(|&(_, size)| size as u64).sum();
        positions = (positions as f64 * total as f64 / bytes.max(1) as f64).round() as u64;
    }
    if positions == 0 { return Err(bad("no positions found".into())); }
    Ok(Count { positions, sampled: n, chunks: chunks.len() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sfbinpack::CompressedTrainingDataEntryWriter;
    use sfbinpack::chess::{coords::Square, piece::Piece, position::Position, r#move::{Move, MoveType}};
    use sfbinpack::TrainingDataEntry;

    /// One chunk holding `n` unrelated positions.
    fn chunk(n: usize) -> Vec<u8> {
        let mut writer = CompressedTrainingDataEntryWriter::new_in_memory().unwrap();
        for _ in 0..n {
            writer
                .write_entry(&TrainingDataEntry {
                    pos: Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap(),
                    mv: Move::new(Square::new(12), Square::new(28), MoveType::Normal, Piece::none()),
                    score: 10,
                    ply: 1,
                    result: 0,
                })
                .unwrap();
        }
        writer.into_bytes().unwrap()
    }

    fn with_file<R>(name: &str, data: &[u8], f: impl FnOnce(&str) -> R) -> R {
        let path = std::env::temp_dir().join(format!("erebus-count-{}-{name}", std::process::id()));
        std::fs::write(&path, data).unwrap();
        let out = f(path.to_str().unwrap());
        std::fs::remove_file(&path).unwrap();
        out
    }

    #[test]
    fn small_file_is_exact() {
        let data: Vec<u8> = (1..=9).flat_map(chunk).collect();
        let c = with_file("exact", &data, |p| count_positions(p, 4).unwrap());
        assert_eq!((c.positions, c.chunks, c.is_exact()), (45, 9, true));
    }

    #[test]
    fn sample_scales_to_whole_file() {
        let data = chunk(7).repeat(100);
        let c = with_file("sample", &data, |p| count_sampled(p, 3, 10).unwrap());
        assert_eq!((c.positions, c.sampled, c.is_exact()), (700, 10, false));
    }

    #[test]
    fn truncated_or_foreign_file_is_rejected() {
        let data = chunk(5).repeat(3);
        for cut in [data.len() - 1, data.len() / 3 + 4] {
            assert!(with_file("cut", &data[..cut], |p| count_positions(p, 2)).is_err());
        }
        assert!(with_file("foreign", b"not a binpack at all", |p| count_positions(p, 2)).is_err());
        assert!(with_file("empty", b"", |p| count_positions(p, 2)).is_err());
    }
}
