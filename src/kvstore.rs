//! Checkpoint index/store for whole-state KV cache files.
//!
//! A prompt is split into fixed 256-token blocks. Each full block gets one
//! chained SHA-256 hash over its token ids (little-endian `u32` bytes),
//! seeded with the previous block's hash (32 zero bytes for the first
//! block). A `Manifest` records the block hashes for one saved checkpoint
//! file (`file`, relative to the store directory), how many tokens it
//! covers, its size in bytes, and when it was created.
//!
//! Many manifests may coexist in one store directory. `Store::find_longest`
//! picks the manifest that restores the most tokens for a new prompt, and
//! `Store::enforce_budget` evicts the oldest manifests while the total
//! stored bytes exceed the budget (never the single newest one).
//!
//! Standard library only; SHA-256 is implemented in this module.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Tokens per checkpoint block. Fine-grained (256) so a prompt that diverges after a few
/// thousand shared tokens still matches most blocks; snapshots that can actually resume are
/// coarser (see `kvck_due` in qwen4.rs) because fixed GDN state is rewritten per snapshot.
pub const BLOCK_TOKENS: usize = 256;

/// Lowercase hex encoding of a 32-byte hash (64 characters).
pub fn hex32(h: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in h.iter() {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Parse a 64-character hex string (either case) into a 32-byte hash.
pub fn unhex32(s: &str) -> Option<[u8; 32]> {
    let bytes = s.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let nibble = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = (nibble(bytes[2 * i])? << 4) | nibble(bytes[2 * i + 1])?;
    }
    Some(out)
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8]) {
    debug_assert_eq!(block.len(), 64);
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) =
        (state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7]);
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// SHA-256 digest of `data` (implemented here; no external crates).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut chunks = data.chunks_exact(64);
    for block in &mut chunks {
        sha256_compress(&mut state, block);
    }
    // Padding: 0x80, zeros, then the 64-bit big-endian bit length. The
    // remainder is < 64 bytes, so one or two final blocks are needed.
    let rem = chunks.remainder();
    let bitlen = (data.len() as u64).wrapping_mul(8);
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let tail_len = if rem.len() < 56 { 64 } else { 128 };
    tail[tail_len - 8..tail_len].copy_from_slice(&bitlen.to_be_bytes());
    for block in tail[..tail_len].chunks_exact(64) {
        sha256_compress(&mut state, block);
    }
    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hash_block(prev: &[u8; 32], tokens: &[u32]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(32 + tokens.len() * 4);
    buf.extend_from_slice(prev);
    for &t in tokens {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    sha256(&buf)
}

/// One chained SHA-256 hash per full 16K block over `tokens`.
///
/// Block *i* hashes `prev_hash || block token ids (LE u32)`, where
/// `prev_hash` is the previous block's hash and the first block's seed is
/// 32 zero bytes. A trailing partial block (fewer than `BLOCK_TOKENS`
/// tokens) gets no hash here; see [`partial_hash`]. Returns
/// `tokens.len() / BLOCK_TOKENS` hashes.
#[cfg(test)]
pub fn chain_hashes(tokens: &[u32]) -> Vec<[u8; 32]> {
    chain_hashes_with_seed(tokens, [0; 32])
}

pub(crate) fn chain_hashes_with_seed(tokens: &[u32], mut prev: [u8; 32]) -> Vec<[u8; 32]> {
    let full = tokens.len() / BLOCK_TOKENS;
    let mut out = Vec::with_capacity(full);
    for i in 0..full {
        let block = &tokens[i * BLOCK_TOKENS..(i + 1) * BLOCK_TOKENS];
        prev = hash_block(&prev, block);
        out.push(prev);
    }
    out
}

/// Hash of a trailing partial block: SHA-256 of
/// `prev || tokens (LE u32)`, where `prev` is the last full block hash
/// (or 32 zero bytes when there is no full block).
pub fn partial_hash(prev: &[u8; 32], tokens: &[u32]) -> [u8; 32] {
    hash_block(prev, tokens)
}

/// Manifest file name for a checkpoint whose last block hash is `last`:
/// lowercase hex plus `.kvmanifest`.
pub fn manifest_name(last: &[u8; 32]) -> String {
    let mut s = hex32(last);
    s.push_str(".kvmanifest");
    s
}

/// One saved checkpoint: its block hashes, the data file (name relative
/// to the store directory), token count, size in bytes, creation time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub blocks: Vec<[u8; 32]>,
    pub file: String,
    pub tokens: usize,
    pub bytes: u64,
    pub created_unix: u64,
    pub last_used_unix: u64,
}

impl Manifest {
    /// Serialize in the line format: `v1`, `tokens N`, `bytes N`,
    /// `created N`, `last_used N`, `file NAME`, then one `block HEX` line per block.
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        s.push_str("v1\n");
        s.push_str(&format!("tokens {}\n", self.tokens));
        s.push_str(&format!("bytes {}\n", self.bytes));
        s.push_str(&format!("created {}\n", self.created_unix));
        s.push_str(&format!("last_used {}\n", self.last_used_unix));
        s.push_str(&format!("file {}\n", self.file));
        for b in &self.blocks {
            s.push_str(&format!("block {}\n", hex32(b)));
        }
        s
    }

    /// Parse the format written by [`Manifest::to_text`]. Returns `None`
    /// for any malformed input (missing/wrong version, missing or
    /// unparsable header fields, empty file name, bad block hash).
    pub fn parse(text: &str) -> Option<Manifest> {
        let mut tokens: Option<usize> = None;
        let mut bytes: Option<u64> = None;
        let mut created_unix: Option<u64> = None;
        let mut last_used_unix: Option<u64> = None;
        let mut file: Option<String> = None;
        let mut blocks: Vec<[u8; 32]> = Vec::new();
        let mut seen_version = false;
        for raw in text.lines() {
            let line = raw.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            if line == "v1" {
                seen_version = true;
            } else if let Some(v) = line.strip_prefix("tokens ") {
                tokens = Some(v.trim().parse().ok()?);
            } else if let Some(v) = line.strip_prefix("bytes ") {
                bytes = Some(v.trim().parse().ok()?);
            } else if let Some(v) = line.strip_prefix("created ") {
                created_unix = Some(v.trim().parse().ok()?);
            } else if let Some(v) = line.strip_prefix("last_used ") {
                last_used_unix = Some(v.trim().parse().ok()?);
            } else if let Some(v) = line.strip_prefix("file ") {
                let name = v.trim();
                if name.is_empty() {
                    return None;
                }
                file = Some(name.to_string());
            } else if let Some(v) = line.strip_prefix("block ") {
                blocks.push(unhex32(v.trim())?);
            } else {
                return None;
            }
        }
        if !seen_version {
            return None;
        }
        let created = created_unix?;
        Some(Manifest {
            blocks,
            file: file?,
            tokens: tokens?,
            bytes: bytes?,
            created_unix: created,
            last_used_unix: last_used_unix.unwrap_or(created),
        })
    }
}

/// A directory of checkpoint manifests plus their data files, with a
/// byte budget enforced by evicting the oldest manifests first.
#[derive(Clone, Debug)]
pub struct Store {
    pub dir: PathBuf,
    pub budget_bytes: u64,
}

struct Loaded {
    manifest: Manifest,
    path: PathBuf,
}

impl Store {
    pub fn new(dir: impl AsRef<Path>, budget_bytes: u64) -> Self {
        Store {
            dir: dir.as_ref().to_path_buf(),
            budget_bytes,
        }
    }

    fn load_all(&self) -> Vec<Loaded> {
        let mut out = Vec::new();
        let entries = match fs::read_dir(&self.dir) {
            Ok(e) => e,
            Err(_) => return out,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().map(|e| e != "kvmanifest").unwrap_or(true) {
                continue;
            }
            if let Ok(text) = fs::read_to_string(&path) {
                if let Some(manifest) = Manifest::parse(&text) {
                    out.push(Loaded { manifest, path });
                }
            }
        }
        out
    }

    fn manifest_path(&self, m: &Manifest) -> PathBuf {
        if m.file.starts_with("df2-") {
            // Keep separate checkpoints for different partial tails in the same full block.
            return self.dir.join(manifest_name(&sha256(m.file.as_bytes())));
        }
        match m.blocks.last() {
            Some(last) => self.dir.join(manifest_name(last)),
            None => {
                // No block hash to name the file by; derive a stable
                // name from the data file name so the manifest is
                // still written and found by scanning the directory.
                let h = sha256(m.file.as_bytes());
                self.dir.join(manifest_name(&h))
            }
        }
    }

    /// The manifest that restores the most tokens for `hashes`
    /// (chain hashes of the new prompt, e.g. from [`chain_hashes`]).
    ///
    /// Scans `*.kvmanifest` in the store directory (unparsable files are
    /// ignored). A manifest must share at least one leading block hash
    /// with `hashes`. When `hashes` covers all its blocks and it holds at least one token,
    /// the restored token count is `manifest.tokens`, otherwise it is
    /// `common_blocks * BLOCK_TOKENS`. The candidate with the most
    /// restored tokens wins; ties go to the newest `created_unix`.
    #[cfg(test)]
    pub fn find_longest(&self, hashes: &[[u8; 32]]) -> Option<Manifest> {
        self.find_longest_matching(hashes, |_| true)
    }

    pub(crate) fn find_longest_matching(&self, hashes: &[[u8; 32]], matches: impl Fn(&Manifest) -> bool) -> Option<Manifest> {
        let mut best: Option<(Manifest, usize)> = None;
        for loaded in self.load_all() {
            let m = loaded.manifest;
            if !matches(&m) { continue; }
            let mut common = 0usize;
            while common < m.blocks.len()
                && common < hashes.len()
                && m.blocks[common] == hashes[common]
            {
                common += 1;
            }
            let restored: usize = if !m.blocks.is_empty()
                && common == m.blocks.len()
                && hashes.len() >= m.blocks.len()
                && m.tokens > 0
            {
                m.tokens
            } else if common >= 1 {
                common * BLOCK_TOKENS
            } else {
                continue;
            };
            let better = match &best {
                None => true,
                Some((bm, br)) => {
                    restored > *br
                        || (restored == *br && m.created_unix > bm.created_unix)
                }
            };
            if better {
                best = Some((m, restored));
            }
        }
        best.map(|(m, _)| m)
    }

    /// Write `m` as a manifest file in the store directory (created if
    /// needed), named [`manifest_name`] of its last block hash.
    pub fn record(&self, m: &Manifest) -> io::Result<()> {
        fs::create_dir_all(&self.dir)?;
        fs::write(self.manifest_path(m), m.to_text())
    }

    /// Update `last_used_unix` on a hit so LRU eviction keeps active agentic
    /// sessions and shared system prompts alive until the budget is exceeded.
    pub fn touch(&self, m: &Manifest, now_unix: u64) -> io::Result<()> {
        let mut updated = m.clone();
        updated.last_used_unix = now_unix.max(m.last_used_unix);
        self.record(&updated)
    }

    /// Count of valid manifests and total bytes in the store.
    pub fn stats(&self) -> (usize, u64) {
        let all = self.load_all();
        let bytes = all.iter().map(|l| l.manifest.bytes).sum();
        (all.len(), bytes)
    }

    /// Sum of `bytes` over all parsable manifests in the store.
    #[cfg(test)]
    pub fn total_bytes(&self) -> u64 {
        self.load_all().iter().map(|l| l.manifest.bytes).sum()
    }

    /// While the total stored bytes exceed `budget_bytes`, evict the
    /// least-recently-used manifest (lowest `last_used_unix`, then oldest
    /// `created_unix`) together with its data file.
    /// The single most-recently-used manifest is never evicted, even if it
    /// alone exceeds the budget. Returns the freed bytes.
    pub fn enforce_budget(&self) -> io::Result<u64> {
        let mut loaded = self.load_all();
        let mut total: u64 = loaded.iter().map(|l| l.manifest.bytes).sum();
        let mut freed: u64 = 0;
        while total > self.budget_bytes && loaded.len() > 1 {
            let mut lru = 0usize;
            for i in 1..loaded.len() {
                let (cur, old) = (
                    &loaded[i].manifest,
                    &loaded[lru].manifest,
                );
                if cur.last_used_unix < old.last_used_unix
                    || (cur.last_used_unix == old.last_used_unix && cur.created_unix < old.created_unix)
                    || (cur.last_used_unix == old.last_used_unix && cur.created_unix == old.created_unix && cur.file < old.file)
                {
                    lru = i;
                }
            }
            let victim = loaded.remove(lru);
            match fs::remove_file(&victim.path) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
            let data_path = self.dir.join(&victim.manifest.file);
            if data_path != victim.path {
                match fs::remove_file(&data_path) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
            freed += victim.manifest.bytes;
            total -= victim.manifest.bytes;
        }
        Ok(freed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn test_dir(name: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "kvstore-test-{}-{}-{}",
            name,
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn cleanup(dir: &Path) {
        let _ = fs::remove_dir_all(dir);
    }

    fn tokens(n: usize, seed: u32) -> Vec<u32> {
        (0..n).map(|i| seed.wrapping_add((i as u32).wrapping_mul(2654435761))).collect()
    }

    fn manifest(blocks: Vec<[u8; 32]>, file: &str, tokens: usize, bytes: u64, created: u64) -> Manifest {
        Manifest {
            blocks,
            file: file.to_string(),
            tokens,
            bytes,
            created_unix: created,
            last_used_unix: created,
        }
    }

    #[test]
    fn sha256_known_answers() {
        assert_eq!(
            hex32(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex32(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        // 56-byte message: padding spills into a second final block.
        assert_eq!(
            hex32(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn hex_roundtrip() {
        let h = sha256(b"hex");
        assert_eq!(unhex32(&hex32(&h)), Some(h));
        let up = hex32(&h).to_uppercase();
        assert_eq!(unhex32(&up), Some(h));
        assert_eq!(unhex32("abcd"), None);
        assert_eq!(unhex32(&"zz".repeat(32)), None);
        assert_eq!(unhex32(&format!("{}00", hex32(&h))), None);
    }

    #[test]
    fn chain_deterministic_and_prefix_sensitive() {
        let toks = tokens(3 * BLOCK_TOKENS + 100, 7);
        let a = chain_hashes(&toks);
        let b = chain_hashes(&toks);
        assert_eq!(a, b);
        assert_eq!(a.len(), 3);

        // A token in the second block (index 1) changes blocks 1..3 through the chain.
        let mut changed = toks.clone();
        changed[BLOCK_TOKENS + 5] ^= 0xffff;
        let c = chain_hashes(&changed);
        assert_eq!(c.len(), 3);
        assert_eq!(c[0], a[0]);
        assert_ne!(c[1], a[1]);
        assert_ne!(c[2], a[2]);

        // No full block, no hashes; exactly one full block, one hash.
        assert!(chain_hashes(&toks[..BLOCK_TOKENS - 1]).is_empty());
        assert_eq!(chain_hashes(&toks[..BLOCK_TOKENS]).len(), 1);
        assert!(chain_hashes(&[]).is_empty());

        // Partial hash: deterministic, chained, and token-sensitive.
        let tail = &toks[3 * BLOCK_TOKENS..];
        let p1 = partial_hash(&a[2], tail);
        assert_eq!(p1, partial_hash(&a[2], tail));
        let mut tail2 = tail.to_vec();
        tail2[0] ^= 1;
        assert_ne!(p1, partial_hash(&a[2], &tail2));
        assert_ne!(p1, partial_hash(&[0u8; 32], tail));
    }

    #[test]
    fn draft_checkpoint_lookup_isolated_from_regular_and_other_draft_entries() {
        let dir = test_dir("draft-namespace");
        let store = Store::new(&dir, 1_000_000);
        let input = tokens(BLOCK_TOKENS, 7);
        let pack_a = sha256(b"pack a");
        let pack_b = sha256(b"pack b");
        let hashes_a = chain_hashes_with_seed(&input, pack_a);
        let hashes_b = chain_hashes_with_seed(&input, pack_b);
        assert_ne!(hashes_a, hashes_b);
        assert_ne!(hashes_a, chain_hashes(&input));

        // Keep the prompt and turn in the index even if their partial tails share a block.
        for m in [
            manifest(hashes_a.clone(), "normal.kvdata", BLOCK_TOKENS + 80, 10, 100),
            manifest(hashes_a.clone(), "df2-a-prompt.kvdata", BLOCK_TOKENS + 50, 10, 100),
            manifest(hashes_a.clone(), "df2-a-turn.kvdata", BLOCK_TOKENS + 70, 10, 100),
            manifest(hashes_b, "df2-b-example.kvdata", BLOCK_TOKENS + 90, 10, 100),
        ] {
            store.record(&m).unwrap();
        }
        let restricted = store.find_longest_matching(&hashes_a, |m| {
            m.file.starts_with("df2-a-") && m.tokens <= BLOCK_TOKENS + 50
        });
        assert_eq!(restricted.unwrap().file, "df2-a-prompt.kvdata");
        let normal = store.find_longest_matching(&hashes_a, |m| !m.file.starts_with("df2-"));
        assert_eq!(normal.unwrap().file, "normal.kvdata");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn manifest_roundtrip_and_parse_rejects() {
        let m = manifest(
            vec![sha256(b"one"), sha256(b"two")],
            "data-file.kvdata",
            40000,
            123456,
            1700000000,
        );
        let text = m.to_text();
        assert!(text.starts_with("v1\ntokens 40000\nbytes 123456\ncreated 1700000000\nlast_used 1700000000\nfile data-file.kvdata\n"));
        assert_eq!(Manifest::parse(&text), Some(m.clone()));
        // Empty blocks also round-trip.
        let m0 = manifest(vec![], "partial.kvdata", 12, 34, 56);
        assert_eq!(Manifest::parse(&m0.to_text()), Some(m0));
        // Malformed inputs are rejected.
        assert_eq!(Manifest::parse(""), None);
        assert_eq!(Manifest::parse("tokens 1\nbytes 2\ncreated 3\nfile x\n"), None);
        assert_eq!(Manifest::parse("v2\ntokens 1\nbytes 2\ncreated 3\nfile x\n"), None);
        assert_eq!(Manifest::parse("v1\ntokens nope\nbytes 2\ncreated 3\nfile x\n"), None);
        assert_eq!(Manifest::parse("v1\ntokens 1\nbytes 2\ncreated 3\n"), None);
        assert_eq!(Manifest::parse("v1\ntokens 1\nbytes 2\ncreated 3\nfile x\nblock zz\n"), None);
    }

    #[test]
    fn manifest_name_format() {
        let h = sha256(b"abc");
        assert_eq!(manifest_name(&h), format!("{}.kvmanifest", hex32(&h)));
        assert!(manifest_name(&h).ends_with(".kvmanifest"));
    }

    #[test]
    fn find_longest_picks_longest_prefix() {
        let dir = test_dir("find");
        let store = Store::new(&dir, 1_000_000);
        let hashes = chain_hashes(&tokens(3 * BLOCK_TOKENS, 42));
        let short = manifest(vec![hashes[0]], "short.kvdata", BLOCK_TOKENS, 10, 100);
        let long = manifest(vec![hashes[0], hashes[1]], "long.kvdata", 2 * BLOCK_TOKENS, 10, 200);
        let divergent = manifest(
            vec![hashes[0], sha256(b"other")],
            "div.kvdata",
            2 * BLOCK_TOKENS,
            10,
            300,
        );
        store.record(&short).unwrap();
        store.record(&long).unwrap();
        store.record(&divergent).unwrap();
        // record writes the manifest named by the last block hash.
        assert!(dir.join(manifest_name(&hashes[1])).exists());
        // Unparsable manifests are ignored by the scan.
        fs::write(dir.join("junk.kvmanifest"), "garbage\n").unwrap();

        let found = store.find_longest(&hashes).expect("a candidate");
        assert_eq!(found.file, "long.kvdata");
        assert_eq!(found.created_unix, 200);

        // No shared leading block, and no hashes at all: no candidate.
        assert_eq!(store.find_longest(&[sha256(b"nope")]), None);
        assert_eq!(store.find_longest(&[]), None);
        cleanup(&dir);
    }

    #[test]
    fn find_longest_exact_full_and_tie_break() {
        // Exact-full: the query covers every block of `exact`, so its
        // restored count is its token count (40000, past the second
        // block). That beats a newer manifest sharing only the same
        // two-block prefix (32768 restored tokens).
        let dir = test_dir("exact");
        let store = Store::new(&dir, 1_000_000);
        let hashes = chain_hashes(&tokens(3 * BLOCK_TOKENS, 99));
        let exact = manifest(vec![hashes[0], hashes[1]], "exact.kvdata", 40000, 10, 100);
        let longer_newer = manifest(
            vec![hashes[0], hashes[1], hashes[2]],
            "longer-newer.kvdata",
            3 * BLOCK_TOKENS,
            10,
            999,
        );
        store.record(&exact).unwrap();
        store.record(&longer_newer).unwrap();
        let found = store.find_longest(&hashes[..2]).expect("a candidate");
        assert_eq!(found.file, "exact.kvdata");
        cleanup(&dir);

        // Tie on restored tokens: the newest manifest wins.
        let dir = test_dir("tie");
        let store = Store::new(&dir, 1_000_000);
        let older = manifest(vec![hashes[0], sha256(b"o1")], "older.kvdata", 2 * BLOCK_TOKENS, 10, 100);
        let newer = manifest(vec![hashes[0], sha256(b"o2")], "newer.kvdata", 2 * BLOCK_TOKENS, 10, 200);
        store.record(&older).unwrap();
        store.record(&newer).unwrap();
        let found = store.find_longest(&hashes[..2]).expect("a candidate");
        assert_eq!(found.file, "newer.kvdata");
        cleanup(&dir);
    }

    #[test]
    fn total_bytes_and_enforce_budget_evicts_oldest_first() {
        let dir = test_dir("budget");
        let store = Store::new(&dir, 1500);
        assert_eq!(store.total_bytes(), 0);

        let blocks: Vec<[u8; 32]> = (0..3).map(|i| sha256(format!("budget-{i}").as_bytes())).collect();
        let files = ["data1.kvdata", "data2.kvdata", "data3.kvdata"];
        let created = [100u64, 200, 300];
        for i in 0..3 {
            fs::write(dir.join(files[i]), vec![0u8; 1000]).unwrap();
            store
                .record(&manifest(vec![blocks[i]], files[i], BLOCK_TOKENS, 1000, created[i]))
                .unwrap();
        }
        fs::write(dir.join("junk.kvmanifest"), "garbage\n").unwrap();
        assert_eq!(store.total_bytes(), 3000);

        // Budget 1500: evict created 100, then 200; keep the newest.
        let freed = store.enforce_budget().unwrap();
        assert_eq!(freed, 2000);
        assert_eq!(store.total_bytes(), 1000);
        assert!(!dir.join(files[0]).exists());
        assert!(!dir.join(files[1]).exists());
        assert!(dir.join(files[2]).exists());
        assert!(!dir.join(manifest_name(&blocks[0])).exists());
        assert!(!dir.join(manifest_name(&blocks[1])).exists());
        assert!(dir.join(manifest_name(&blocks[2])).exists());
        cleanup(&dir);
    }

    #[test]
    fn enforce_budget_never_evicts_single_newest() {
        let dir = test_dir("keepnewest");
        let store = Store::new(&dir, 100);
        let last = sha256(b"only");
        fs::write(dir.join("only.kvdata"), vec![0u8; 5000]).unwrap();
        store
            .record(&manifest(vec![last], "only.kvdata", BLOCK_TOKENS, 5000, 42))
            .unwrap();
        assert_eq!(store.total_bytes(), 5000);
        let freed = store.enforce_budget().unwrap();
        assert_eq!(freed, 0);
        assert_eq!(store.total_bytes(), 5000);
        assert!(dir.join("only.kvdata").exists());
        assert!(dir.join(manifest_name(&last)).exists());
        cleanup(&dir);
    }

    #[test]
    fn parse_v1_without_last_used_falls_back_to_created() {
        let legacy = "v1\ntokens 512\nbytes 1024\ncreated 1700000123\nfile old.kvdata\n";
        let m = Manifest::parse(legacy).expect("legacy manifest parses");
        assert_eq!(m.created_unix, 1700000123);
        assert_eq!(m.last_used_unix, 1700000123);
    }

    #[test]
    fn enforce_budget_evicts_lru_not_fifo_after_touch() {
        let dir = test_dir("lru");
        let store = Store::new(&dir, 2200);
        let b1 = sha256(b"lru-1");
        let b2 = sha256(b"lru-2");
        let b3 = sha256(b"lru-3");
        for (f, b, ts) in [("f1.kvdata", b1, 100), ("f2.kvdata", b2, 200), ("f3.kvdata", b3, 300)] {
            fs::write(dir.join(f), vec![0u8; 1000]).unwrap();
            store.record(&manifest(vec![b], f, BLOCK_TOKENS, 1000, ts)).unwrap();
        }
        // Touch the oldest entry (created=100) so it becomes the most recently used.
        let m1 = manifest(vec![b1], "f1.kvdata", BLOCK_TOKENS, 1000, 100);
        store.touch(&m1, 500).unwrap();

        let freed = store.enforce_budget().unwrap();
        assert_eq!(freed, 1000);
        assert!(dir.join("f1.kvdata").exists(), "touched oldest entry must survive LRU eviction");
        assert!(!dir.join("f2.kvdata").exists(), "untouched f2 (last_used=200) must be evicted");
        assert!(dir.join("f3.kvdata").exists());
        cleanup(&dir);
    }

    #[test]
    fn stats_reports_entry_count_and_bytes() {
        let dir = test_dir("stats");
        let store = Store::new(&dir, 10_000);
        assert_eq!(store.stats(), (0, 0));
        let b1 = sha256(b"s1");
        let b2 = sha256(b"s2");
        store.record(&manifest(vec![b1], "s1.kvdata", BLOCK_TOKENS, 1200, 10)).unwrap();
        store.record(&manifest(vec![b2], "s2.kvdata", BLOCK_TOKENS, 800, 20)).unwrap();
        assert_eq!(store.stats(), (2, 2000));
        cleanup(&dir);
    }
}

