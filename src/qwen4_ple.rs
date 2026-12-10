//! Qwen4 PLE hash and SSD-backed GGUF row gather.
//!
//! Hash semantics follow llama.cpp's qwen4exp graph. The I/O strategy follows Strata's
//! PLE reader: gather only touched pages, deduplicate within a batch, and queue
//! unbuffered positional reads. The engine owns token history and GGUF parsing.

use std::io;

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

pub struct PleHash {
    eos: i32,
    multipliers: Vec<u64>,
    heads_per_ngram: usize,
    vocab_sizes: Vec<u64>,
    offsets: Vec<u64>,
}

impl PleHash {
    /// Supply the qwen4exp.ple metadata and row count from the same model.
    pub fn new(
        eos: i32,
        heads_per_ngram: usize,
        multipliers: &[u64],
        vocab_sizes: &[u64],
        offsets: &[u64],
        row_count: u64,
    ) -> io::Result<Self> {
        if eos < 0 || multipliers.len() < 2 || heads_per_ngram == 0 {
            return Err(invalid("invalid Qwen4 PLE n-gram geometry"));
        }
        let head_count = (multipliers.len() - 1)
            .checked_mul(heads_per_ngram)
            .ok_or_else(|| invalid("PLE head count overflow"))?;
        if vocab_sizes.len() != head_count || offsets.len() != head_count {
            return Err(invalid("PLE head metadata length mismatch"));
        }
        for (&size, &offset) in vocab_sizes.iter().zip(offsets) {
            let end = offset
                .checked_add(size)
                .ok_or_else(|| invalid("PLE head range overflow"))?;
            if size == 0 || end > row_count || end > (i32::MAX as u64) + 1 {
                return Err(invalid("PLE head range exceeds table or GGML row index"));
            }
        }
        Ok(Self {
            eos,
            multipliers: multipliers.to_vec(),
            heads_per_ngram,
            vocab_sizes: vocab_sizes.to_vec(),
            offsets: offsets.to_vec(),
        })
    }

    pub fn head_count(&self) -> usize {
        self.offsets.len()
    }

    pub fn history_len(&self) -> usize {
        self.multipliers.len() - 1
    }

    /// Hash one token and its oldest-first history (any length; only the newest history_len entries are used).
    /// A negative or missing predecessor, or EOS, resets that position and
    /// everything older. EOS on the current token does not reset its history.
    pub fn rows(&self, token: i32, previous: &[i32], out: &mut [u32]) -> io::Result<()> {
        if token < 0 || out.len() != self.head_count() {
            return Err(invalid("invalid PLE token or row output size"));
        }
        let mut mixed = (token as u64).wrapping_mul(self.multipliers[0]);
        let mut cut = false;
        for ((&multiplier, predecessor), (ngram, heads)) in self.multipliers[1..]
            .iter()
            .zip(previous.iter().rev().copied().chain(std::iter::repeat(-1)))
            .zip(out.chunks_exact_mut(self.heads_per_ngram).enumerate())
        {
            cut |= predecessor < 0 || predecessor == self.eos;
            let token = if cut { self.eos } else { predecessor };
            mixed ^= (token as u64).wrapping_mul(multiplier);
            let base = ngram * self.heads_per_ngram;
            for (head, index) in heads.iter_mut().enumerate() {
                let h = base + head;
                *index = (mixed % self.vocab_sizes[h] + self.offsets[h]) as u32;
            }
        }
        Ok(())
    }
}

/// Encodings used by Strata PLE tables. I8 is only valid with the explicit
/// strata.ple.format=f8_e4m3 marker and a positive strata.ple.scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PleFormat {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Iq4Nl,
    Fp8E4m3 { scale: f32 },
}

impl PleFormat {
    pub fn from_ggml_type(kind: u32) -> io::Result<Self> {
        match kind {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            20 => Ok(Self::Iq4Nl),
            30 => Ok(Self::Bf16),
            _ => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("unsupported Qwen4 PLE GGML type {kind}"),
            )),
        }
    }

    fn block_layout(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 | Self::Iq4Nl => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Fp8E4m3 { .. } => (1, 1),
        }
    }

    pub fn row_bytes(self, width: usize) -> io::Result<usize> {
        let (values, bytes) = self.block_layout();
        if width == 0 || width % values != 0 {
            return Err(invalid(
                "PLE row width is incompatible with GGML block size",
            ));
        }
        if let Self::Fp8E4m3 { scale } = self {
            if !scale.is_finite() || scale <= 0.0 {
                return Err(invalid("invalid PLE FP8 scale"));
            }
        }
        (width / values)
            .checked_mul(bytes)
            .ok_or_else(|| invalid("PLE row size overflow"))
    }

    fn decode(self, raw: &[u8], out: &mut [f32]) {
        match self {
            Self::F32 => {
                for (src, dst) in raw.chunks_exact(4).zip(out) {
                    *dst = f32::from_le_bytes(src.try_into().unwrap());
                }
            }
            Self::F16 | Self::Bf16 => {
                for (src, dst) in raw.chunks_exact(2).zip(out) {
                    let bits = u16::from_le_bytes([src[0], src[1]]);
                    *dst = if self == Self::F16 {
                        half(bits)
                    } else {
                        f32::from_bits(u32::from(bits) << 16)
                    };
                }
            }
            Self::Fp8E4m3 { scale } => {
                for (&src, dst) in raw.iter().zip(out) {
                    *dst = FP8_E4M3[src as usize] * scale;
                }
            }
            Self::Q8_0 => {
                for (src, dst) in raw.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                    let d = half(u16::from_le_bytes([src[0], src[1]]));
                    for (&code, value) in src[2..].iter().zip(dst) {
                        *value = d * f32::from(code as i8);
                    }
                }
            }
            _ => {
                let (_, block_bytes) = self.block_layout();
                let asymmetric = matches!(self, Self::Q4_1 | Self::Q5_1);
                let five_bit = matches!(self, Self::Q5_0 | Self::Q5_1);
                for (src, dst) in raw.chunks_exact(block_bytes).zip(out.chunks_exact_mut(32)) {
                    let d = half(u16::from_le_bytes([src[0], src[1]]));
                    let m = if asymmetric {
                        half(u16::from_le_bytes([src[2], src[3]]))
                    } else {
                        0.0
                    };
                    let qs = block_bytes - 16;
                    let high = if five_bit {
                        u32::from_le_bytes(src[qs - 4..qs].try_into().unwrap())
                    } else {
                        0
                    };
                    for j in 0..16 {
                        let packed = src[qs + j];
                        let codes = [packed & 15, packed >> 4];
                        for (part, code) in codes.into_iter().enumerate() {
                            let i = j + 16 * part;
                            let code = i32::from(code) | (((high >> i) as i32 & 1) << 4);
                            let value = match self {
                                Self::Iq4Nl => i32::from(IQ4_NL[code as usize]),
                                Self::Q4_0 => code - 8,
                                Self::Q5_0 => code - 16,
                                _ => code,
                            };
                            let scaled = d * value as f32;
                            dst[i] = if asymmetric { scaled + m } else { scaled };
                        }
                    }
                }
            }
        }
    }
}

const IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
const FP8_E4M3: [f32; 256] = {
    let mut values = [0.0; 256];
    let mut i = 0;
    while i < 256 {
        let exponent = (i >> 3) & 15;
        let mantissa = i & 7;
        let value = if exponent == 0 {
            mantissa as f32 / 512.0
        } else if exponent == 15 && mantissa == 7 {
            f32::NAN
        } else {
            (8 + mantissa) as f32 * (1_u32 << exponent) as f32 / 1024.0
        };
        values[i] = if i & 128 != 0 { -value } else { value };
        i += 1;
    }
    values
};

fn half(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 31);
    let mantissa = u32::from(bits & 0x03ff);
    match exponent {
        0 if mantissa == 0 => f32::from_bits(sign),
        0 => {
            let shift = mantissa.leading_zeros() - 21;
            f32::from_bits(sign | ((113 - shift) << 23) | (((mantissa << shift) & 1023) << 13))
        }
        31 => f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)),
    }
}

#[cfg(windows)]
pub use windows_io::{ensure_sidecar, PleIoOptions, PleIoStats, PleReader};

#[cfg(windows)]
mod windows_io {
    use super::{invalid, PleFormat};
    use std::cell::UnsafeCell;
    use std::fs::{File, OpenOptions};
    use std::io::{self, Read, Seek, SeekFrom};
    use std::os::windows::{
        fs::OpenOptionsExt,
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
    };
    use std::path::Path;
    use std::ptr;

    const PAGE: usize = 4096;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const ERROR_IO_PENDING: i32 = 997;

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateEventW(attrs: *mut u8, manual: i32, initial: i32, name: *const u16) -> usize;
        fn ResetEvent(event: usize) -> i32;
        fn ReadFile(
            file: usize,
            buffer: *mut u8,
            len: u32,
            read: *mut u32,
            overlapped: *mut Overlapped,
        ) -> i32;
        fn GetOverlappedResult(
            file: usize,
            overlapped: *mut Overlapped,
            transferred: *mut u32,
            wait: i32,
        ) -> i32;
    }

    #[repr(align(4096))]
    struct Page([u8; PAGE]);

    struct Slot {
        buffer: Box<UnsafeCell<Page>>,
        io: Box<UnsafeCell<Overlapped>>,
        event: usize,
        _event: OwnedHandle,
    }

    impl Slot {
        fn new() -> io::Result<Self> {
            let event = unsafe { CreateEventW(ptr::null_mut(), 1, 0, ptr::null()) };
            if event == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                buffer: Box::new(UnsafeCell::new(Page([0; PAGE]))),
                io: Box::new(UnsafeCell::new(Overlapped {
                    internal: 0,
                    internal_high: 0,
                    offset: 0,
                    offset_high: 0,
                    event,
                })),
                event,
                _event: unsafe { OwnedHandle::from_raw_handle(event as _) },
            })
        }

        fn submit(&self, file: usize, page: u64) -> io::Result<()> {
            // No operation is pending in this slot. Its boxed buffer and OVERLAPPED
            // stay at stable addresses until read_pieces drains all submitted I/O.
            unsafe {
                let io = self.io.get();
                (*io).internal = 0;
                (*io).internal_high = 0;
                (*io).offset = page as u32;
                (*io).offset_high = (page >> 32) as u32;
                if ResetEvent(self.event) == 0 {
                    return Err(io::Error::last_os_error());
                }
                if ReadFile(
                    file,
                    self.buffer.get().cast(),
                    PAGE as u32,
                    ptr::null_mut(),
                    io,
                ) != 0
                {
                    return Ok(());
                }
            }
            let error = io::Error::last_os_error();
            if error.raw_os_error() == Some(ERROR_IO_PENDING) {
                Ok(())
            } else {
                Err(error)
            }
        }

        fn complete(&self, file: usize) -> io::Result<&[u8]> {
            let mut bytes = 0;
            if unsafe { GetOverlappedResult(file, self.io.get(), &mut bytes, 1) } == 0 {
                return Err(io::Error::last_os_error());
            }
            // The OS has finished writing this slot. The slice is consumed
            // before the slot is submitted again.
            Ok(&unsafe { &*self.buffer.get() }.0[..bytes as usize])
        }
    }

    /// The PLE table as its own file next to the GGUF (created once, verified on every open). Direct reads of a
    /// file that is also memory-mapped are serialised by NTFS (16 random 4 KB reads: 1.55 ms instead of 0.31 ms),
    /// and the engine maps the GGUF for its weights. Returns None when there is not enough disk space.
    pub fn ensure_sidecar(gguf: &Path, offset: u64, len: u64) -> io::Result<Option<std::path::PathBuf>> {
        use std::os::windows::fs::{FileExt, OpenOptionsExt};
        const CHUNK: usize = 8 << 20;
        let name = format!("{}.ple-{}-{}.bin", gguf.file_name().and_then(|n| n.to_str()).unwrap_or("model"), offset, len);
        let side = gguf.with_file_name(name);
        let padded = (len + PAGE as u64 - 1) / PAGE as u64 * PAGE as u64;
        let mut buf = vec![0u8; CHUNK + 2 * PAGE];
        let a0 = (PAGE - buf.as_ptr() as usize % PAGE) % PAGE;
        let src = OpenOptions::new().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(gguf)?;
        // read [off, off + n) of the GGUF into `out` with aligned direct reads
        let mut read_src = |off: u64, out: &mut [u8], buf: &mut Vec<u8>| -> io::Result<()> {
            let n = out.len();
            let base = off / PAGE as u64 * PAGE as u64;
            let skip = (off - base) as usize;
            let want = (skip + n + PAGE - 1) / PAGE * PAGE;
            let b = &mut buf[a0..a0 + want];
            let mut got = 0;
            while got < want {
                let r = src.seek_read(&mut b[got..], base + got as u64)?;
                if r == 0 { break; }
                got += r;
            }
            if got < skip + n { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short GGUF read")); }
            out.copy_from_slice(&b[skip..skip + n]);
            Ok(())
        };
        let verify = |side: &Path, read_src: &mut dyn FnMut(u64, &mut [u8], &mut Vec<u8>) -> io::Result<()>, buf: &mut Vec<u8>| -> io::Result<bool> {
            let f = match OpenOptions::new().read(true).open(side) { Ok(f) => f, Err(_) => return Ok(false) };
            if f.metadata()?.len() != padded { return Ok(false); }
            let n = (1u64 << 20).min(len) as usize;
            let mut a = vec![0u8; n];
            let mut b = vec![0u8; n];
            for at in [0u64, len - n as u64, len / 2] {
                read_src(offset + at, &mut a, buf)?;
                f.seek_read(&mut b, at)?;
                if a != b { return Ok(false); }
            }
            Ok(true)
        };
        if verify(&side, &mut read_src, &mut buf)? {
            return Ok(Some(side));
        }
        // free space: keep 4 GB spare
        #[link(name = "kernel32")]
        extern "system" {
            fn GetDiskFreeSpaceExW(dir: *const u16, avail: *mut u64, total: *mut u64, free: *mut u64) -> i32;
        }
        let dir = gguf.parent().unwrap_or(Path::new("."));
        let wdir: Vec<u16> = dir.as_os_str().to_string_lossy().encode_utf16().chain(Some(0)).collect();
        let (mut avail, mut tot, mut fr) = (0u64, 0u64, 0u64);
        if unsafe { GetDiskFreeSpaceExW(wdir.as_ptr(), &mut avail, &mut tot, &mut fr) } == 0 || avail < padded + (4u64 << 30) {
            return Ok(None);
        }
        let tmp = side.with_extension("tmp");
        let t0 = std::time::Instant::now();
        {
            let dst = OpenOptions::new().write(true).create(true).truncate(true)
                .custom_flags(FILE_FLAG_NO_BUFFERING | 0x8000_0000 /* WRITE_THROUGH */).open(&tmp)?;
            let mut out = vec![0u8; CHUNK + PAGE];
            let o0 = (PAGE - out.as_ptr() as usize % PAGE) % PAGE;
            let mut at = 0u64;
            while at < len {
                let n = (CHUNK as u64).min(len - at) as usize;
                let w = (n + PAGE - 1) / PAGE * PAGE;
                let ob = &mut out[o0..o0 + w];
                ob[n..].fill(0);
                read_src(offset + at, &mut ob[..n], &mut buf)?;
                let mut put = 0;
                while put < w {
                    put += dst.seek_write(&ob[put..], at + put as u64)?;
                }
                at += n as u64;
            }
        }
        std::fs::rename(&tmp, &side)?;
        eprintln!("[qwen4] PLE table copied to {} ({:.1} GB in {:.1}s)", side.display(), len as f64 / 1e9, t0.elapsed().as_secs_f64());
        if !verify(&side, &mut read_src, &mut buf)? {
            return Err(invalid("PLE sidecar verification failed"));
        }
        Ok(Some(side))
    }

    /// Raw overlapped direct-I/O latency: `batches` rounds of `qd` random 4 KB page reads; mean microseconds a round.
    pub fn bench_raw(path: &Path, batches: usize, qd: usize) -> io::Result<f64> {
        use std::os::windows::fs::OpenOptionsExt;
        let f = std::fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING).open(path)?;
        let pages = f.metadata()?.len() / PAGE as u64;
        let h = f.as_raw_handle() as usize;
        let slots: Vec<Slot> = (0..qd).map(|_| Slot::new()).collect::<io::Result<_>>()?;
        let mut x = 0x1234_5678_9abc_def1u64;
        let t0 = std::time::Instant::now();
        for _ in 0..batches {
            for sl in &slots {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                sl.submit(h, (x % pages) * PAGE as u64)?;
            }
            for sl in &slots {
                sl.complete(h)?;
            }
        }
        Ok(t0.elapsed().as_secs_f64() * 1e6 / batches as f64)
    }

    /// Queue depth limits per-batch outstanding I/O. The packed-row cache is
    /// bounded by cache_rows; set it to zero for an uncached benchmark.
    #[derive(Clone, Copy, Debug)]
    pub struct PleIoOptions {
        pub queue_depth: usize,
        pub cache_rows: usize,
    }

    impl Default for PleIoOptions {
        fn default() -> Self {
            Self {
                queue_depth: 256,
                cache_rows: std::env::var("QWEN4_PLE_CACHE_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(262_144),
            }
        }
    }

    #[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PleIoStats {
        pub rows: u64,
        pub cache_hits: u64,
        pub direct_pages: u64,
        pub tail_pages: u64,
    }

    #[derive(Clone, Copy)]
    struct Piece {
        page: u64,
        start: usize,
        len: usize,
        dest: usize,
    }

    /// A single GGUF tensor whose first dimension is contiguous. Only requested
    /// pages are read. For split GGUF, pass the shard containing the PLE tensor.
    /// A live memory mapping on that same shard can serialize Windows direct I/O.
    pub struct PleReader {
        direct: File,
        tail: Option<File>,
        file_len: u64,
        table_offset: u64,
        row_count: u64,
        width: usize,
        row_bytes: usize,
        format: PleFormat,
        slots: Box<[Slot]>,
        cache_bytes: Vec<u8>,
        cache_tags: Vec<Option<u32>>,
        raw: Vec<u8>,
        pieces: Vec<Piece>,
        missing: Vec<usize>,
        groups: Vec<(usize, usize)>,
        stats: PleIoStats,
    }

    impl PleReader {
        /// table_offset is the absolute file offset: GGUF data start + tensor offset.
        pub fn open(
            path: impl AsRef<Path>,
            table_offset: u64,
            row_count: u64,
            head_dim: usize,
            format: PleFormat,
        ) -> io::Result<Self> {
            Self::open_with_options(
                path,
                table_offset,
                row_count,
                head_dim,
                format,
                PleIoOptions::default(),
            )
        }

        pub fn open_with_options(
            path: impl AsRef<Path>,
            table_offset: u64,
            row_count: u64,
            head_dim: usize,
            format: PleFormat,
            options: PleIoOptions,
        ) -> io::Result<Self> {
            let row_bytes = format.row_bytes(head_dim)?;
            if row_bytes > PAGE
                || row_count == 0
                || row_count > u64::from(u32::MAX) + 1
                || !(1..=256).contains(&options.queue_depth)
            {
                return Err(invalid("invalid PLE table geometry or queue depth"));
            }
            let end = row_count
                .checked_mul(row_bytes as u64)
                .and_then(|len| table_offset.checked_add(len))
                .ok_or_else(|| invalid("PLE table extent overflow"))?;
            let cache_len = row_bytes
                .checked_mul(options.cache_rows)
                .ok_or_else(|| invalid("PLE row cache size overflow"))?;
            eprintln!("[qwen4] PLE reader: row cache {} rows ({:.2} MB)", options.cache_rows, cache_len as f64 / 1e6);
            let path = path.as_ref();
            let direct = OpenOptions::new()
                .read(true)
                .custom_flags(FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING)
                .open(path)?;
            let file_len = direct.metadata()?.len();
            if end > file_len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated GGUF PLE tensor",
                ));
            }
            // The final partial page might not satisfy a device's sector-size
            // requirement. Open a cached handle only if this tensor touches it.
            let tail = if end > file_len / PAGE as u64 * PAGE as u64 {
                Some(
                    OpenOptions::new()
                        .read(true)
                        .custom_flags(FILE_FLAG_RANDOM_ACCESS)
                        .open(path)?,
                )
            } else {
                None
            };
            let slots = (0..options.queue_depth)
                .map(|_| Slot::new())
                .collect::<io::Result<Vec<_>>>()?
                .into_boxed_slice();
            Ok(Self {
                direct,
                tail,
                file_len,
                table_offset,
                row_count,
                width: head_dim,
                row_bytes,
                format,
                slots,
                cache_bytes: vec![0; cache_len],
                cache_tags: vec![None; options.cache_rows],
                raw: Vec::new(),
                pieces: Vec::new(),
                missing: Vec::new(),
                groups: Vec::with_capacity(options.queue_depth),
                stats: PleIoStats::default(),
            })
        }

        pub fn head_dim(&self) -> usize {
            self.width
        }

        pub fn stats(&self) -> PleIoStats {
            self.stats
        }

        /// Bytes of the packed-row cache allocated at open (cache_rows * row_bytes; 0 when the
        /// cache is off, QWEN4_PLE_CACHE_ROWS=0). The buffer is allocated in full, filled or not.
        pub fn cache_capacity_bytes(&self) -> usize {
            self.cache_bytes.len()
        }

        pub(crate) fn cache_slot(&self, row: u32) -> Option<usize> {
            let n = self.cache_tags.len();
            if n == 0 {
                return None;
            }
            // Mix all bits before reducing so adjacent head ranges do not
            // systematically alias in a power-of-two cache.
            let hash = u64::from(row).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            Some(((hash >> 32) as usize) % n)
        }

        /// Gather in the caller's row order. Output is row-major, so token-major
        /// row IDs from PleHash yield token/head/channel order. Call on a worker
        /// to overlap I/O with earlier GPU work, and use bounded prompt chunks.
        /// Discard output if the method returns an error.
        pub fn gather(&mut self, rows: &[u32], out: &mut [f32]) -> io::Result<()> {
            if rows.len().checked_mul(self.width) != Some(out.len())
                || rows.iter().any(|&row| u64::from(row) >= self.row_count)
            {
                return Err(invalid("invalid PLE row index or gather output size"));
            }
            self.pieces.clear();
            self.missing.clear();
            self.raw.clear();
            self.stats.rows += rows.len() as u64;
            for (i, &row) in rows.iter().enumerate() {
                if let Some(slot) = self.cache_slot(row) {
                    if self.cache_tags[slot] == Some(row) {
                        let start = slot * self.row_bytes;
                        self.format.decode(
                            &self.cache_bytes[start..start + self.row_bytes],
                            &mut out[i * self.width..(i + 1) * self.width],
                        );
                        self.stats.cache_hits += 1;
                        continue;
                    }
                }
                let mut dest = self.missing.len() * self.row_bytes;
                self.missing.push(i);
                let mut offset = self.table_offset + u64::from(row) * self.row_bytes as u64;
                let mut remaining = self.row_bytes;
                while remaining != 0 {
                    let start = (offset % PAGE as u64) as usize;
                    let len = remaining.min(PAGE - start);
                    self.pieces.push(Piece {
                        page: offset - start as u64,
                        start,
                        len,
                        dest,
                    });
                    remaining -= len;
                    offset += len as u64;
                    dest += len;
                }
            }
            self.raw.resize(self.missing.len() * self.row_bytes, 0);
            self.pieces.sort_unstable_by_key(|p| p.page);
            self.read_pieces()?;
            for (miss, &i) in self.missing.iter().enumerate() {
                let start = miss * self.row_bytes;
                let packed = &self.raw[start..start + self.row_bytes];
                self.format
                    .decode(packed, &mut out[i * self.width..(i + 1) * self.width]);
                if let Some(slot) = self.cache_slot(rows[i]) {
                    let start = slot * self.row_bytes;
                    self.cache_bytes[start..start + self.row_bytes].copy_from_slice(packed);
                    self.cache_tags[slot] = Some(rows[i]);
                }
            }
            Ok(())
        }

        fn copy_pieces(pieces: &[Piece], src: &[u8], raw: &mut [u8]) -> io::Result<()> {
            for p in pieces {
                let range = src.get(p.start..p.start + p.len).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::UnexpectedEof, "short PLE page read")
                })?;
                raw[p.dest..p.dest + p.len].copy_from_slice(range);
            }
            Ok(())
        }

        fn read_pieces(&mut self) -> io::Result<()> {
            let file = self.direct.as_raw_handle() as usize;
            let full_end = self.file_len / PAGE as u64 * PAGE as u64;
            let mut i = 0;
            while i < self.pieces.len() {
                self.groups.clear();
                while i < self.pieces.len() && self.groups.len() < self.slots.len() {
                    let page = self.pieces[i].page;
                    if page >= full_end {
                        break;
                    }
                    let end = i + self.pieces[i..].partition_point(|p| p.page == page);
                    self.groups.push((i, end));
                    i = end;
                }
                if self.groups.is_empty() {
                    let page = self.pieces[i].page;
                    let n = (self.file_len - page) as usize;
                    let tail = self
                        .tail
                        .as_mut()
                        .ok_or_else(|| invalid("missing PLE tail handle"))?;
                    tail.seek(SeekFrom::Start(page))?;
                    tail.read_exact(&mut self.slots[0].buffer.get_mut().0[..n])?;
                    Self::copy_pieces(
                        &self.pieces[i..],
                        &self.slots[0].buffer.get_mut().0[..n],
                        &mut self.raw,
                    )?;
                    self.stats.tail_pages += 1;
                    break;
                }
                let mut pending = 0;
                let mut error = None;
                for (slot, &(start, _)) in self.slots.iter_mut().zip(&self.groups) {
                    match slot.submit(file, self.pieces[start].page) {
                        Ok(()) => pending += 1,
                        Err(e) => {
                            error = Some(e);
                            break;
                        }
                    }
                }
                // Drain all accepted operations even on error, before any slot
                // can be reused or dropped.
                for (slot, &(start, end)) in self.slots[..pending].iter_mut().zip(&self.groups) {
                    let result = slot.complete(file).and_then(|bytes| {
                        Self::copy_pieces(&self.pieces[start..end], bytes, &mut self.raw)
                    });
                    if let Err(e) = result {
                        error.get_or_insert(e);
                    }
                }
                self.stats.direct_pages += pending as u64;
                if let Some(error) = error {
                    return Err(error);
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore]
    #[cfg(windows)]
    fn bench_ple_raw_io() {
        let p = std::env::var("PLE_BENCH_FILE").expect("PLE_BENCH_FILE");
        for qd in [1usize, 16] {
            let us = super::windows_io::bench_raw(std::path::Path::new(&p), 200, qd).unwrap();
            println!("raw direct io: qd {:3}: {:8.1} us a round, {:6.1} us a page", qd, us, us / qd as f64);
        }
        // the same with the whole file mapped (as the engine has it), then with the mapping touched
        let g = crate::gguf::GgufFile::open(std::path::Path::new(&p)).unwrap();
        for qd in [1usize, 16] {
            let us = super::windows_io::bench_raw(std::path::Path::new(&p), 200, qd).unwrap();
            println!("mapped     io: qd {:3}: {:8.1} us a round, {:6.1} us a page", qd, us, us / qd as f64);
        }
        drop(g);
    }
    use super::*;

    #[test]
    fn target_hash_matches_reference_and_cuts_on_eos() {
        let hash = PleHash::new(
            248044,
            8,
            &[23703573157769, 20109073645365, 8052911324071],
            &[
                10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
            ],
            &[
                0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960,
                90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
            ],
            160003584,
        )
        .unwrap();
        assert_eq!(hash.history_len(), 2);
        assert_eq!(hash.head_count(), 16);
        let mut rows = [0; 16];
        hash.rows(987, &[77, 42], &mut rows).unwrap();
        assert_eq!(
            rows,
            [
                4126763, 18724251, 27017918, 35908690, 44945604, 54847740, 63665259, 73037178,
                85050581, 96875246, 102448490, 114339797, 120220532, 130113156, 144079977,
                156608817
            ]
        );
        hash.rows(987, &[42], &mut rows).unwrap();
        assert_eq!(
            rows,
            [
                4126763, 18724251, 27017918, 35908690, 44945604, 54847740, 63665259, 73037178,
                81383548, 92956882, 106363213, 113727656, 129132515, 134507702, 144733331,
                151711143
            ]
        );
        let padded = rows;
        hash.rows(987, &[248044, 42], &mut rows).unwrap();
        assert_eq!(rows, padded);
        hash.rows(987, &[77, 248044], &mut rows).unwrap();
        let cut = rows;
        hash.rows(987, &[], &mut rows).unwrap();
        assert_eq!(rows, cut);
        hash.rows(248044, &[77, 42], &mut rows).unwrap();
        assert_eq!(rows[0], 4515668);
        assert_eq!(rows[15], 158295956);
        hash.rows(i32::MAX, &[], &mut rows).unwrap();
        assert_eq!(rows[0], 2277431);
        assert_eq!(rows[15], 155218302);
    }

    #[test]
    fn metadata_rejects_bad_head_ranges_and_row_geometry() {
        assert!(PleHash::new(0, 1, &[1, 3], &[0], &[0], 1).is_err());
        assert!(PleHash::new(0, 1, &[1, 3], &[2], &[u64::MAX], 1).is_err());
        assert!(PleHash::new(0, 1, &[1, 3], &[2], &[0], 1).is_err());
        assert!(PleFormat::from_ggml_type(24).is_err());
        assert!(PleFormat::Iq4Nl.row_bytes(127).is_err());
        assert_eq!(PleFormat::Iq4Nl.row_bytes(128).unwrap(), 72);
    }

    #[test]
    fn quant_rows_use_ggml_halves_scales_and_high_bits() {
        let mut iq = [0xF0; 18];
        iq[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
        let mut out = [0.0; 32];
        PleFormat::Iq4Nl.decode(&iq, &mut out);
        assert_eq!(&out[..16], &[-63.5; 16]);
        assert_eq!(&out[16..], &[56.5; 16]);
        PleFormat::Q4_0.decode(&iq, &mut out);
        assert_eq!(&out[..16], &[-4.0; 16]);
        assert_eq!(&out[16..], &[3.5; 16]);

        let mut q5 = [0_u8; 24];
        q5[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q5[2..4].copy_from_slice(&0xbc00_u16.to_le_bytes());
        q5[4..8].copy_from_slice(&0x0002_0001_u32.to_le_bytes());
        q5[8] = 0x32;
        PleFormat::Q5_1.decode(&q5, &mut out);
        assert_eq!([out[0], out[1], out[16], out[17]], [17.0, -1.0, 2.0, 15.0]);

        assert_eq!(half(1).to_bits(), 0x3380_0000);
        assert_eq!(half(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(FP8_E4M3[0x7e], 448.0);
        assert!(FP8_E4M3[0x7f].is_nan());
    }

    #[cfg(windows)]
    #[test]
    fn windows_direct_gather_deduplicates_pages_and_handles_straddles_and_eof() {
        use std::fs::{self, File};
        use std::io::Write;
        use std::path::PathBuf;
        use std::time::{SystemTime, UNIX_EPOCH};

        struct Fixture(PathBuf);
        impl Drop for Fixture {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let fixture = Fixture(std::env::temp_dir().join(format!(
            "strata-qwen4-ple-{}-{nonce}.gguf",
            std::process::id()
        )));
        let offset = 4092;
        let mut file = File::create(&fixture.0).unwrap();
        file.write_all(&vec![0xff; offset]).unwrap();
        for row in 0..80_u8 {
            let mut block = [((row % 16) << 4) | 8; 18];
            block[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
            for _ in 0..4 {
                file.write_all(&block).unwrap();
            }
        }
        drop(file);

        let options = PleIoOptions {
            queue_depth: 2,
            cache_rows: 64,
        };
        assert_eq!(
            PleReader::open_with_options(
                &fixture.0,
                offset as u64,
                81,
                128,
                PleFormat::Iq4Nl,
                options
            )
            .err()
            .unwrap()
            .kind(),
            io::ErrorKind::UnexpectedEof
        );
        let mut reader = PleReader::open_with_options(
            &fixture.0,
            offset as u64,
            80,
            128,
            PleFormat::Iq4Nl,
            options,
        )
        .unwrap();

        let rows = [79, 0, 1, 0, 60];
        let mut out = [0.0; 5 * 128];
        reader.gather(&rows, &mut out).unwrap();
        for (&row, values) in rows.iter().zip(out.chunks_exact(128)) {
            for block in values.chunks_exact(32) {
                assert_eq!(&block[..16], &[1.0; 16]);
                assert_eq!(&block[16..], &[f32::from(IQ4_NL[row as usize % 16]); 16]);
            }
        }
        assert_eq!(reader.stats().direct_pages, 2);
        assert_eq!(reader.stats().tail_pages, 1);
        let expected = out;
        reader.gather(&rows, &mut out).unwrap();
        assert_eq!(out, expected);
        // Direct-mapped hashed cache: a repeat lookup hits only when its row
        // still owns its slot after the first gather filled rows in order.
        let mut owner = std::collections::HashMap::new();
        for &row in &rows {
            owner.insert(reader.cache_slot(row).unwrap(), row);
        }
        let hits = rows
            .iter()
            .filter(|&&row| owner[&reader.cache_slot(row).unwrap()] == row)
            .count() as u64;
        assert!(hits >= 3);
        assert_eq!(reader.stats().cache_hits, hits);
        // A row evicted by a slot collision is read from SSD again.
        assert!(reader.stats().direct_pages >= 2);
        assert!(reader.gather(&[80], &mut out[..128]).is_err());
    }
}
