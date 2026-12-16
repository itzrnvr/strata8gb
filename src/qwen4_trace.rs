//! Routing trace of the expert store (issue #81: what one more check position costs, and the store a simulation of it
//! starts from). With `QWEN4_TRACE=<file>` the engine appends one line a row, a layer and a pass to that file:
//! `<kind> <pos> <layer> <row> <the row's expert ids, best first> <a hit flag a id>`.
//! `kind` is `d` for the row of a decode step and `p` for the row of a prompt chunk. `pos` is the position of the
//! pass's first token (the window's, for a decode step); `row` is the index inside the pass (0 is the certain token of
//! a window). A flag is 1 when that expert was in the VRAM store when the layer looked the pair up, 0 when the row had
//! it computed elsewhere (on the CPU, or copied into VRAM). It is what the store answered that pair: a pass of more
//! than 2 rows looks its pairs up one by one and a miss takes a slot at once, so an expert an earlier row of the pass
//! brought in is a hit for a later one; a pass of at most 2 rows reads the store's table once for all its pairs.
//! `begin(prompt_len)` opens a generation (one run, one server request) before its prompt and `flush()` closes it. A
//! server's requests all append to the one file, so the log line of every `flush` says what that generation wrote.
//! Without the variable there is no file and one atomic load a pass. Pure std, so its unit tests run on any host.

use std::io::Write;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// What a line's row is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// the row of a decode step: a generated token (the certain token, or a draft)
    Decode,
    /// the row of a prompt chunk
    Prompt,
}

impl Kind {
    fn letter(self) -> char {
        match self {
            Kind::Decode => 'd',
            Kind::Prompt => 'p',
        }
    }
}

/// Pairs the hybrid path's fixed buffer holds. Its passes have at most 2 rows of 8 experts; a wider one, which this
/// model does not make, is left alone there.
pub const PAIRS_MAX: usize = 64;
/// Bytes buffered between two writes: about 1,000 lines. Small on purpose: an engine that is stopped (a hard kill on
/// Windows) loses what is buffered, so that is a few steps and not a run.
const BUF_BYTES: usize = 64 << 10;

pub struct RouteTrace {
    /// the file and what was written to it
    sink: Mutex<Sink>,
    path: String,
    /// a generation is open: `begin` was called and `flush` not yet
    open: AtomicBool,
    /// the prompt length of that generation: a pass that starts before the end of the prompt is a prompt chunk
    prompt_len: AtomicUsize,
    /// a write failed (disk full, file locked): nothing more is written, and it was said once
    dead: AtomicBool,
}

struct Sink {
    w: std::io::BufWriter<std::fs::File>,
    /// lines since the engine started
    all: u64,
    part: Progress,
}

/// What the generation in progress wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    /// lines of the generation, prompt rows and the rows of the decode steps
    pub lines: u64,
    /// the lines that are prompt rows
    pub prompt_rows: u64,
    /// prompt passes, at distinct positions
    pub chunks: usize,
    /// decode steps, at distinct positions; the first and the last one's position
    pub steps: usize,
    pub lo: usize,
    pub hi: usize,
    /// the pass being written; None before the first
    cur: Option<(Kind, usize)>,
}

impl Progress {
    fn new() -> Progress {
        Progress { lines: 0, prompt_rows: 0, chunks: 0, steps: 0, lo: usize::MAX, hi: 0, cur: None }
    }

    fn add(&mut self, kind: Kind, pos: usize, lines: u64) {
        self.lines += lines;
        // the layers of a pass come in a row: a new kind or position is a new pass
        if self.cur != Some((kind, pos)) {
            match kind {
                Kind::Prompt => self.chunks += 1,
                Kind::Decode => {
                    self.steps += 1;
                    self.lo = self.lo.min(pos);
                    self.hi = self.hi.max(pos);
                }
            }
            self.cur = Some((kind, pos));
        }
        if kind == Kind::Prompt {
            self.prompt_rows += lines;
        }
    }
}

static TRACE: OnceLock<Option<RouteTrace>> = OnceLock::new();

/// The trace when `QWEN4_TRACE` names a file: opened for append once, on the first call. None without the variable,
/// or when the file cannot be opened (said on stderr; the engine goes on).
pub fn get() -> Option<&'static RouteTrace> {
    TRACE.get_or_init(|| {
        let path = std::env::var("QWEN4_TRACE").ok().filter(|p| !p.is_empty())?;
        match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            Ok(f) => {
                eprintln!("[qwen4] routing trace: one line a row, a layer and a pass, appended to {}", path);
                Some(RouteTrace::new(f, path))
            }
            Err(e) => {
                eprintln!("[qwen4] QWEN4_TRACE {}: not opened, no trace ({})", path, e);
                None
            }
        }
    }).as_ref()
}

impl RouteTrace {
    fn new(file: std::fs::File, path: String) -> RouteTrace {
        RouteTrace {
            sink: Mutex::new(Sink { w: std::io::BufWriter::with_capacity(BUF_BYTES, file), all: 0, part: Progress::new() }),
            path,
            open: AtomicBool::new(false),
            prompt_len: AtomicUsize::new(0),
            dead: AtomicBool::new(false),
        }
    }

    /// A generation starts: its prompt is `prompt_len` tokens long. Call it before the prompt's first pass. A pass
    /// from here to `flush` that starts before the end of the prompt is a prompt chunk, any other a decode step.
    pub fn begin(&self, prompt_len: usize) {
        self.prompt_len.store(prompt_len, Ordering::Relaxed);
        self.open.store(true, Ordering::Relaxed);
        if let Ok(mut sink) = self.sink.lock() {
            sink.part = Progress::new();
        }
    }

    /// Whether a pass is traced: a generation is open and the trace still writes.
    pub fn traces(&self) -> bool {
        !self.dead.load(Ordering::Relaxed) && self.open.load(Ordering::Relaxed)
    }

    /// What the row of a pass at `pos` is: a prompt chunk's below the end of the prompt, a decode step's from there.
    pub fn kind(&self, pos: usize) -> Kind {
        if pos < self.prompt_len.load(Ordering::Relaxed) {
            Kind::Prompt
        } else {
            Kind::Decode
        }
    }

    /// The lines of one layer of a pass: `ids` holds `k` experts a row and `hit` the store's answer for each pair
    /// (it may be longer: a caller fills a fixed-size buffer).
    pub fn rows(&self, pos: usize, layer: usize, k: usize, ids: &[usize], hit: &[bool]) {
        debug_assert!(hit.len() >= ids.len(), "a hit flag a pair");
        if k == 0 || hit.len() < ids.len() || !self.traces() {
            return;
        }
        let hit = &hit[..ids.len()];
        let kind = self.kind(pos);
        let Ok(mut sink) = self.sink.lock() else { return };
        match put_rows(&mut sink.w, kind, pos, layer, k, ids, hit) {
            Ok(n) => {
                sink.all += n as u64;
                sink.part.add(kind, pos, n as u64);
            }
            Err(e) => {
                self.dead.store(true, Ordering::Relaxed);
                eprintln!("[qwen4] routing trace: stopped, a write to {} failed: {}", self.path, e);
            }
        }
    }

    /// What the generation in progress has written so far.
    #[cfg(test)]
    pub fn progress(&self) -> Progress {
        self.sink.lock().map(|sink| sink.part).unwrap_or_else(|p| p.into_inner().part)
    }

    /// Write out what is buffered and close the generation: the end of a run, and of every server request. The log
    /// line says what it wrote: the positions of a server's next request start over, so this tells them apart.
    pub fn flush(&self) {
        self.open.store(false, Ordering::Relaxed);
        let (all, part) = match self.sink.lock() {
            Ok(mut sink) => {
                if let Err(e) = sink.w.flush() {
                    self.dead.store(true, Ordering::Relaxed);
                    eprintln!("[qwen4] routing trace: stopped, the flush to {} failed: {}", self.path, e);
                }
                (sink.all, sink.part)
            }
            Err(p) => {
                let sink = p.into_inner();
                (sink.all, sink.part)
            }
        };
        let range = if part.steps > 0 { format!("s {}..{}", part.lo, part.hi) } else { "no step".to_string() };
        eprintln!(
            "[qwen4] routing trace: {} prompt chunk(s), {} prompt row(s); {} decode step(s) ({}); {} line(s); {} in all; appended to {}",
            part.chunks, part.prompt_rows, part.steps, range, part.lines, all, self.path
        );
    }
}

/// One line a row of the pass, in row order; the number of lines written.
fn put_rows(out: &mut impl Write, kind: Kind, pos: usize, layer: usize, k: usize, ids: &[usize], hit: &[bool]) -> std::io::Result<usize> {
    let mut lines = 0usize;
    for (row, (e, h)) in ids.chunks_exact(k).zip(hit.chunks_exact(k)).enumerate() {
        put_line(out, kind, pos, layer, row, e, h)?;
        lines += 1;
    }
    Ok(lines)
}

/// `<kind> <pos> <layer> <row>`, the row's expert ids in rank order, then a hit flag for each of them.
fn put_line(out: &mut impl Write, kind: Kind, pos: usize, layer: usize, row: usize, ids: &[usize], hit: &[bool]) -> std::io::Result<()> {
    write!(out, "{} {} {} {}", kind.letter(), pos, layer, row)?;
    for &e in ids {
        write!(out, " {}", e)?;
    }
    for &h in hit {
        write!(out, " {}", h as u8)?;
    }
    out.write_all(b"\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The test's file, removed when the test ends, also when an assertion fails.
    struct Tmp(std::path::PathBuf);

    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The line as written, its line end included.
    fn line(kind: Kind, pos: usize, layer: usize, row: usize, ids: &[usize], hit: &[bool]) -> String {
        let mut out = Vec::new();
        put_line(&mut out, kind, pos, layer, row, ids, hit).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn a_line_is_kind_step_layer_row_then_the_ids_then_their_flags() {
        // the decode line of the brief: kind, step, layer, row, the 8 ids, then their 8 hit flags; the end is LF
        let ids = [812, 7, 4501, 33, 900, 12, 77, 5];
        let hit = [true, false, true, true, false, true, true, true];
        assert_eq!(line(Kind::Decode, 12, 19, 0, &ids, &hit), "d 12 19 0 812 7 4501 33 900 12 77 5 1 0 1 1 0 1 1 1\n");
        // a prompt row: the first letter is the only difference; the step is the chunk's first position
        assert_eq!(line(Kind::Prompt, 512, 19, 7, &ids, &hit), "p 512 19 7 812 7 4501 33 900 12 77 5 1 0 1 1 0 1 1 1\n");
        // the ids stay in rank order, and each flag sits at the place of the id it belongs to
        assert_eq!(line(Kind::Decode, 3, 0, 5, &[250, 0, 1], &[false, true, false]), "d 3 0 5 250 0 1 0 1 0\n");
    }

    #[test]
    fn a_pass_is_one_line_a_row_in_row_order() {
        // 3 rows that route to 2 experts each
        let ids = [10, 11, 20, 21, 30, 31];
        let hit = [true, true, false, true, false, false];
        let mut out = Vec::new();
        assert_eq!(put_rows(&mut out, Kind::Decode, 4096, 7, 2, &ids, &hit).unwrap(), 3);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "d 4096 7 0 10 11 1 1\nd 4096 7 1 20 21 0 1\nd 4096 7 2 30 31 0 0\n"
        );
        // no row, no line
        assert_eq!(put_rows(&mut Vec::new(), Kind::Prompt, 0, 7, 8, &[], &[]).unwrap(), 0);
    }

    #[test]
    fn a_generation_runs_from_its_prompt_to_its_last_step_and_names_each_row() {
        let path = std::env::temp_dir().join(format!("qwen4_trace_{}.log", std::process::id()));
        let tmp = Tmp(path.clone());
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap();
        let tr = RouteTrace::new(file, path.display().to_string());
        assert!(!tr.traces(), "nothing is traced before a generation opens");
        tr.begin(4096);
        assert!(tr.traces());
        let (ids, hit) = ([10, 11, 20, 21], [true, false, true, true, false, false, false, false]);
        // a hit buffer longer than the pass is read up to its pairs
        tr.rows(0, 3, 2, &ids, &hit);
        tr.rows(4095, 3, 2, &ids, &hit);
        tr.rows(4096, 3, 2, &ids, &hit);
        tr.rows(4096, 4, 2, &ids, &hit); // another layer of the same step
        tr.rows(4100, 3, 2, &ids, &hit);
        assert_eq!(
            tr.progress(),
            Progress { lines: 10, prompt_rows: 4, chunks: 2, steps: 2, lo: 4096, hi: 4100, cur: Some((Kind::Decode, 4100)) },
            "a pass is known by its kind and position; a layer of the same pass adds no pass"
        );
        assert!(std::fs::read_to_string(&path).unwrap_or_default().is_empty(), "the lines wait in the buffer");
        tr.flush();
        assert!(!tr.traces(), "flush closes the generation");
        let text = std::fs::read_to_string(&path).unwrap();
        // the next generation (a server request) counts from zero and opens with its own prompt length
        tr.begin(300);
        assert_eq!(tr.progress(), Progress::new());
        assert!(tr.traces());
        drop(tr);
        drop(tmp);
        assert_eq!(
            text,
            "p 0 3 0 10 11 1 0\np 0 3 1 20 21 1 1\np 4095 3 0 10 11 1 0\np 4095 3 1 20 21 1 1\n\
             d 4096 3 0 10 11 1 0\nd 4096 3 1 20 21 1 1\nd 4096 4 0 10 11 1 0\nd 4096 4 1 20 21 1 1\n\
             d 4100 3 0 10 11 1 0\nd 4100 3 1 20 21 1 1\n"
        );
    }
}
