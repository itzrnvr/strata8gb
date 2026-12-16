//! The cache of NVRTC's output (compiled PTX): which folder holds it and how the file of a source is found.
//! Nothing here reads the environment or touches CUDA: the callers pass the folders in, so the choice is unit-tested
//! on any OS (issue #81: the temp folder was emptied on the PC on 6 Dec, and every start compiled for about 62 s again).

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const DIR_NAME: &str = "strata8gb_ptx_cache";
const FNV_BASIS: u64 = 0xcbf29ce484222325;

/// FNV-1a over `s`, continued from `h`.
pub fn fnv1a(h: u64, s: &str) -> u64 {
    let mut h = h;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// The key of a (source, arch): FNV-1a over the source, then over the arch, as the engine always did, so a file
/// cached before 7 Dec 2026 is still found.
pub fn key(src: &str, arch: &str) -> u64 {
    fnv1a(fnv1a(FNV_BASIS, src), arch)
}

/// The file name of a key, as it always was.
pub fn file_name(name: &str, arch: &str, key: u64) -> String {
    format!("{}_{}_{:016x}.ptx", name, arch, key)
}

/// The cache folder: under %LOCALAPPDATA% when it has a value (nothing cleans that folder), else where it always
/// was, under the temp folder.
pub fn cache_dir(local_app_data: Option<&str>, temp: &Path) -> PathBuf {
    match local_app_data.map(str::trim).filter(|s| !s.is_empty()) {
        Some(l) => PathBuf::from(l).join(DIR_NAME),
        None => temp.join(DIR_NAME),
    }
}

/// The folder before the move, when it is another one than `dir`: its file for a key is read, never written.
pub fn old_dir(dir: &Path, temp: &Path) -> Option<PathBuf> {
    let old = temp.join(DIR_NAME);
    (old != dir).then_some(old)
}

/// A cached PTX is whole when it ends in a NUL, is longer than 16 bytes, and holds no other NUL: NVRTC's PTX is
/// text that ends in a NUL (`nvrtcGetPTXSize` counts it). A file cut short is compiled again instead of loaded,
/// and so is one whose tail a crash zeroed during the write, which ends in NULs too: the old rule took that for a
/// whole file, the driver refused it, and every later start failed the same way.
pub fn whole(bytes: &[u8]) -> bool {
    bytes.len() > 16 && bytes.last() == Some(&0) && !bytes[..bytes.len() - 1].contains(&0)
}

/// A cache file is written whole or not at all: into a temporary file next to the target (its name, the process
/// id, `.tmp`), then renamed onto it. An engine that reads the file while another writes it gets the old file or the
/// new one, never half of one. When the rename fails the temporary file is removed and the error is returned.
pub fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = tmp_path(path);
    let done = fs::write(&tmp, bytes).and_then(|()| fs::rename(&tmp, path));
    if done.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    done
}

/// The temporary file `write_whole` writes first: next to the target, named after it and after this process, so
/// two engines that write the same cache file at once do not share one.
fn tmp_path(path: &Path) -> PathBuf {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!("{}.{}.tmp", name, std::process::id()))
}

/// --warm-ptx's check of one source: the line to print when the cache file reads back as the PTX the compile
/// returned, else an error that names the source. The line is made here and nowhere else, so it prints only after
/// the read-back: what is not in the file after the switch is a failure, not a warm cache.
pub fn warm_check(
    name: &str,
    arch: &str,
    seconds: f32,
    path: &Path,
    read_back: Option<&[u8]>,
    ptx: &[u8],
    write_err: Option<&str>,
) -> Result<String, String> {
    if read_back == Some(ptx) {
        return Ok(warm_line(name, arch, ptx.len(), seconds, path));
    }
    let why = match (write_err, read_back) {
        (Some(e), _) => e.to_string(),
        (None, Some(b)) => format!("it reads back as {} bytes that are not the {} of the PTX", b.len(), ptx.len()),
        (None, None) => "no whole file is there to read".to_string(),
    };
    Err(format!("the PTX of {} is not in the cache file {}: {}", name, path.display(), why))
}

/// The PTX of a cache file, when the file exists and is whole.
pub fn read(path: &Path) -> Option<Vec<u8>> {
    let bytes = fs::read(path).ok()?;
    whole(&bytes).then_some(bytes)
}

/// A PTX that `load` found.
pub struct Found {
    pub bytes: Vec<u8>,
    /// read in the old folder (under the temp folder), the place before 7 Dec 2026
    pub from_old: bool,
    /// the old file could not be copied into the cache folder: a run goes on with the bytes, --warm-ptx fails on it
    pub write_err: Option<String>,
}

/// The cached PTX of a key: from `path`, else from `old` (None: there is no old folder) or nothing (it must be
/// compiled). A file of the old folder is copied to `path`, so the old folder is not needed again.
pub fn load(path: &Path, old: Option<&Path>) -> Option<Found> {
    if let Some(bytes) = read(path) {
        return Some(Found { bytes, from_old: false, write_err: None });
    }
    let bytes = read(old?)?;
    let write_err = write_whole(path, &bytes).err().map(|e| e.to_string());
    Some(Found { bytes, from_old: true, write_err })
}

/// The files of a source folder that ask the CUDA API for a compiled PTX (a call of `compile_or_load_ptx` on the
/// API value), and how many times each. `warm_ptx` in main.rs holds every ask: its unit test pins this count, so an
/// ask that appears is not missed.
#[cfg(test)]
pub fn compile_asks(src_dir: &Path) -> io::Result<BTreeMap<String, usize>> {
    let mut asks = BTreeMap::new();
    for entry in fs::read_dir(src_dir)? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "rs") {
            let text = fs::read_to_string(&path).map_err(|e| io::Error::new(e.kind(), format!("{}: {}", path.display(), e)))?;
            let n = text.lines().filter(|l| asks_ptx(l)).count();
            if n > 0 {
                asks.insert(path.file_name().unwrap_or_default().to_string_lossy().into_owned(), n);
            }
        }
    }
    Ok(asks)
}

/// The line calls the PTX compile through the API value.
#[cfg(test)]
fn asks_ptx(line: &str) -> bool {
    const CALL: &str = "compile_or_load_ptx(";
    line.match_indices(CALL).any(|(i, _)| i > 0 && line.as_bytes()[i - 1] == b'.')
}

/// The line of `--warm-ptx` for one source: five fields, then the path.
pub fn warm_line(name: &str, arch: &str, bytes: usize, seconds: f32, path: &Path) -> String {
    format!("[strata8gb] ptx: {} {} {} {:.1} {}", name, arch, bytes, seconds, path.display())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOCAL: &str = r"C:\Users\babys\AppData\Local";
    const TEMP: &str = r"C:\Users\babys\AppData\Local\Temp\";
    // a few lines and a NUL: whole
    const PTX: &[u8] = b"// version 7.0\n.target sm_86\n.visible .entry k() {\n ret;\n}\0";

    /// An empty folder of this run (the tests run in parallel: one a test)
    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("strata8gb_ptx_cache_test_{}_{}", std::process::id(), tag));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn the_key_is_fnv1a_of_the_source_then_the_arch() {
        // the vectors of the FNV reference, and the order of the two: a file cached before 7 Dec 2026 is still found
        assert_eq!(fnv1a(FNV_BASIS, ""), 0xcbf29ce484222325);
        assert_eq!(fnv1a(FNV_BASIS, "a"), 0xaf63dc4c8601ec8c);
        assert_eq!(fnv1a(FNV_BASIS, "foobar"), 0x85944171f73967e8);
        assert_eq!(key("", ""), FNV_BASIS);
        assert_eq!(key("foo", "bar"), fnv1a(FNV_BASIS, "foobar"));
        assert_eq!(key("a", "compute_86"), fnv1a(fnv1a(FNV_BASIS, "a"), "compute_86"));
    }

    #[test]
    fn the_file_name_is_as_it_always_was() {
        assert_eq!(file_name("strata8gb_all", "compute_86", 0x0123456789abcdef), "strata8gb_all_compute_86_0123456789abcdef.ptx");
        assert_eq!(file_name("qwen4_resident", "compute_86", 1), "qwen4_resident_compute_86_0000000000000001.ptx");
    }

    #[test]
    fn a_set_local_app_data_names_the_cache_folder() {
        // the temp folder was emptied on the PC on 6 Dec and every start compiled again: a folder nothing cleans
        assert_eq!(cache_dir(Some(LOCAL), Path::new(TEMP)), PathBuf::from(LOCAL).join(DIR_NAME));
        assert_eq!(cache_dir(Some(" C:\\L "), Path::new(TEMP)), PathBuf::from(r"C:\L").join(DIR_NAME), "as an environment may hold it: padded");
    }

    #[test]
    fn without_local_app_data_it_stays_in_the_temp_folder() {
        assert_eq!(cache_dir(None, Path::new(TEMP)), Path::new(TEMP).join(DIR_NAME));
        assert_eq!(cache_dir(Some(""), Path::new(TEMP)), Path::new(TEMP).join(DIR_NAME), "an empty value names no folder");
        assert_eq!(cache_dir(Some("  "), Path::new(TEMP)), Path::new(TEMP).join(DIR_NAME));
    }

    #[test]
    fn the_old_folder_is_the_temp_one_unless_it_is_the_cache_folder() {
        let temp = Path::new("/tmp/u/");
        assert_eq!(old_dir(&cache_dir(Some("/l"), temp), temp), Some(temp.join(DIR_NAME)));
        // no %LOCALAPPDATA%: the cache did not move, and there is no second place to look in
        assert_eq!(old_dir(&cache_dir(None, temp), temp), None);
    }

    #[test]
    fn a_whole_ptx_is_longer_than_sixteen_bytes_and_ends_in_a_nul() {
        assert!(whole(PTX));
        assert!(!whole(&PTX[..PTX.len() - 1]), "cut before its end");
        assert!(!whole(b""));
        assert!(!whole(&[0u8; 16]), "16 bytes, the last a NUL");
        let mut v = vec![b'x'; 16];
        assert!(!whole(&v), "16 bytes without a NUL");
        v.push(0);
        assert!(whole(&v), "16 bytes and their NUL");
    }

    #[test]
    fn a_zeroed_tail_is_not_whole() {
        // the text of a kernel and four zero bytes: what a crash leaves when the size was taken and the data not
        let mut v = PTX[..PTX.len() - 1].to_vec();
        v.extend_from_slice(&[0; 4]);
        assert!(!whole(&v), "the kernel text and four zero bytes");
        assert!(!whole(&[0u8; 17]), "zeros only, 17 bytes");
        // a second NUL before the last one, however many there are, and one in the middle of the text
        for n in 2..=8 {
            let mut v = PTX[..PTX.len() - 1].to_vec();
            v.extend(std::iter::repeat(0).take(n));
            assert!(!whole(&v), "{} zeros after the text", n);
        }
        let mut v = PTX.to_vec();
        v.insert(PTX.len() / 2, 0);
        assert!(!whole(&v), "a NUL in the text");
        // the length is a condition still: 16 bytes, the last a NUL and no other
        let mut short = vec![b'x'; 15];
        short.push(0);
        assert!(!whole(&short), "16 bytes, the last a NUL, no other");
        // and such a file is no cache
        let d = scratch("zeroed");
        let p = d.join("a.ptx");
        let mut zeroed = PTX.to_vec();
        zeroed.extend_from_slice(&[0; 64]);
        fs::write(&p, &zeroed).unwrap();
        assert_eq!(read(&p), None, "a file with a zeroed tail");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_missing_or_cut_file_is_no_cache() {
        let d = scratch("read");
        let p = d.join("a.ptx");
        assert_eq!(read(&p), None, "no file");
        fs::write(&p, &PTX[..PTX.len() - 1]).unwrap();
        assert_eq!(read(&p), None, "a file cut short");
        fs::write(&p, PTX).unwrap();
        assert_eq!(read(&p).as_deref(), Some(PTX));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn load_takes_the_cache_file_and_asks_nothing_else() {
        let d = scratch("new");
        let (new, old) = (d.join("new").join("a.ptx"), d.join("old").join("a.ptx"));
        fs::create_dir_all(new.parent().unwrap()).unwrap();
        assert!(load(&new, Some(&old)).is_none(), "no file anywhere: compile");
        assert!(load(&new, None).is_none());
        fs::write(&new, PTX).unwrap();
        let f = load(&new, Some(&old)).unwrap();
        assert_eq!((f.bytes.as_slice(), f.from_old, f.write_err.as_deref()), (PTX, false, None));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn load_falls_back_to_the_old_folder_and_copies_the_file() {
        let d = scratch("fallback");
        let (new, old) = (d.join("new").join("a.ptx"), d.join("old").join("a.ptx"));
        for p in [new.parent().unwrap(), old.parent().unwrap()] {
            fs::create_dir_all(p).unwrap();
        }
        fs::write(&old, PTX).unwrap();
        let f = load(&new, Some(&old)).unwrap();
        assert!(f.from_old && f.write_err.is_none());
        assert_eq!(f.bytes, PTX);
        // copied, and the old file is left as it is: the old folder is not needed again
        assert_eq!(read(&new).as_deref(), Some(PTX));
        assert_eq!(fs::read(&old).unwrap(), PTX);
        let f = load(&new, Some(&old)).unwrap();
        assert!(!f.from_old, "the next ask finds it in the cache folder");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn load_takes_no_cut_file_from_the_old_folder_either() {
        let d = scratch("cut");
        let (new, old) = (d.join("new").join("a.ptx"), d.join("old").join("a.ptx"));
        for p in [new.parent().unwrap(), old.parent().unwrap()] {
            fs::create_dir_all(p).unwrap();
        }
        fs::write(&old, &PTX[..PTX.len() - 1]).unwrap();
        assert!(load(&new, Some(&old)).is_none(), "cut in the old folder: compile");
        assert!(load(&old, None).is_none(), "cut in the cache folder: compile");
        // cut short in the cache folder, whole in the old one: the whole file takes its place
        fs::write(&old, PTX).unwrap();
        fs::write(&new, &PTX[..PTX.len() - 1]).unwrap();
        let f = load(&new, Some(&old)).unwrap();
        assert!(f.from_old && f.write_err.is_none() && f.bytes == PTX);
        assert_eq!(read(&new).as_deref(), Some(PTX));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn load_answers_from_the_old_folder_when_the_copy_fails() {
        let d = scratch("nocopy");
        // the cache "folder" is a file: nothing can be written below it
        let new = d.join("blocker").join("a.ptx");
        let old = d.join("old").join("a.ptx");
        fs::write(new.parent().unwrap(), b"not a folder").unwrap();
        fs::create_dir_all(old.parent().unwrap()).unwrap();
        fs::write(&old, PTX).unwrap();
        let f = load(&new, Some(&old)).unwrap();
        assert!(f.from_old && f.bytes == PTX, "a run goes on with what the old folder has");
        assert!(f.write_err.is_some(), "and it is said: the file is not in the cache folder");
        let _ = fs::remove_dir_all(&d);
    }

    /// The names a folder holds, in order.
    fn held(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        names
    }

    #[test]
    fn a_cache_file_is_written_whole_and_no_temporary_file_stays() {
        let d = scratch("whole");
        let p = d.join("a.ptx");
        write_whole(&p, PTX).unwrap();
        assert_eq!(held(&d), ["a.ptx"], "the final file, and nothing next to it");
        assert_eq!(read(&p).as_deref(), Some(PTX));
        // over a file that is there (one that was cut short): the new bytes, and still the one file
        let mut longer = PTX[..PTX.len() - 1].to_vec();
        longer.extend_from_slice(b"// more\n\0");
        write_whole(&p, &longer).unwrap();
        assert_eq!(held(&d), ["a.ptx"]);
        assert_eq!(read(&p).as_deref(), Some(longer.as_slice()));
        // a rename that fails (the target is a folder): its error, and the temporary file is removed
        let sub = d.join("sub");
        fs::create_dir_all(&sub).unwrap();
        assert!(write_whole(&sub, PTX).is_err());
        assert_eq!(held(&d), ["a.ptx", "sub"]);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn the_temporary_file_is_next_to_the_target_and_named_after_it_and_this_process() {
        // a different name for each engine: two that write one cache file at once do not share a temporary one.
        // A path with real folders, so "next to" is asked on any system.
        let p = Path::new("/c/strata8gb_ptx_cache/a.ptx");
        let tmp = tmp_path(p);
        assert_eq!(tmp.parent(), p.parent(), "in the folder of the target");
        assert_eq!(tmp.file_name().unwrap().to_string_lossy(), format!("a.ptx.{}.tmp", std::process::id()));
        assert_ne!(tmp, p, "never the target itself");
    }

    #[cfg(unix)]
    #[test]
    fn the_new_file_takes_the_name_and_a_reader_of_the_old_one_keeps_it() {
        use std::io::{Read, Seek, SeekFrom};
        // the file system's side of the promise above: a reader that opened the old file reads it to the end while
        // the name already gives the new one. An in-place write fails this (the reader gets the new bytes). Run on
        // a Unix only: it was written where it could be run, and not on the PC's Windows.
        let d = scratch("reader");
        let p = d.join("a.ptx");
        write_whole(&p, PTX).unwrap();
        let mut reader = fs::File::open(&p).unwrap();
        let mut longer = PTX[..PTX.len() - 1].to_vec();
        longer.extend_from_slice(b"// more\n\0");
        write_whole(&p, &longer).unwrap();
        assert_eq!(read(&p).as_deref(), Some(longer.as_slice()), "the name holds the new file");
        let mut got = Vec::new();
        reader.seek(SeekFrom::Start(0)).unwrap();
        reader.read_to_end(&mut got).unwrap();
        assert_eq!(got, PTX, "the reader of the old file still has it, whole");
        // the copy out of the old folder goes the same way: the reader of a cut file keeps it, the name gets the whole one
        let (new, old) = (d.join("new").join("a.ptx"), d.join("old").join("a.ptx"));
        for dir in [new.parent().unwrap(), old.parent().unwrap()] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(&new, &PTX[..PTX.len() - 1]).unwrap();
        let mut reader = fs::File::open(&new).unwrap();
        fs::write(&old, PTX).unwrap();
        assert!(load(&new, Some(&old)).unwrap().write_err.is_none());
        assert_eq!(read(&new).as_deref(), Some(PTX), "the name holds the whole file");
        let mut got = Vec::new();
        reader.seek(SeekFrom::Start(0)).unwrap();
        reader.read_to_end(&mut got).unwrap();
        assert_eq!(got, &PTX[..PTX.len() - 1], "the reader of the cut file still has it, as it was");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn the_warm_lists_every_ask_for_a_ptx() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let asks = compile_asks(&src).unwrap_or_else(|e| panic!("{}: {}", src.display(), e));
        // main.rs: CudaKernels::compile (strata8gb_all) and the loop of warm_ptx; qwen4.rs: Model::enable_resident
        // (qwen4_resident)
        let want: BTreeMap<String, usize> = [("main.rs".to_string(), 2), ("qwen4.rs".to_string(), 1)].into_iter().collect();
        assert_eq!(asks, want, "a PTX compile call was added, moved or removed: list its source in warm_ptx (main.rs), then this count");
    }

    #[test]
    fn the_line_of_the_warm_is_name_arch_bytes_seconds_path() {
        // a cache hit (about 0.0 s) and a compile, as the manager's scripts read them
        let hit = Path::new(r"C:\L\strata8gb_ptx_cache\qwen4_resident_compute_86_d93fdb08b29024eb.ptx");
        assert_eq!(
            warm_line("qwen4_resident", "compute_86", 5_304_212, 0.0004, hit),
            r"[strata8gb] ptx: qwen4_resident compute_86 5304212 0.0 C:\L\strata8gb_ptx_cache\qwen4_resident_compute_86_d93fdb08b29024eb.ptx"
        );
        let compiled = warm_line("strata8gb_all", "compute_86", 5_304_212, 15.26, Path::new("/c/a b.ptx"));
        assert_eq!(compiled, "[strata8gb] ptx: strata8gb_all compute_86 5304212 15.3 /c/a b.ptx");
        // five fields before the path, and the path whole, spaces or not
        let (head, tail) = compiled.split_once("/c/").unwrap();
        assert_eq!(head, "[strata8gb] ptx: strata8gb_all compute_86 5304212 15.3 ");
        assert_eq!(tail, "a b.ptx");
    }

    #[test]
    fn a_line_of_the_warm_comes_only_from_a_read_back_that_matches() {
        let path = Path::new(r"C:\L\strata8gb_ptx_cache\a.ptx");
        // an equal read-back: the line, as the manager's scripts read it
        let line = warm_check("qwen4_resident", "compute_86", 0.0004, path, Some(PTX), PTX, None).unwrap();
        assert_eq!(line, warm_line("qwen4_resident", "compute_86", PTX.len(), 0.0004, path));
        // a read-back that differs, or is short: an error that names the source, its file and what was read
        let mut other = PTX.to_vec();
        other[PTX.len() / 2] = b'*';
        for read_back in [other.as_slice(), &PTX[..PTX.len() - 1]] {
            let e = warm_check("qwen4_resident", "compute_86", 15.26, path, Some(read_back), PTX, None).unwrap_err();
            assert_eq!(
                e,
                format!(
                    "the PTX of qwen4_resident is not in the cache file {}: it reads back as {} bytes that are not the {} of the PTX",
                    path.display(),
                    read_back.len(),
                    PTX.len()
                )
            );
        }
        // no whole file: the write error is said; without one, that nothing whole reads back
        let e = warm_check("strata8gb_all", "compute_86", 15.26, path, None, PTX, Some("Access is denied. (os error 5)")).unwrap_err();
        assert!(
            e == "the PTX of strata8gb_all is not in the cache file C:\\L\\strata8gb_ptx_cache\\a.ptx: Access is denied. (os error 5)",
            "{}",
            e
        );
        let e = warm_check("strata8gb_all", "compute_86", 15.26, path, None, PTX, None).unwrap_err();
        assert!(e.contains("strata8gb_all") && e.ends_with(": no whole file is there to read"), "{}", e);
        // with a write error said, a read-back that differs is an error still, never a line
        let e = warm_check("strata8gb_all", "compute_86", 15.26, path, Some(other.as_slice()), PTX, Some("not written")).unwrap_err();
        assert!(e.ends_with(": not written"), "{}", e);
    }
}
