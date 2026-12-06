//! The cache of NVRTC's output (compiled PTX): which folder holds it and how the file of a source is found.
//! Nothing here reads the environment or touches CUDA: the callers pass the folders in, so the choice is unit-tested
//! on any OS (issue #81: the temp folder was emptied on the PC on 6 Dec, and every start compiled for about 62 s again).

use std::fs;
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

/// A cached PTX is whole when it ends in a NUL and is longer than 16 bytes (the engine's first check): a file cut
/// short is compiled again instead of loaded.
pub fn whole(bytes: &[u8]) -> bool {
    bytes.len() > 16 && bytes.last() == Some(&0)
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
    /// the old file could not be copied into the cache folder: the caller is told, and a run goes on with the bytes
    pub write_err: Option<String>,
}

/// The cached PTX of a key: from `path`, else from `old` (None: there is no old folder) or nothing (it must be
/// compiled). A file of the old folder is copied to `path`, so the old folder is not needed again.
pub fn load(path: &Path, old: Option<&Path>) -> Option<Found> {
    if let Some(bytes) = read(path) {
        return Some(Found { bytes, from_old: false, write_err: None });
    }
    let bytes = read(old?)?;
    let write_err = fs::write(path, &bytes).err().map(|e| e.to_string());
    Some(Found { bytes, from_old: true, write_err })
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
}
