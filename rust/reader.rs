//! Reads gzip files and files inside zip archives, decompressing ahead on another thread.

use crate::join;
use crc32fast::Hasher;
use flate2::bufread::{DeflateDecoder, MultiGzDecoder};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::Mutex;
use std::thread::{self, JoinHandle};

const CHUNK: usize = 1 << 20;
/// How many chunks to decompress ahead
const AHEAD: usize = 32;

/// How much of the file to read at once
const BUFFER: usize = 1 << 18;

const DEFLATED: u16 = 8;

create_exception!(_rust, BadData, PyValueError, "Says what is wrong.");

/// A file object, but only with what is needed to read from start to end.
#[pyclass(frozen)]
pub struct Reader(Mutex<State>);

struct State {
    /// The chunks, and an empty one at the end. None once closed.
    chunks: Option<Receiver<io::Result<Vec<u8>>>>,
    worker: Option<JoinHandle<()>>,
    /// The chunk that is being read, and how much of it has been
    current: Vec<u8>,
    used: usize,
    ended: bool,
}

impl State {
    /// Take up to `size` bytes, as chunks with the range to use.
    fn take(&mut self, size: usize) -> io::Result<Vec<(Vec<u8>, usize, usize)>> {
        let chunks = self.chunks.as_ref();
        let chunks = chunks.ok_or_else(|| io::Error::other("the file is closed"))?;
        let mut taken = Vec::new();
        let mut left = size;
        while left > 0 {
            let available = self.current.len() - self.used;
            if available > left {
                let part = self.current[self.used..self.used + left].to_vec();
                self.used += left;
                taken.push((part, 0, left));
                break;
            }
            if available > 0 {
                let chunk = std::mem::take(&mut self.current);
                taken.push((chunk, self.used, self.used + available));
                self.used = 0;
                left -= available;
            }
            if self.ended {
                break;
            }
            // Fails if an earlier call has had an error, which must not look like the end
            let next = chunks.recv();
            self.current = next.map_err(|_| io::Error::other("an earlier read failed"))??;
            self.used = 0;
            self.ended = self.current.is_empty();
        }
        Ok(taken)
    }

    /// Stop decompressing, and wait until the archive is closed.
    fn close(&mut self) {
        self.chunks = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for State {
    fn drop(&mut self) {
        self.close();
    }
}

fn corrupt(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

/// Move to the data, which comes after a header of variable length.
fn skip_header(file: &mut File, offset: u64) -> io::Result<()> {
    let mut header = [0; 30];
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut header)?;
    if !header.starts_with(b"PK\x03\x04") {
        return Err(corrupt("bad local header"));
    }
    let length = |i| i64::from(u16::from_le_bytes([header[i], header[i + 1]]));
    file.seek(SeekFrom::Current(length(26) + length(28)))?;
    Ok(())
}

/// Pass on the chunks until `send` returns false. `expected` is the size and CRC-32, for
/// data that does not have them at the end.
fn decompress(
    mut data: impl Read,
    expected: Option<(u64, u32)>,
    send: impl Fn(Vec<u8>) -> bool,
) -> io::Result<()> {
    let mut hasher = Hasher::new();
    let mut total = 0;
    loop {
        let mut chunk = Vec::with_capacity(CHUNK);
        data.by_ref().take(CHUNK as u64).read_to_end(&mut chunk)?;
        if expected.is_some() {
            hasher.update(&chunk);
        }
        total += chunk.len() as u64;
        let ended = chunk.is_empty();
        if let Some((size, crc)) = expected {
            if total > size || (ended && total < size) {
                return Err(corrupt("wrong size"));
            }
            if ended && hasher.clone().finalize() != crc {
                return Err(corrupt("bad CRC-32"));
            }
        }
        if !send(chunk) || ended {
            return Ok(());
        }
    }
}

type Send<'a> = &'a dyn Fn(Vec<u8>) -> bool;

/// Start a thread that runs `work`, which passes the chunks to its argument.
fn start(work: impl FnOnce(Send) -> io::Result<()> + std::marker::Send + 'static) -> Reader {
    let (sender, chunks) = sync_channel(AHEAD);
    let worker = thread::spawn(move || {
        if let Err(e) = work(&|chunk| sender.send(Ok(chunk)).is_ok()) {
            let _ = sender.send(Err(e));
        }
    });
    Reader(Mutex::new(State {
        chunks: Some(chunks),
        worker: Some(worker),
        current: Vec::new(),
        used: 0,
        ended: false,
    }))
}

#[pymethods]
impl Reader {
    /// Open a gzip file, which may have several members.
    #[staticmethod]
    fn gzip(path: PathBuf) -> PyResult<Self> {
        let data = BufReader::with_capacity(BUFFER, File::open(path)?);
        Ok(start(move |send| {
            decompress(MultiGzDecoder::new(data), None, send)
        }))
    }

    /// Open a file inside a zip archive. The arguments are those in the directory of the
    /// archive. `method` has to be 0 (stored) or 8 (deflated).
    #[staticmethod]
    fn zip(
        path: PathBuf,
        offset: u64,
        method: u16,
        compressed_size: u64,
        size: u64,
        crc: u32,
    ) -> PyResult<Self> {
        let mut file = File::open(path)?;
        Ok(start(move |send| {
            skip_header(&mut file, offset)?;
            let data = BufReader::with_capacity(BUFFER, file.take(compressed_size));
            let expected = Some((size, crc));
            if method == DEFLATED {
                decompress(DeflateDecoder::new(data), expected, send)
            } else {
                decompress(data, expected, send)
            }
        }))
    }

    /// Return `size` bytes, or less at the end of the file.
    #[pyo3(signature = (size=-1, /))]
    fn read<'py>(&self, py: Python<'py>, size: i64) -> PyResult<Bound<'py, PyBytes>> {
        let size = usize::try_from(size).unwrap_or(usize::MAX);
        let taken = py
            .detach(|| self.0.lock().unwrap().take(size))
            .map_err(|e| {
                BadData::new_err(match e.kind() {
                    io::ErrorKind::UnexpectedEof => "truncated".to_owned(),
                    _ => e.to_string(),
                })
            })?;
        let parts: Vec<&[u8]> = taken.iter().map(|(chunk, a, b)| &chunk[*a..*b]).collect();
        join(py, &parts)
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| self.0.lock().unwrap().close());
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, pyo3::types::PyTuple>) {
        self.close(py);
    }
}
