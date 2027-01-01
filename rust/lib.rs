//! Converts text to and from UTF-8 with `encoding_rs`, on several threads, and cuts CSV
//! text at the end of a row.

mod reader;

use encoding_rs::{DecoderResult, EncoderResult};
use memchr::memmem::Finder;
use memchr::{memchr_iter, memrchr};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::mem::MaybeUninit;
use std::thread;

/// Less work than this is not worth another thread
const MIN_PART: usize = 1 << 19;

create_exception!(
    _rust,
    BadBytes,
    PyValueError,
    "Has the number of lines before the bytes, and the bytes."
);
create_exception!(
    _rust,
    BadCharacter,
    PyValueError,
    "Has the position of the character in the UTF-8 text."
);

/// An encoding in which bytes below 0x30 are always characters of their own.
#[pyclass(frozen)]
struct Encoding(&'static encoding_rs::Encoding);

struct Part {
    text: String,
    quotes: usize,
    lines: usize,
}

struct Converted {
    parts: Vec<Part>,
    /// The bytes at the end that may be cut inside a character
    pending: Vec<u8>,
}

/// Whether a byte is never part of a longer character. In gb18030, the digits can be.
fn is_boundary(byte: &u8) -> bool {
    matches!(byte, 0..=0x2f | 0x3a..=0x3f)
}

/// Cut after bytes that are characters of their own.
fn split_bytes(src: &[u8], threads: usize) -> Vec<&[u8]> {
    let size = (src.len() / threads.max(1)).max(MIN_PART);
    let mut parts = Vec::new();
    let mut rest = src;
    while rest.len() > size {
        let Some(at) = rest[size..].iter().position(is_boundary) else {
            break;
        };
        let (part, next) = rest.split_at(size + at + 1);
        parts.push(part);
        rest = next;
    }
    parts.push(rest);
    parts
}

impl Encoding {
    /// Decode whole characters. An error has the text before the bad bytes.
    fn decode_part(&self, src: &[u8], replace: bool) -> Result<String, (String, Vec<u8>)> {
        let mut decoder = self.0.new_decoder_without_bom_handling();
        let mut out = String::with_capacity(src.len() + src.len() / 2 + 16);
        let mut at = 0;
        loop {
            let (result, read) =
                decoder.decode_to_string_without_replacement(&src[at..], &mut out, true);
            at += read;
            match result {
                DecoderResult::InputEmpty => return Ok(out),
                DecoderResult::OutputFull => out.reserve(src.len() - at + 16),
                DecoderResult::Malformed(..) if replace => {
                    out.reserve(3);
                    out.push(char::REPLACEMENT_CHARACTER);
                }
                DecoderResult::Malformed(bad, after) => {
                    let end = at - after as usize;
                    return Err((out, src[end - bad as usize..end].to_vec()));
                }
            }
        }
    }

    /// Encode, or return the position of a character that the encoding does not have.
    fn encode_part(&self, text: &str, replace: bool) -> Result<Vec<u8>, usize> {
        let mut encoder = self.0.new_encoder();
        let mut out = Vec::with_capacity(text.len() + 16);
        let mut at = 0;
        loop {
            let (result, read) =
                encoder.encode_from_utf8_to_vec_without_replacement(&text[at..], &mut out, true);
            at += read;
            match result {
                EncoderResult::InputEmpty => return Ok(out),
                EncoderResult::OutputFull => out.reserve(text.len() - at + 16),
                EncoderResult::Unmappable(_) if replace => out.push(b'?'),
                EncoderResult::Unmappable(c) => return Err(at - c.len_utf8()),
            }
        }
    }

    /// Decode up to the last byte that is sure to end a character, or all at the end of
    /// the file.
    #[allow(clippy::too_many_arguments)]
    fn convert(
        &self,
        pending: &[u8],
        src: &[u8],
        last: bool,
        replace: bool,
        eol: u8,
        quote: Option<u8>,
        threads: usize,
    ) -> PyResult<Converted> {
        let end = if last {
            src.len()
        } else {
            src.iter().rposition(is_boundary).map_or(0, |i| i + 1)
        };
        let (now, later) = src.split_at(end);
        if now.is_empty() && !last {
            let pending = [pending, later].concat();
            return Ok(Converted {
                parts: Vec::new(),
                pending,
            });
        }
        // Complete what is pending with the start of `src`
        let first = match now.iter().position(is_boundary) {
            _ if pending.is_empty() => 0,
            Some(i) => i + 1,
            None => now.len(),
        };
        let start = [pending, &now[..first]].concat();
        let mut parts = split_bytes(&now[first..], threads);
        if !start.is_empty() {
            parts.insert(0, &start);
        }
        parts.retain(|part| !part.is_empty());

        let convert = |part: &[u8]| match self.decode_part(part, replace) {
            Ok(text) => Ok(Part {
                quotes: quote.map_or(0, |q| count(text.as_bytes(), q)),
                lines: count(text.as_bytes(), eol),
                text,
            }),
            Err((text, bad)) => Err((count(text.as_bytes(), eol), bad)),
        };
        let done = in_parallel(&parts, convert);
        let mut parts = Vec::new();
        let mut lines = 0;
        for part in done {
            match part {
                Ok(part) => {
                    lines += part.lines;
                    parts.push(part);
                }
                Err((before, bad)) => return Err(BadBytes::new_err((lines + before, bad))),
            }
        }
        Ok(Converted {
            parts,
            pending: later.to_vec(),
        })
    }
}

fn in_parallel<T: Send>(parts: &[&[u8]], f: impl Fn(&[u8]) -> T + Sync) -> Vec<T> {
    if parts.len() < 2 {
        return parts.iter().map(|part| f(part)).collect();
    }
    thread::scope(|s| {
        let jobs: Vec<_> = parts.iter().map(|part| s.spawn(|| f(part))).collect();
        jobs.into_iter().map(|job| job.join().unwrap()).collect()
    })
}

#[pymethods]
impl Encoding {
    /// Return the encoding with this label of the Encoding Standard. None if it is not
    /// known, or cannot be converted in parts.
    #[staticmethod]
    fn find(label: &str) -> Option<Self> {
        let encoding = encoding_rs::Encoding::for_label(label.as_bytes())?;
        let in_parts = encoding.is_ascii_compatible() && encoding != encoding_rs::REPLACEMENT;
        in_parts.then_some(Encoding(encoding))
    }

    #[getter]
    fn name(&self) -> &'static str {
        self.0.name()
    }

    /// Return the UTF-8 text, the bytes that are left for the next call, and the number
    /// of lines. Bad bytes raise `BadBytes`, or are replaced if `replace` is set.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn decode<'py>(
        &self,
        py: Python<'py>,
        pending: &[u8],
        src: &[u8],
        last: bool,
        replace: bool,
        eol: u8,
        threads: usize,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, usize)> {
        let t = py.detach(|| self.convert(pending, src, last, replace, eol, None, threads))?;
        let parts: Vec<&[u8]> = t.parts.iter().map(|p| p.text.as_bytes()).collect();
        let lines = t.parts.iter().map(|p| p.lines).sum();
        Ok((join(py, &parts)?, PyBytes::new(py, &t.pending), lines))
    }

    /// Decode and cut at the end of the last complete row.
    ///
    /// Return `head` and the rows, the text after the rows, the bytes that are left for
    /// the next call, the number of lines in the rows, and the number of converted lines.
    /// The first is empty if there is no complete row.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn rows<'py>(
        &self,
        py: Python<'py>,
        head: &[u8],
        left: &[u8],
        pending: &[u8],
        src: &[u8],
        replace: bool,
        eol: u8,
        quote: Option<u8>,
        threads: usize,
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        usize,
        usize,
    )> {
        let t = py.detach(|| self.convert(pending, src, false, replace, eol, quote, threads))?;
        let mut texts: Vec<&[u8]> = vec![left];
        texts.extend(t.parts.iter().map(|p| p.text.as_bytes()));
        let quotes =
            t.parts.iter().map(|p| p.quotes).sum::<usize>() + quote.map_or(0, |q| count(left, q));
        let converted: usize = t.parts.iter().map(|p| p.lines).sum();

        let end = last_row_end(&texts, eol, quote, quotes);
        let (rows, rest) = split_texts(&texts, end);
        let after: usize = rest.iter().map(|x| count(x, eol)).sum();
        let lines = count(left, eol) + converted - after;
        let piece = if end == 0 {
            PyBytes::new(py, b"")
        } else {
            let mut all = vec![head];
            all.extend(rows);
            join(py, &all)?
        };
        let pending = PyBytes::new(py, &t.pending);
        Ok((piece, join(py, &rest)?, pending, lines, converted))
    }

    /// Return the text in the encoding, and how many times `end` occurs in it. A
    /// character that the encoding does not have raises `BadCharacter`, or is replaced
    /// with "?" if `replace` is set.
    fn encode<'py>(
        &self,
        py: Python<'py>,
        src: &[u8],
        replace: bool,
        end: &[u8],
        threads: usize,
    ) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let finder = Finder::new(end);
        let convert = |part: &[u8]| -> PyResult<(Vec<u8>, usize)> {
            let text =
                std::str::from_utf8(part).map_err(|e| PyValueError::new_err(e.to_string()))?;
            let out = self.encode_part(text, replace).map_err(|at| {
                let start = part.as_ptr() as usize - src.as_ptr() as usize;
                BadCharacter::new_err(start + at)
            })?;
            Ok((out, finder.find_iter(part).count()))
        };
        let done = py.detach(|| in_parallel(&split_lines(src, &finder, threads), convert));
        // If several parts have errors, this raises the first
        let done = done.into_iter().collect::<PyResult<Vec<_>>>()?;
        let parts: Vec<&[u8]> = done.iter().map(|(out, _)| &out[..]).collect();
        let lines = done.iter().map(|(_, lines)| lines).sum();
        Ok((join(py, &parts)?, lines))
    }
}

/// Cut after line ends, which are also the end of a character.
fn split_lines<'a>(src: &'a [u8], end: &Finder, threads: usize) -> Vec<&'a [u8]> {
    let size = (src.len() / threads.max(1)).max(MIN_PART / 4);
    let mut parts = Vec::new();
    let mut rest = src;
    while rest.len() > size && !end.needle().is_empty() {
        let Some(at) = end.find(&rest[size..]) else {
            break;
        };
        let (part, next) = rest.split_at(size + at + end.needle().len());
        parts.push(part);
        rest = next;
    }
    parts.push(rest);
    parts
}

fn count(text: &[u8], byte: u8) -> usize {
    memchr_iter(byte, text).count()
}

/// Return where the last complete row ends, or 0. A row ends at an `eol` that is outside
/// quotes. `quotes` is the number of quotes in all texts.
fn last_row_end(texts: &[&[u8]], eol: u8, quote: Option<u8>, mut quotes: usize) -> usize {
    let mut base: usize = texts.iter().map(|t| t.len()).sum();
    for text in texts.iter().rev() {
        base -= text.len();
        let mut end = text.len();
        // `end` is only moved back, and `quotes` is the number of quotes before it
        while let Some(at) = memrchr(eol, &text[..end]) {
            if let Some(q) = quote {
                quotes -= count(&text[at + 1..end], q);
            }
            end = at + 1;
            if quotes % 2 == 0 {
                return base + end;
            }
            end = at; // eol is not a quote
        }
        if let Some(q) = quote {
            quotes -= count(&text[..end], q);
        }
    }
    0
}

fn split_texts<'a>(texts: &[&'a [u8]], mut at: usize) -> (Vec<&'a [u8]>, Vec<&'a [u8]>) {
    let (mut before, mut after) = (Vec::new(), Vec::new());
    for text in texts {
        let (a, b) = text.split_at(at.min(text.len()));
        at -= a.len();
        before.push(a);
        after.push(b);
    }
    (before, after)
}

/// Join the texts. Large ones are copied at the same time.
fn join<'py>(py: Python<'py>, texts: &[&[u8]]) -> PyResult<Bound<'py, PyBytes>> {
    let total: usize = texts.iter().map(|t| t.len()).sum();
    if total < MIN_PART {
        return Ok(PyBytes::new(py, &texts.concat()));
    }
    let size = ffi::Py_ssize_t::try_from(total)?;
    // SAFETY: Python gives a new bytes object with `total` bytes that are not set yet.
    // Nothing else can see it until this function returns.
    let (out, start) = unsafe {
        let out = Bound::from_owned_ptr_or_err(
            py,
            ffi::PyBytes_FromStringAndSize(std::ptr::null(), size),
        )?;
        let start = ffi::PyBytes_AsString(out.as_ptr()).cast::<MaybeUninit<u8>>();
        (out, start as usize)
    };
    py.detach(|| {
        // SAFETY: see above. Every byte is written below, as the lengths add up to `total`.
        let mut rest =
            unsafe { std::slice::from_raw_parts_mut(start as *mut MaybeUninit<u8>, total) };
        thread::scope(|s| {
            for text in texts {
                let (to, next) = std::mem::take(&mut rest).split_at_mut(text.len());
                rest = next;
                let mut copy = move || {
                    // SAFETY: both have the same length and do not overlap
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            text.as_ptr(),
                            to.as_mut_ptr().cast(),
                            text.len(),
                        )
                    }
                };
                if text.len() < MIN_PART {
                    copy();
                } else {
                    s.spawn(copy);
                }
            }
        });
    });
    Ok(out.cast_into::<PyBytes>()?)
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("BadBytes", m.py().get_type::<BadBytes>())?;
    m.add("BadCharacter", m.py().get_type::<BadCharacter>())?;
    m.add_class::<Encoding>()?;
    m.add("BadData", m.py().get_type::<reader::BadData>())?;
    m.add_class::<reader::Reader>()
}
