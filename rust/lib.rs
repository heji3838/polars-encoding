//! Converts text to UTF-8 with tables that are made from Python's own codecs.

use memchr::{memchr_iter, memrchr};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::mem::MaybeUninit;
use std::thread;

/// UTF-8 bytes, with the length in the last byte. Length 0 means a bad byte. In a pair,
/// only the first byte is bad.
type Entry = [u8; 8];
const LEN: usize = 7;
const MIN_PART: usize = 1 << 19;

#[pyclass(frozen)]
struct Decoder {
    single: Vec<Entry>,
    /// For each first byte, the index of its 256 entries in `pairs`, or 0
    lead: [usize; 256],
    pairs: Vec<Entry>,
    ascii: bool,
}

create_exception!(
    _rust,
    BadByte,
    PyValueError,
    "Has the number of lines before the byte, and the byte."
);

const REPLACEMENT: &[u8] = "\u{fffd}".as_bytes();

enum Stop {
    End,
    /// The input ends after the first byte of a pair
    Incomplete,
    Bad(u8),
}

fn entry(text: &str) -> PyResult<Entry> {
    let b = text.as_bytes();
    if b.len() > LEN {
        return Err(PyValueError::new_err("text is too long"));
    }
    let mut e = [0; 8];
    e[..b.len()].copy_from_slice(b);
    e[LEN] = b.len() as u8;
    Ok(e)
}

impl Decoder {
    fn run(&self, src: &[u8], replace: bool) -> (Vec<u8>, Stop) {
        let mut out: Vec<u8> = Vec::with_capacity(src.len() + src.len() / 2 + 64);
        let mut i = 0;
        while i < src.len() {
            if self.ascii {
                let start = i;
                while let Some(w) = src.get(i..i + 8) {
                    if u64::from_ne_bytes(w.try_into().unwrap()) & 0x8080_8080_8080_8080 != 0 {
                        break;
                    }
                    i += 8;
                }
                while i < src.len() && src[i] < 0x80 {
                    i += 1;
                }
                out.extend_from_slice(&src[start..i]);
                if i == src.len() {
                    break;
                }
            }
            // Convert until the next ASCII byte
            loop {
                let b = src[i] as usize;
                let base = self.lead[b];
                let (e, n) = if base == 0 {
                    (&self.single[b], 1)
                } else if let Some(&t) = src.get(i + 1) {
                    (&self.pairs[base + t as usize], 2)
                } else {
                    return (out, Stop::Incomplete);
                };
                let len = e[LEN] as usize;
                if len > 0 {
                    out.extend_from_slice(e);
                    out.truncate(out.len() - 8 + len);
                    i += n;
                } else if replace {
                    out.extend_from_slice(REPLACEMENT);
                    i += 1;
                } else {
                    return (out, Stop::Bad(src[i]));
                }
                if i >= src.len() || (self.ascii && src[i] < 0x80) {
                    break;
                }
            }
        }
        (out, Stop::End)
    }

    /// Cut before or after bytes that cannot be inside a pair.
    fn split<'a>(&self, src: &'a [u8], threads: usize) -> Vec<&'a [u8]> {
        let size = (src.len() / threads.max(1)).max(MIN_PART);
        let mut parts = Vec::new();
        let mut rest = src;
        while rest.len() > size {
            let end = if self.pairs.len() <= 256 {
                size
            } else {
                match rest[size..].iter().position(|&b| b == b'\n') {
                    Some(p) => size + p + 1,
                    None => break,
                }
            };
            let (a, b) = rest.split_at(end);
            parts.push(a);
            rest = b;
        }
        parts.push(rest);
        parts
    }
}

#[pymethods]
impl Decoder {
    /// `single` has 256 texts, and `pairs` the 256 texts for each first byte. An empty
    /// text means a bad byte.
    #[new]
    fn new(single: Vec<String>, pairs: Vec<(u8, Vec<String>)>) -> PyResult<Self> {
        let mut d = Decoder {
            single: single.iter().map(|s| entry(s)).collect::<PyResult<_>>()?,
            lead: [0; 256],
            pairs: vec![[0; 8]; 256],
            ascii: single.len() == 256
                && single
                    .iter()
                    .take(128)
                    .enumerate()
                    .all(|(i, s)| s.as_bytes() == [i as u8]),
        };
        if single.len() != 256 {
            return Err(PyValueError::new_err("expected 256 texts"));
        }
        for (b, texts) in pairs {
            if texts.len() != 256 || !texts[b'\n' as usize].is_empty() {
                return Err(PyValueError::new_err("unexpected pairs"));
            }
            d.lead[b as usize] = d.pairs.len();
            for t in &texts {
                d.pairs.push(entry(t)?);
            }
        }
        Ok(d)
    }

    /// Return the UTF-8 text, the first byte of a pair that was cut, and the number of
    /// lines. Bad bytes raise `BadByte`, or are replaced if `replace` is set.
    #[allow(clippy::type_complexity)]
    fn decode<'py>(
        &self,
        py: Python<'py>,
        pending: &[u8],
        src: &[u8],
        replace: bool,
        eol: u8,
        threads: usize,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, usize)> {
        let t = py.detach(|| self.convert(pending, src, replace, eol, None, threads))?;
        let parts: Vec<&[u8]> = t.parts.iter().map(|p| &p.text[..]).collect();
        let lines = t.parts.iter().map(|p| p.lines).sum();
        Ok((join(py, &parts)?, PyBytes::new(py, t.pending), lines))
    }

    /// Convert and cut at the end of the last complete row.
    ///
    /// Return `head` and the rows, the text after the rows, the first byte of a pair that
    /// was cut, the number of lines in the rows, and the number of converted lines. The
    /// first is empty if there is no complete row.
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
        let t = py.detach(|| self.convert(pending, src, replace, eol, quote, threads))?;
        let mut texts: Vec<&[u8]> = vec![left];
        texts.extend(t.parts.iter().map(|p| &p.text[..]));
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
        let pending = PyBytes::new(py, t.pending);
        Ok((piece, join(py, &rest)?, pending, lines, converted))
    }
}

struct Part {
    text: Vec<u8>,
    quotes: usize,
    lines: usize,
}

struct Converted<'a> {
    parts: Vec<Part>,
    pending: &'a [u8],
}

impl Decoder {
    fn convert<'a>(
        &self,
        pending: &[u8],
        src: &'a [u8],
        replace: bool,
        eol: u8,
        quote: Option<u8>,
        threads: usize,
    ) -> PyResult<Converted<'a>> {
        let convert = |src: &[u8]| {
            let (text, stop) = self.run(src, replace);
            let quotes = quote.map_or(0, |q| count(&text, q));
            let lines = count(&text, eol);
            (
                Part {
                    text,
                    quotes,
                    lines,
                },
                stop,
            )
        };
        let mut done = Vec::new();
        let mut rest = src;
        if let (Some(&a), Some(&b)) = (pending.first(), src.first()) {
            if self.pairs[self.lead[a as usize] + b as usize][LEN] > 0 {
                done.push(convert(&[a, b]));
                rest = &src[1..];
            } else if replace {
                let text = REPLACEMENT.to_vec();
                let part = Part {
                    text,
                    quotes: 0,
                    lines: 0,
                };
                done.push((part, Stop::End));
            } else {
                return Err(BadByte::new_err((0, vec![a])));
            }
        }
        let cut = self.split(rest, threads);
        if cut.len() == 1 {
            done.push(convert(cut[0]));
        } else {
            thread::scope(|s| {
                let jobs: Vec<_> = cut.iter().map(|p| s.spawn(|| convert(p))).collect();
                done.extend(jobs.into_iter().map(|j| j.join().unwrap()));
            });
        }
        let mut parts: Vec<Part> = Vec::new();
        let mut pending: &[u8] = &[];
        for (part, stop) in done {
            parts.push(part);
            match stop {
                Stop::End => {}
                // Only the last part can end like this, as the others end with a newline
                Stop::Incomplete => pending = &rest[rest.len() - 1..],
                Stop::Bad(byte) => {
                    let lines: usize = parts.iter().map(|p| p.lines).sum();
                    return Err(BadByte::new_err((lines, vec![byte])));
                }
            }
        }
        Ok(Converted { parts, pending })
    }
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
    m.add("BadByte", m.py().get_type::<BadByte>())?;
    m.add_class::<Decoder>()
}
