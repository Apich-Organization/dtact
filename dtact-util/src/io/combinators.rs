//! [`AsyncRead`]/[`AsyncWrite`] traits shared by every socket-like stream
//! type in this crate (on both backends) plus the handful of generic
//! combinators built on them. See the parent module's doc for what's
//! deliberately not included and why.

use std::future::Future;
use std::io;
use std::pin::pin;
use std::task::Poll;

/// Async byte-stream read, implemented by every socket-like stream type
/// in this crate on both backends.
///
/// `&self`, not `&mut self`: matches every implementor's own inherent
/// `read` method, which already supports concurrent calls from different
/// tasks via a shared reference.
pub trait AsyncRead {
    /// Read into `buf`, returning the number of bytes read (`0` = EOF).
    ///
    /// # Errors
    /// Returns whatever the underlying stream's own `read` returns.
    fn read(&self, buf: &mut [u8]) -> impl Future<Output = io::Result<usize>> + Send;

    /// Read the exact number of bytes required to fill `buf`.
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::UnexpectedEof`] if EOF is reached before
    /// `buf` is filled, or whatever `read` returns.
    fn read_exact(&self, mut buf: &mut [u8]) -> impl Future<Output = io::Result<()>> + Send
    where
        Self: Sync,
    {
        async move {
            while !buf.is_empty() {
                let n = self.read(buf).await?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "early eof in read_exact",
                    ));
                }
                buf = &mut buf[n..];
            }
            Ok(())
        }
    }

    /// Read all bytes until EOF in this source, appending them to `buf`.
    ///
    /// # Errors
    /// Returns whatever `read` returns.
    fn read_to_end(&self, buf: &mut Vec<u8>) -> impl Future<Output = io::Result<usize>> + Send
    where
        Self: Sync,
    {
        async move {
            let start_len = buf.len();
            let mut tmp = [0u8; 4096];
            loop {
                let n = self.read(&mut tmp).await?;
                if n == 0 {
                    return Ok(buf.len().saturating_sub(start_len));
                }
                buf.extend_from_slice(&tmp[..n]);
            }
        }
    }

    /// Read all bytes until EOF in this source, appending them to `buf` as UTF-8.
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidData`] if the bytes are not valid UTF-8,
    /// or whatever `read` returns.
    fn read_to_string(&self, buf: &mut String) -> impl Future<Output = io::Result<usize>> + Send
    where
        Self: Sync,
    {
        async move {
            let mut raw = Vec::new();
            let n = self.read_to_end(&mut raw).await?;
            let s = std::str::from_utf8(&raw)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            buf.push_str(s);
            Ok(n)
        }
    }
}

/// Async byte-stream write — the write-side twin of [`AsyncRead`]; see
/// its doc for the shared rationale.
pub trait AsyncWrite {
    /// Write from `buf`, returning the number of bytes written.
    ///
    /// # Errors
    /// Returns whatever the underlying stream's own `write` returns.
    fn write(&self, buf: &[u8]) -> impl Future<Output = io::Result<usize>> + Send;

    /// Attempt to write an entire buffer into this writer.
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::WriteZero`] if `write` returns `0` for a
    /// non-empty slice, or whatever `write` returns.
    fn write_all(&self, mut buf: &[u8]) -> impl Future<Output = io::Result<()>> + Send
    where
        Self: Sync,
    {
        async move {
            while !buf.is_empty() {
                let n = self.write(buf).await?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "failed to write whole buffer",
                    ));
                }
                buf = &buf[n..];
            }
            Ok(())
        }
    }
}

/// Copy every byte from `reader` to `writer` until `reader` reports EOF,
/// returning the total byte count copied.
///
/// # Errors
/// Returns whatever `reader.read`/`writer.write` returns, or
/// [`io::ErrorKind::WriteZero`] if `writer.write` ever reports `0`
/// written bytes for a nonempty buffer (mirrors `std::io::copy`'s own
/// handling of a "stuck" writer).
#[inline]
pub async fn copy<R: AsyncRead + Sync + ?Sized, W: AsyncWrite + Sync + ?Sized>(
    reader: &R,
    writer: &W,
) -> io::Result<u64> {
    let mut buf = [0u8; 8192];
    let mut total: u64 = 0;
    loop {
        let n = reader.read(&mut buf).await?;
        if n == 0 {
            return Ok(total);
        }
        let mut written = 0;
        while written < n {
            let w = writer.write(&buf[written..n]).await?;
            if w == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "dtact-io: copy's writer reported 0 bytes written for a nonempty buffer",
                ));
            }
            written += w;
        }
        total += written as u64;
    }
}

/// Wraps an [`AsyncRead`] with an internal buffer, amortizing many small
/// `.read()` calls into fewer, larger reads on the underlying stream.
pub struct BufReader<T> {
    inner: T,
    buf: Box<[u8]>,
    pos: usize,
    filled: usize,
}

impl<T> BufReader<T> {
    /// Wrap `inner` with an 8 KiB internal buffer.
    pub fn new(inner: T) -> Self {
        Self::with_capacity(8192, inner)
    }

    /// Wrap `inner` with a `capacity`-byte internal buffer.
    #[must_use]
    pub fn with_capacity(capacity: usize, inner: T) -> Self {
        Self {
            inner,
            buf: vec![0u8; capacity.max(1)].into_boxed_slice(),
            pos: 0,
            filled: 0,
        }
    }

    /// Borrow the wrapped stream.
    pub const fn get_ref(&self) -> &T {
        &self.inner
    }

    /// Unwrap back to the underlying stream. Any bytes already buffered
    /// but not yet consumed via [`Self::read`] are discarded.
    pub fn into_inner(self) -> T {
        self.inner
    }
}

impl<T: AsyncRead> BufReader<T> {
    /// Read into `buf`, drawing from the internal buffer first and only
    /// refilling it (via one `.read()` on the wrapped stream) once it's
    /// fully drained.
    ///
    /// # Errors
    /// Returns whatever the wrapped stream's `read` returns.
    #[inline]
    pub async fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos == self.filled {
            let n = self.inner.read(&mut self.buf).await?;
            self.pos = 0;
            self.filled = n;
            if n == 0 {
                return Ok(0);
            }
        }
        let available = &self.buf[self.pos..self.filled];
        let n = available.len().min(buf.len());
        buf[..n].copy_from_slice(&available[..n]);
        self.pos += n;
        Ok(n)
    }

    /// Returns the currently buffered bytes without reading from the inner
    /// stream.
    #[must_use]
    pub fn buffer(&self) -> &[u8] {
        &self.buf[self.pos..self.filled]
    }

    /// Ensure the internal buffer is non-empty (unless at EOF) and return its
    /// contents.
    ///
    /// # Errors
    /// Returns whatever the wrapped stream's `read` returns.
    pub async fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.pos >= self.filled {
            let n = self.inner.read(&mut self.buf).await?;
            self.pos = 0;
            self.filled = n;
        }
        Ok(&self.buf[self.pos..self.filled])
    }

    /// Mark `amt` bytes from the internal buffer as consumed.
    pub fn consume(&mut self, amt: usize) {
        self.pos = self.pos.saturating_add(amt).min(self.filled);
    }

    /// Read bytes until `byte` or EOF is reached, appending them (including
    /// `byte`) to `buf` and returning the number of bytes read.
    ///
    /// # Errors
    /// Returns whatever the wrapped stream's `read` returns.
    pub async fn read_until(&mut self, byte: u8, buf: &mut Vec<u8>) -> io::Result<usize> {
        let mut total = 0usize;
        loop {
            let available = self.fill_buf().await?;
            if available.is_empty() {
                return Ok(total);
            }
            if let Some(idx) = available.iter().position(|&b| b == byte) {
                let take = idx.saturating_add(1);
                buf.extend_from_slice(&available[..take]);
                self.consume(take);
                return Ok(total.saturating_add(take));
            }
            let len = available.len();
            buf.extend_from_slice(available);
            self.consume(len);
            total = total.saturating_add(len);
        }
    }

    /// Read a line (terminated by `\n` or EOF) into `buf`, returning the
    /// number of bytes read.
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidData`] if the read bytes are not valid
    /// UTF-8, or whatever the wrapped stream's `read` returns.
    pub async fn read_line(&mut self, buf: &mut String) -> io::Result<usize> {
        let mut raw = Vec::new();
        let n = self.read_until(b'\n', &mut raw).await?;
        let s =
            std::str::from_utf8(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        buf.push_str(s);
        Ok(n)
    }

    /// Wrap this `BufReader` in a [`Lines`] stream yielding one line at a time.
    #[must_use]
    pub const fn lines(self) -> Lines<T> {
        Lines { reader: self }
    }
}

/// Async line-by-line reader returned by [`BufReader::lines`].
pub struct Lines<T> {
    reader: BufReader<T>,
}

impl<T: AsyncRead> Lines<T> {
    /// Read the next line (with trailing `\n` / `\r\n` stripped), returning
    /// `Ok(None)` at EOF.
    ///
    /// # Errors
    /// Returns whatever [`BufReader::read_line`] returns.
    pub async fn next_line(&mut self) -> io::Result<Option<String>> {
        let mut line = String::new();
        let n = self.reader.read_line(&mut line).await?;
        if n == 0 {
            return Ok(None);
        }
        if line.ends_with('\n') {
            line.pop();
            if line.ends_with('\r') {
                line.pop();
            }
        }
        Ok(Some(line))
    }

    /// Unwrap back to the inner [`BufReader`].
    pub fn into_inner(self) -> BufReader<T> {
        self.reader
    }
}

/// Wraps an [`AsyncWrite`] with an internal buffer, amortizing many small
/// `.write()` calls into fewer, larger writes on the underlying stream.
///
/// **Does not flush on drop** (there's no async destructor to do it
/// with) — call [`Self::flush`] explicitly before the writer goes out of
/// scope, or buffered-but-unwritten bytes are silently lost.
pub struct BufWriter<T> {
    inner: T,
    buf: Vec<u8>,
    capacity: usize,
}

impl<T> BufWriter<T> {
    /// Wrap `inner` with an 8 KiB internal buffer.
    pub fn new(inner: T) -> Self {
        Self::with_capacity(8192, inner)
    }

    /// Wrap `inner` with a `capacity`-byte internal buffer.
    #[must_use]
    pub fn with_capacity(capacity: usize, inner: T) -> Self {
        let capacity = capacity.max(1);
        Self {
            inner,
            buf: Vec::with_capacity(capacity),
            capacity,
        }
    }

    /// Borrow the wrapped stream.
    pub const fn get_ref(&self) -> &T {
        &self.inner
    }

    /// Unwrap back to the underlying stream. Any buffered bytes not yet
    /// flushed via [`Self::flush`] are silently discarded — see this
    /// type's doc.
    pub fn into_inner(self) -> T {
        self.inner
    }
}

impl<T: AsyncWrite> BufWriter<T> {
    /// Buffer `data`, flushing the internal buffer first if `data`
    /// wouldn't fit, and bypassing the buffer entirely (writing straight
    /// through) for a chunk at least as large as the buffer's own
    /// capacity — buffering it first would just be an extra copy.
    ///
    /// # Errors
    /// Returns whatever an internal [`Self::flush`] or the wrapped
    /// stream's `write` returns.
    #[inline]
    pub async fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if data.len() >= self.capacity {
            self.flush().await?;
            return self.inner.write(data).await;
        }
        if self.buf.len() + data.len() > self.capacity {
            self.flush().await?;
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    /// Write out every buffered byte, retrying a short write until the
    /// whole buffer is flushed.
    ///
    /// # Errors
    /// Returns whatever the wrapped stream's `write` returns, or
    /// [`io::ErrorKind::WriteZero`] if it ever reports `0` written bytes
    /// for a nonempty buffer.
    #[inline(always)]
    pub async fn flush(&mut self) -> io::Result<()> {
        let mut written = 0;
        while written < self.buf.len() {
            let n = self.inner.write(&self.buf[written..]).await?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "dtact-io: BufWriter's wrapped stream reported 0 bytes written",
                ));
            }
            written += n;
        }
        self.buf.clear();
        Ok(())
    }
}

/// Copy bytes bidirectionally between `a` and `b` until both directions hit
/// EOF, returning `(a_to_b_bytes, b_to_a_bytes)`.
///
/// # Errors
/// Returns the first I/O error encountered in either direction.
pub async fn copy_bidirectional<
    A: AsyncRead + AsyncWrite + Sync + ?Sized,
    B: AsyncRead + AsyncWrite + Sync + ?Sized,
>(
    a: &A,
    b: &B,
) -> io::Result<(u64, u64)> {
    let mut a_to_b = pin!(copy(a, b));
    let mut b_to_a = pin!(copy(b, a));
    let mut res_ab: Option<io::Result<u64>> = None;
    let mut res_ba: Option<io::Result<u64>> = None;

    std::future::poll_fn(|cx| {
        if res_ab.is_none()
            && let Poll::Ready(r) = a_to_b.as_mut().poll(cx)
        {
            if let Err(e) = r {
                return Poll::Ready(Err(e));
            }
            res_ab = Some(r);
        }
        if res_ba.is_none()
            && let Poll::Ready(r) = b_to_a.as_mut().poll(cx)
        {
            if let Err(e) = r {
                return Poll::Ready(Err(e));
            }
            res_ba = Some(r);
        }
        match (&res_ab, &res_ba) {
            (Some(Ok(ab)), Some(Ok(ba))) => Poll::Ready(Ok((*ab, *ba))),
            _ => Poll::Pending,
        }
    })
    .await
}

/// An [`AsyncRead`] that immediately returns EOF (`0` bytes read).
#[derive(Debug, Clone, Copy, Default)]
pub struct Empty;

/// Construct an [`Empty`] reader.
#[must_use]
pub const fn empty() -> Empty {
    Empty
}

impl AsyncRead for Empty {
    fn read(&self, _buf: &mut [u8]) -> impl Future<Output = io::Result<usize>> {
        std::future::ready(Ok(0))
    }
}

/// An [`AsyncRead`] that infinitely repeats a single byte.
#[derive(Debug, Clone, Copy)]
pub struct Repeat {
    byte: u8,
}

/// Construct a [`Repeat`] reader yielding `byte` forever.
#[must_use]
pub const fn repeat(byte: u8) -> Repeat {
    Repeat { byte }
}

impl AsyncRead for Repeat {
    fn read(&self, buf: &mut [u8]) -> impl Future<Output = io::Result<usize>> {
        buf.fill(self.byte);
        std::future::ready(Ok(buf.len()))
    }
}

/// An [`AsyncWrite`] that discards all written bytes.
#[derive(Debug, Clone, Copy, Default)]
pub struct Sink;

/// Construct a [`Sink`] writer.
#[must_use]
pub const fn sink() -> Sink {
    Sink
}

impl AsyncWrite for Sink {
    fn write(&self, buf: &[u8]) -> impl Future<Output = io::Result<usize>> {
        std::future::ready(Ok(buf.len()))
    }
}

/// Reader adapter that limits the number of bytes read to `limit`.
pub struct Take<R> {
    inner: R,
    limit: std::sync::atomic::AtomicU64,
}

/// Wrap `reader`, capping total bytes read at `limit`.
#[must_use]
pub const fn take<R>(reader: R, limit: u64) -> Take<R> {
    Take {
        inner: reader,
        limit: std::sync::atomic::AtomicU64::new(limit),
    }
}

impl<R> Take<R> {
    /// Remaining byte limit.
    #[must_use]
    pub fn limit(&self) -> u64 {
        self.limit.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Set a new remaining byte limit.
    pub fn set_limit(&self, limit: u64) {
        self.limit
            .store(limit, std::sync::atomic::Ordering::Release);
    }

    /// Borrow the underlying reader.
    pub const fn get_ref(&self) -> &R {
        &self.inner
    }

    /// Unwrap back to the underlying reader.
    pub fn into_inner(self) -> R {
        self.inner
    }
}

impl<R: AsyncRead + Sync> AsyncRead for Take<R> {
    async fn read(&self, buf: &mut [u8]) -> io::Result<usize> {
        use std::sync::atomic::Ordering;
        let rem = self.limit.load(Ordering::Acquire);
        if rem == 0 || buf.is_empty() {
            return Ok(0);
        }
        let max_len = (buf.len() as u64).min(rem) as usize;
        let n = self.inner.read(&mut buf[..max_len]).await?;
        self.limit.fetch_sub(n as u64, Ordering::AcqRel);
        Ok(n)
    }
}

/// Reader adapter that reads `first` until EOF and then `second`.
pub struct Chain<T, U> {
    first: T,
    second: U,
    done_first: std::sync::atomic::AtomicBool,
}

/// Chain two [`AsyncRead`] sources sequentially.
#[must_use]
pub const fn chain<T, U>(first: T, second: U) -> Chain<T, U> {
    Chain {
        first,
        second,
        done_first: std::sync::atomic::AtomicBool::new(false),
    }
}

impl<T, U> Chain<T, U> {
    /// Borrow the two underlying readers.
    pub const fn get_ref(&self) -> (&T, &U) {
        (&self.first, &self.second)
    }

    /// Unwrap back to `(first, second)`.
    pub fn into_inner(self) -> (T, U) {
        (self.first, self.second)
    }
}

impl<T: AsyncRead + Sync, U: AsyncRead + Sync> AsyncRead for Chain<T, U> {
    async fn read(&self, buf: &mut [u8]) -> io::Result<usize> {
        use std::sync::atomic::Ordering;
        if !self.done_first.load(Ordering::Acquire) {
            let n = self.first.read(buf).await?;
            if n != 0 || buf.is_empty() {
                return Ok(n);
            }
            self.done_first.store(true, Ordering::Release);
        }
        self.second.read(buf).await
    }
}
