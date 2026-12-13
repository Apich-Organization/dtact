//! Exercises `io::{AsyncRead, AsyncWrite, BufReader, BufWriter, copy}`
//! against real TCP streams on both backends.

#[cfg(feature = "native")]
mod native_tests {
    use dtact_util::io::{
        BufReader, BufWriter, DtactTcpListener, DtactTcpStream, copy, init_runtime,
    };
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    static INIT: std::sync::Once = std::sync::Once::new();
    fn ensure_runtime() {
        INIT.call_once(|| {
            init_runtime(2, 128, 1024, 4096, &[]);
        });
    }

    #[dtact::dtact_init(workers = 4, capacity = 2048, safety = "Safety1")]
    #[test]
    fn buf_reader_and_buf_writer_roundtrip() {
        ensure_runtime();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let local_addr = listener.local_addr().unwrap();
        let dtact_listener = DtactTcpListener::from_std(listener).unwrap();

        let server_done = Arc::new(AtomicU32::new(0));
        let server_done2 = server_done.clone();
        dtact::spawn(async move {
            let (stream, _addr) = dtact_listener.accept().await.unwrap();
            // Small writes on purpose — BufWriter should coalesce them.
            let mut w = BufWriter::with_capacity(64, stream);
            for chunk in [b"hello " as &[u8], b"buffered ", b"world"] {
                w.write(chunk).await.unwrap();
            }
            w.flush().await.unwrap();
            server_done2.store(1, Ordering::SeqCst);
        });

        let client_done = Arc::new(AtomicU32::new(0));
        let client_done2 = client_done.clone();
        dtact::spawn(async move {
            let stream = DtactTcpStream::connect(local_addr).await.unwrap();
            let mut r = BufReader::with_capacity(4, stream); // tiny, forces refills
            let mut buf = [0u8; 4];
            let mut collected = Vec::new();
            let expected = b"hello buffered world";
            while collected.len() < expected.len() {
                let n = r.read(&mut buf).await.unwrap();
                assert_ne!(n, 0, "peer closed before sending everything");
                collected.extend_from_slice(&buf[..n]);
            }
            assert_eq!(collected, expected);
            client_done2.store(1, Ordering::SeqCst);
        });

        for _ in 0..100 {
            if server_done.load(Ordering::SeqCst) == 1 && client_done.load(Ordering::SeqCst) == 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert_eq!(server_done.load(Ordering::SeqCst), 1);
        assert_eq!(client_done.load(Ordering::SeqCst), 1);
    }

    /// `copy()` end to end: a source connection that sends a payload then
    /// closes (EOF), copied live into a sink connection whose peer reads
    /// until its own EOF and checks the bytes match.
    #[test]
    fn copy_moves_all_bytes_and_reports_eof() {
        dtact_autostart();
        ensure_runtime();

        let payload = vec![0xABu8; 100_000];

        let src_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let src_addr = src_listener.local_addr().unwrap();
        let dtact_src_listener = DtactTcpListener::from_std(src_listener).unwrap();
        let payload_for_source = payload.clone();
        dtact::spawn(async move {
            let (stream, _addr) = dtact_src_listener.accept().await.unwrap();
            let mut sent = 0;
            while sent < payload_for_source.len() {
                sent += stream.write(&payload_for_source[sent..]).await.unwrap();
            }
            // `stream` drops here, closing the socket — the reading side
            // of the copy below observes this as EOF (a 0-byte read).
        });

        let sink_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let sink_addr = sink_listener.local_addr().unwrap();
        let dtact_sink_listener = DtactTcpListener::from_std(sink_listener).unwrap();
        let done = Arc::new(AtomicU32::new(0));
        let done2 = done.clone();
        let payload_for_sink = payload.clone();
        dtact::spawn(async move {
            let (stream, _addr) = dtact_sink_listener.accept().await.unwrap();
            let mut collected = Vec::with_capacity(payload_for_sink.len());
            let mut buf = [0u8; 4096];
            loop {
                let n = stream.read(&mut buf).await.unwrap();
                if n == 0 {
                    break;
                }
                collected.extend_from_slice(&buf[..n]);
            }
            assert_eq!(collected, payload_for_sink);
            done2.store(1, Ordering::SeqCst);
        });

        dtact::spawn(async move {
            let source = DtactTcpStream::connect(src_addr).await.unwrap();
            let sink = DtactTcpStream::connect(sink_addr).await.unwrap();
            let n = copy(&source, &sink).await.unwrap();
            assert_eq!(n, 100_000);
            // `sink` drops here, closing the socket — the sink-listener's
            // accepted stream observes this as its own EOF.
        });

        for _ in 0..100 {
            if done.load(Ordering::SeqCst) == 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert_eq!(done.load(Ordering::SeqCst), 1);
    }
}

#[cfg(all(feature = "tokio", not(feature = "native")))]
mod tokio_tests {
    use dtact_util::io::{
        BufReader, BufWriter, DtactTcpListener, DtactTcpStream, copy, get_runtime_handle,
        init_runtime,
    };
    use std::net::TcpListener;

    #[test]
    fn buf_reader_and_buf_writer_roundtrip() {
        init_runtime(2, 0, 0, 0, &[]);
        get_runtime_handle().block_on(async {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let local_addr = listener.local_addr().unwrap();
            let dtact_listener = DtactTcpListener::from_std(listener).unwrap();

            let server = tokio::spawn(async move {
                let (stream, _addr) = dtact_listener.accept().await.unwrap();
                let mut w = BufWriter::with_capacity(64, stream);
                for chunk in [b"hello " as &[u8], b"buffered ", b"world"] {
                    w.write(chunk).await.unwrap();
                }
                w.flush().await.unwrap();
            });

            let stream = DtactTcpStream::connect(local_addr).await.unwrap();
            let mut r = BufReader::with_capacity(4, stream);
            let mut buf = [0u8; 4];
            let mut collected = Vec::new();
            let expected = b"hello buffered world";
            while collected.len() < expected.len() {
                let n = r.read(&mut buf).await.unwrap();
                assert_ne!(n, 0, "peer closed before sending everything");
                collected.extend_from_slice(&buf[..n]);
            }
            assert_eq!(collected, expected);
            server.await.unwrap();
        });
    }

    #[test]
    fn copy_moves_all_bytes_and_reports_eof() {
        init_runtime(2, 0, 0, 0, &[]);
        get_runtime_handle().block_on(async {
            let payload = vec![0xABu8; 100_000];

            let src_listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let src_addr = src_listener.local_addr().unwrap();
            let dtact_src_listener = DtactTcpListener::from_std(src_listener).unwrap();
            let payload_for_source = payload.clone();
            let source_task = tokio::spawn(async move {
                let (stream, _addr) = dtact_src_listener.accept().await.unwrap();
                let mut sent = 0;
                while sent < payload_for_source.len() {
                    sent += stream.write(&payload_for_source[sent..]).await.unwrap();
                }
            });

            let sink_listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let sink_addr = sink_listener.local_addr().unwrap();
            let dtact_sink_listener = DtactTcpListener::from_std(sink_listener).unwrap();
            let payload_for_sink = payload.clone();
            let sink_task = tokio::spawn(async move {
                let (stream, _addr) = dtact_sink_listener.accept().await.unwrap();
                let mut collected = Vec::with_capacity(payload_for_sink.len());
                let mut buf = [0u8; 4096];
                loop {
                    let n = stream.read(&mut buf).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    collected.extend_from_slice(&buf[..n]);
                }
                assert_eq!(collected, payload_for_sink);
            });

            let source = DtactTcpStream::connect(src_addr).await.unwrap();
            let sink = DtactTcpStream::connect(sink_addr).await.unwrap();
            let n = copy(&source, &sink).await.unwrap();
            assert_eq!(n, 100_000);
            drop(sink);

            source_task.await.unwrap();
            sink_task.await.unwrap();
        });
    }
}

#[cfg(any(feature = "native", feature = "tokio"))]
mod combinator_parity_tests {
    use dtact_util::io::{
        AsyncRead, AsyncWrite, BufReader, chain, copy, copy_bidirectional, empty, repeat, sink,
        take,
    };
    use std::io;
    use std::pin::pin;
    use std::sync::Mutex;
    use std::task::{Context, Poll, Waker};

    fn block_on<F: std::future::Future>(fut: F) -> F::Output {
        let mut cx = Context::from_waker(Waker::noop());
        let mut fut = pin!(fut);
        loop {
            match fut.as_mut().poll(&mut cx) {
                Poll::Ready(v) => return v,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    struct MemReader {
        data: Vec<u8>,
        pos: std::sync::atomic::AtomicUsize,
    }

    impl MemReader {
        fn new(data: &[u8]) -> Self {
            Self {
                data: data.to_vec(),
                pos: std::sync::atomic::AtomicUsize::new(0),
            }
        }
    }

    impl AsyncRead for MemReader {
        async fn read(&self, buf: &mut [u8]) -> io::Result<usize> {
            use std::sync::atomic::Ordering;
            let pos = self.pos.load(Ordering::Acquire);
            if pos >= self.data.len() {
                return Ok(0);
            }
            let n = buf.len().min(self.data.len() - pos);
            buf[..n].copy_from_slice(&self.data[pos..pos + n]);
            self.pos.store(pos + n, Ordering::Release);
            Ok(n)
        }
    }

    struct DuplexMem {
        in_data: Vec<u8>,
        in_pos: std::sync::atomic::AtomicUsize,
        out: Mutex<Vec<u8>>,
    }

    impl DuplexMem {
        fn new(in_data: &[u8]) -> Self {
            Self {
                in_data: in_data.to_vec(),
                in_pos: std::sync::atomic::AtomicUsize::new(0),
                out: Mutex::new(Vec::new()),
            }
        }
    }

    impl AsyncRead for DuplexMem {
        async fn read(&self, buf: &mut [u8]) -> io::Result<usize> {
            use std::sync::atomic::Ordering;
            let pos = self.in_pos.load(Ordering::Acquire);
            if pos >= self.in_data.len() {
                return Ok(0);
            }
            let n = buf.len().min(self.in_data.len() - pos);
            buf[..n].copy_from_slice(&self.in_data[pos..pos + n]);
            self.in_pos.store(pos + n, Ordering::Release);
            Ok(n)
        }
    }

    impl AsyncWrite for DuplexMem {
        async fn write(&self, buf: &[u8]) -> io::Result<usize> {
            self.out.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
    }

    #[test]
    fn empty_repeat_sink_take_chain() {
        block_on(async {
            let mut buf = [0u8; 8];
            assert_eq!(empty().read(&mut buf).await.unwrap(), 0);

            let rep = take(repeat(b'x'), 5);
            assert_eq!(rep.limit(), 5);
            let mut out = Vec::new();
            assert_eq!(rep.read_to_end(&mut out).await.unwrap(), 5);
            assert_eq!(&out, b"xxxxx");

            let chained = chain(MemReader::new(b"hello "), MemReader::new(b"world"));
            let mut s = String::new();
            assert_eq!(chained.read_to_string(&mut s).await.unwrap(), 11);
            assert_eq!(s, "hello world");

            let n = copy(&take(repeat(b'a'), 12), &sink()).await.unwrap();
            assert_eq!(n, 12);
        });
    }

    #[test]
    fn read_exact_write_all_and_bufreader_lines() {
        block_on(async {
            let r = MemReader::new(b"abcdef");
            let mut exact = [0u8; 4];
            r.read_exact(&mut exact).await.unwrap();
            assert_eq!(&exact, b"abcd");
            let mut too_much = [0u8; 4];
            assert_eq!(
                r.read_exact(&mut too_much).await.unwrap_err().kind(),
                io::ErrorKind::UnexpectedEof
            );

            let dup = DuplexMem::new(b"ping");
            dup.write_all(b"hello!").await.unwrap();
            assert_eq!(&*dup.out.lock().unwrap(), b"hello!");

            let mut br = BufReader::with_capacity(4, MemReader::new(b"one\ntwo\r\nthree"));
            let mut until_buf = Vec::new();
            assert_eq!(br.read_until(b'\n', &mut until_buf).await.unwrap(), 4);
            assert_eq!(&until_buf, b"one\n");

            let mut lines = br.lines();
            assert_eq!(lines.next_line().await.unwrap().as_deref(), Some("two"));
            assert_eq!(lines.next_line().await.unwrap().as_deref(), Some("three"));
            assert_eq!(lines.next_line().await.unwrap(), None);
        });
    }

    #[test]
    fn copy_bidirectional_transfers_both_ways() {
        block_on(async {
            let a = DuplexMem::new(b"from-a");
            let b = DuplexMem::new(b"from-b-longer");
            let (ab, ba) = copy_bidirectional(&a, &b).await.unwrap();
            assert_eq!(ab, 6);
            assert_eq!(ba, 13);
            assert_eq!(&*b.out.lock().unwrap(), b"from-a");
            assert_eq!(&*a.out.lock().unwrap(), b"from-b-longer");
        });
    }
}
