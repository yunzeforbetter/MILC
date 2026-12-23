//! Local framed worker for measuring bit-exact DEFLATE reconstruction.
use preflate_rs::{PreflateConfig, preflate_whole_deflate_stream, recreate_whole_deflate_stream};
use std::io::{self, Read, Write};

const MAX: usize = 32 << 20;

fn encode(data: &[u8]) -> Option<Vec<u8>> {
    let config = PreflateConfig {
        max_chain_length: 4096,
        plain_text_limit: MAX,
        verify_compression: false,
    };
    let (r, plain) = preflate_whole_deflate_stream(data, &config).ok()?;
    if r.compressed_size != data.len() || plain.len() > MAX {
        return None;
    }
    Some(r.corrections)
}

fn main() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    loop {
        let mut frame = [0; 8];
        input.read_exact(&mut frame)?;
        let n = u32::from_le_bytes(frame[..4].try_into().unwrap()) as usize;
        let k = u32::from_le_bytes(frame[4..].try_into().unwrap()) as usize;
        if n == 0 && k == 0 {
            return Ok(());
        }
        if n > MAX || k > MAX {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut data = vec![0; n + k];
        input.read_exact(&mut data)?;
        let result = if k == 0 {
            encode(&data)
        } else {
            recreate_whole_deflate_stream(&data[..n], &data[n..]).ok()
        };
        let response = result.unwrap_or_default();
        output.write_all(&(response.len() as u32).to_le_bytes())?;
        output.write_all(&response)?;
        output.flush()?;
    }
}
