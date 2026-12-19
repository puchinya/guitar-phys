/// Minimal deterministic CBOR reader & writer for soraoto.plugin.v1 control messages.

pub struct CborReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> CborReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn is_eof(&self) -> bool {
        self.pos == self.data.len()
    }

    fn read_byte(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn read_bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        if end > self.data.len() {
            return None;
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Some(slice)
    }

    pub fn read_head(&mut self) -> Option<(u8, u8, u64)> {
        let b = self.read_byte()?;
        let major = b >> 5;
        let ai = b & 31;
        let val = match ai {
            0..=23 => ai as u64,
            24 => self.read_byte()? as u64,
            25 => {
                let s = self.read_bytes(2)?;
                u16::from_be_bytes([s[0], s[1]]) as u64
            }
            26 => {
                let s = self.read_bytes(4)?;
                u32::from_be_bytes([s[0], s[1], s[2], s[3]]) as u64
            }
            27 => {
                let s = self.read_bytes(8)?;
                u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
            }
            _ => return None,
        };
        Some((major, ai, val))
    }

    pub fn read_text(&mut self) -> Option<&'a [u8]> {
        let (major, _, len) = self.read_head()?;
        if major != 3 {
            return None;
        }
        let len = usize::try_from(len).ok()?;
        self.read_bytes(len)
    }

    pub fn read_u32(&mut self) -> Option<u32> {
        let (major, _, v) = self.read_head()?;
        if major != 0 || v > u32::MAX as u64 {
            return None;
        }
        Some(v as u32)
    }

    pub fn read_f64(&mut self) -> Option<f64> {
        let b = self.read_byte()?;
        if b == 0xfb {
            let s = self.read_bytes(8)?;
            let bits = u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
            let val = f64::from_bits(bits);
            if val.is_finite() {
                Some(val)
            } else {
                None
            }
        } else if (b >> 5) == 0 {
            // Also tolerate unsigned integer sample_rate if a host encodes integer Hz
            self.pos -= 1;
            let (_, _, v) = self.read_head()?;
            Some(v as f64)
        } else {
            None
        }
    }

    pub fn skip(&mut self) -> Option<()> {
        let (major, ai, val) = self.read_head()?;
        match major {
            0 | 1 => Some(()),
            2 | 3 => {
                let len = usize::try_from(val).ok()?;
                self.read_bytes(len)?;
                Some(())
            }
            4 => {
                for _ in 0..val {
                    self.skip()?;
                }
                Some(())
            }
            5 => {
                for _ in 0..val {
                    self.skip()?;
                    self.skip()?;
                }
                Some(())
            }
            7 => match ai {
                20 | 21 | 22 | 25 | 26 | 27 => Some(()),
                _ => None,
            },
            _ => None,
        }
    }
}

pub fn parse_configure(data: &[u8]) -> Option<(f64, u32)> {
    let mut r = CborReader::new(data);
    let (major, _, count) = r.read_head()?;
    if major != 5 {
        return None;
    }
    let mut sample_rate: Option<f64> = None;
    let mut max_frames: Option<u32> = None;
    for _ in 0..count {
        let key = r.read_text()?;
        if key == b"sample_rate" {
            sample_rate = Some(r.read_f64()?);
        } else if key == b"max_frames" {
            max_frames = Some(r.read_u32()?);
        } else {
            r.skip()?;
        }
    }
    if !r.is_eof() {
        return None;
    }
    let sr = sample_rate?;
    let mf = max_frames?;
    if sr > 0.0 && sr.is_finite() && mf > 0 {
        Some((sr, mf))
    } else {
        None
    }
}

pub fn parse_u32_field_map(
    data: &[u8],
    key1: &[u8],
    key2: Option<&[u8]>,
) -> Option<(u32, u32)> {
    let mut r = CborReader::new(data);
    let (major, _, count) = r.read_head()?;
    if major != 5 {
        return None;
    }
    let mut v1: Option<u32> = None;
    let mut v2: Option<u32> = if key2.is_none() { Some(0) } else { None };
    for _ in 0..count {
        let key = r.read_text()?;
        if key == key1 {
            v1 = Some(r.read_u32()?);
        } else if let Some(k2) = key2 {
            if key == k2 {
                v2 = Some(r.read_u32()?);
            } else {
                r.skip()?;
            }
        } else {
            r.skip()?;
        }
    }
    if !r.is_eof() {
        return None;
    }
    Some((v1?, v2?))
}

pub struct CborWriter<'a> {
    out: &'a mut [u8],
    pos: usize,
}

impl<'a> CborWriter<'a> {
    pub fn new(out: &'a mut [u8]) -> Self {
        Self { out, pos: 0 }
    }

    pub fn written(&self) -> usize {
        self.pos
    }

    fn push(&mut self, b: u8) -> Option<()> {
        if self.pos >= self.out.len() {
            return None;
        }
        self.out[self.pos] = b;
        self.pos += 1;
        Some(())
    }

    fn push_slice(&mut self, s: &[u8]) -> Option<()> {
        let end = self.pos.checked_add(s.len())?;
        if end > self.out.len() {
            return None;
        }
        self.out[self.pos..end].copy_from_slice(s);
        self.pos = end;
        Some(())
    }

    pub fn put_head(&mut self, major: u8, val: u64) -> Option<()> {
        if val < 24 {
            self.push((major << 5) | (val as u8))
        } else if val <= 0xff {
            self.push((major << 5) | 24)?;
            self.push(val as u8)
        } else if val <= 0xffff {
            self.push((major << 5) | 25)?;
            self.push_slice(&(val as u16).to_be_bytes())
        } else if val <= 0xffff_ffff {
            self.push((major << 5) | 26)?;
            self.push_slice(&(val as u32).to_be_bytes())
        } else {
            self.push((major << 5) | 27)?;
            self.push_slice(&val.to_be_bytes())
        }
    }

    pub fn put_text(&mut self, text: &[u8]) -> Option<()> {
        self.put_head(3, text.len() as u64)?;
        self.push_slice(text)
    }

    pub fn put_f64(&mut self, val: f64) -> Option<()> {
        self.push(0xfb)?;
        let clean = if val == 0.0 { 0.0f64 } else { val };
        self.push_slice(&clean.to_bits().to_be_bytes())
    }
}

pub fn cbor_uint_len(v: u64) -> usize {
    if v < 24 {
        1
    } else if v <= 0xff {
        2
    } else if v <= 0xffff {
        3
    } else if v <= 0xffff_ffff {
        5
    } else {
        9
    }
}

pub fn parameter_snapshot_size(param_ids: &[u32]) -> usize {
    // {"values":[{"parameter_id":id,"value":{"kind":"numeric","normalized":f64}}, ...]}
    let mut n = 1 + 1 + 6 + cbor_uint_len(param_ids.len() as u64);
    for &id in param_ids {
        n += 1 + 1 + 12 + cbor_uint_len(id as u64) + 1 + 5 + 1 + 1 + 4 + 1 + 7 + 1 + 10 + 9;
    }
    n
}

pub fn write_parameter_snapshot(
    out: &mut [u8],
    param_ids: &[u32],
    param_norms: &[f32],
) -> Option<usize> {
    if param_ids.len() != param_norms.len() {
        return None;
    }
    let mut w = CborWriter::new(out);
    w.put_head(5, 1)?;
    w.put_text(b"values")?;
    w.put_head(4, param_ids.len() as u64)?;
    for (&id, &norm) in param_ids.iter().zip(param_norms.iter()) {
        w.put_head(5, 2)?;
        w.put_text(b"parameter_id")?;
        w.put_head(0, id as u64)?;
        w.put_text(b"value")?;
        w.put_head(5, 2)?;
        w.put_text(b"kind")?;
        w.put_text(b"numeric")?;
        w.put_text(b"normalized")?;
        w.put_f64(norm as f64)?;
    }
    Some(w.written())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_configure_and_snapshot() {
        let mut buf = [0u8; 64];
        let mut w = CborWriter::new(&mut buf);
        w.put_head(5, 2).unwrap();
        w.put_text(b"max_frames").unwrap();
        w.put_head(0, 128).unwrap();
        w.put_text(b"sample_rate").unwrap();
        w.put_f64(48000.0).unwrap();
        let len = w.written();

        let (sr, mf) = parse_configure(&buf[..len]).unwrap();
        assert_eq!(sr, 48000.0);
        assert_eq!(mf, 128);

        let ids = [1u32, 2, 26];
        let norms = [0.72f32, 0.0, 0.5];
        let need = parameter_snapshot_size(&ids);
        let mut snap = vec![0u8; need];
        let got = write_parameter_snapshot(&mut snap, &ids, &norms).unwrap();
        assert_eq!(got, need);
    }

    #[test]
    fn test_parse_preset_map() {
        let mut buf = [0u8; 32];
        let mut w = CborWriter::new(&mut buf);
        w.put_head(5, 1).unwrap();
        w.put_text(b"preset_id").unwrap();
        w.put_head(0, 2).unwrap();
        let len = w.written();

        let (pid, _) = parse_u32_field_map(&buf[..len], b"preset_id", None).unwrap();
        assert_eq!(pid, 2);
    }
}
