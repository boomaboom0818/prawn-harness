#![deny(unsafe_code)]
//! Single-sequence H5 key/value cache. Each row stores K then V as BF16 bits.

pub const WINDOW: usize = 4096;
pub const LAYERS: usize = 30;
pub const ROW_WORDS: usize = 2 * 3 * 128;
pub type Row = [u16; ROW_WORDS];

fn global(layer: usize) -> bool {
    matches!(layer, 5 | 11 | 17 | 23 | 29)
}

pub fn bf16_bytes(tokens: usize) -> Option<usize> {
    let rows = tokens
        .checked_mul(5)?
        .checked_add(25 * tokens.min(WINDOW))?;
    rows.checked_mul(size_of::<Row>())
}

#[derive(Debug, PartialEq)]
pub enum CacheError {
    Full,
    Allocation,
}

/// Use a distinct cache per model, template and conversation.
pub struct Cache {
    limit: usize,
    tokens: Vec<u16>,
    layers: [Vec<Row>; LAYERS],
}

impl Cache {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            tokens: Vec::new(),
            layers: std::array::from_fn(|_| Vec::new()),
        }
    }

    /// Reserve every growing layer before overwriting any existing row.
    pub fn append(&mut self, token: u16, rows: &[Row; LAYERS]) -> Result<(), CacheError> {
        let pos = self.tokens.len();
        if pos >= self.limit {
            return Err(CacheError::Full);
        }
        self.tokens
            .try_reserve(1)
            .map_err(|_| CacheError::Allocation)?;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            if layer.len() == layer.capacity() && (global(i) || pos < WINDOW) {
                let end = if global(i) {
                    self.limit
                } else {
                    self.limit.min(WINDOW)
                };
                layer
                    .try_reserve_exact((end - pos).min(64))
                    .map_err(|_| CacheError::Allocation)?;
            }
        }
        for (i, (layer, row)) in self.layers.iter_mut().zip(rows).enumerate() {
            if global(i) || pos < WINDOW {
                layer.push(*row);
            } else {
                layer[pos % WINDOW] = *row;
            }
        }
        self.tokens.push(token);
        Ok(())
    }

    pub fn get(&self, layer: usize, position: usize) -> Option<&Row> {
        let rows = self.layers.get(layer)?;
        if !(self.tokens.len() - rows.len()..self.tokens.len()).contains(&position) {
            return None;
        }
        rows.get(if global(layer) {
            position
        } else {
            position % WINDOW
        })
    }

    /// Return the number of incoming tokens already represented by retained rows.
    pub fn retain_prefix(&mut self, incoming: &[u16]) -> usize {
        let mut keep = self
            .tokens
            .iter()
            .zip(incoming)
            .take_while(|(a, b)| a == b)
            .count();
        if keep < self.tokens.len() {
            if self.tokens.len() > WINDOW {
                keep = 0;
            }
            self.tokens.truncate(keep);
            for rows in &mut self.layers {
                rows.truncate(keep);
            }
        }
        keep
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        for line in include_str!("../sizes.csv").lines() {
            let (tokens, bytes) = line.split_once(',').unwrap();
            assert_eq!(
                bf16_bytes(tokens.parse().unwrap()),
                Some(bytes.parse().unwrap())
            );
        }
        assert_eq!(bf16_bytes(usize::MAX), None);
    }

    #[test]
    fn rewind_and_replace() {
        let mut cache = Cache::new(3);
        for n in 1..=3 {
            cache.append(n, &[[n; ROW_WORDS]; LAYERS]).unwrap();
        }
        assert_eq!(cache.retain_prefix(&[1, 2, 9]), 2);
        assert!(cache.get(5, 2).is_none());
        cache.append(9, &[[9; ROW_WORDS]; LAYERS]).unwrap();
        assert_eq!(cache.get(0, 2).unwrap()[0], 9);
        assert_eq!(cache.get(29, 2).unwrap()[0], 9);
    }

    #[test]
    fn second_wrap() {
        let mut cache = Cache::new(2 * WINDOW + 1);
        let mut rows = [[0; ROW_WORDS]; LAYERS];
        for n in 0..=2 * WINDOW {
            rows[0][0] = n as u16;
            cache.append(n as u16, &rows).unwrap();
        }
        assert!(cache.get(0, WINDOW).is_none());
        assert_eq!(cache.get(0, WINDOW + 1).unwrap()[0], (WINDOW + 1) as u16);
        assert_eq!(cache.get(0, 2 * WINDOW).unwrap()[0], (2 * WINDOW) as u16);
        assert!(cache.get(29, 0).is_some());
    }

    #[test]
    fn wrap_and_invalidate() {
        let mut cache = Cache::new(WINDOW + 1);
        let mut rows = [[0; ROW_WORDS]; LAYERS];
        let tokens: Vec<u16> = (0..=WINDOW as u16).collect();
        for &n in &tokens {
            for row in &mut rows {
                row[0] = n;
            }
            cache.append(n, &rows).unwrap();
        }
        assert_eq!(cache.append(0, &rows), Err(CacheError::Full));
        assert_eq!(cache.retain_prefix(&tokens), WINDOW + 1);
        for layer in 0..LAYERS {
            assert_eq!(cache.get(layer, 0).is_some(), (layer + 1) % 6 == 0);
            assert_eq!(cache.get(layer, 1).unwrap()[0], 1);
            assert_eq!(cache.get(layer, WINDOW).unwrap()[0], WINDOW as u16);
        }
        assert_eq!(cache.retain_prefix(&tokens[..WINDOW]), 0);
        assert!(cache.get(5, 0).is_none());
    }
}
pub mod cpu;

pub mod gguf;

#[allow(unsafe_code)]
pub mod gpu;

pub mod npu;

#[allow(unsafe_code)]
pub mod npu_ov;

#[allow(unsafe_code)]
pub mod pool;

#[allow(unsafe_code)]
pub mod quant;
