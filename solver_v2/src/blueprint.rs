//! Blueprint storage: lock-free training state (`TrainingBlueprint`), compact quantized
//! inference blueprint (`InferenceBlueprint`, ~4x smaller), binary serialization, snapshot
//! averaging, and `lines.py`-compatible preflop chart export.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;

use crate::abstraction::CardAbstraction;
use crate::cards::{preflop_class_combos, NUM_PREFLOP_CLASSES};
use crate::config::{SolverConfig, CHIPS_PER_BB};
use crate::json::Json;
use crate::mmap::{default_use_mmap, MmapFile};
use crate::tree::{preflop_action_token, ActionKind, GameTree, NodeKind};

const CKPT_MAGIC: &[u8; 8] = b"SV2CKP01";
const BP_MAGIC: &[u8; 8] = b"SV2BPR01";
const RESCALE_LIMIT: i64 = 1_000_000_000;
const MAX_REGRET: i64 = 1_500_000_000;

/// Atomically write a binary artifact by streaming into `<path>.tmp.<pid>` in the same
/// directory, flushing/closing the file handle, and renaming into place (POSIX-atomic on Linux).
/// Guarantees interrupted runs never leave half-written `.bp`, `.ckpt`, `.bkt`, `.tdt`, or `.tvn`
/// files that resume scripts would mistake for completed artifacts.
pub(crate) fn write_file_atomic<P, F>(path: P, buf_cap: usize, write_fn: F) -> std::io::Result<()>
where
    P: AsRef<Path>,
    F: FnOnce(&mut BufWriter<File>) -> std::io::Result<()>,
{
    let dest = path.as_ref();
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut tmp_os = dest.as_os_str().to_os_string();
    tmp_os.push(format!(".tmp.{}", std::process::id()));
    let tmp_path = std::path::PathBuf::from(tmp_os);

    let res = (|| -> std::io::Result<()> {
        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(buf_cap.max(8192), file);
        write_fn(&mut w)?;
        w.flush()?;
        Ok(())
    })();

    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp_path, dest) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    Ok(())
}

pub struct TrainingBlueprint {
    pub tree: GameTree,
    pub abstraction: CardAbstraction,
    /// Flat cumulative regrets (`int32`, 4 bytes/entry) across all decision nodes & buckets.
    pub regrets: Vec<AtomicI32>,
    /// Flat exact linear-weighted average strategy sums for preflop nodes only (`int64`).
    pub preflop_avg: Vec<AtomicI64>,
    pub iterations: AtomicU64,
    pub discount_steps: AtomicU64,
}

impl TrainingBlueprint {
    pub fn new(config: SolverConfig, abstraction: CardAbstraction) -> Self {
        let tree = GameTree::build(config);
        let n_reg = tree.stats.total_regret_entries as usize;
        let n_avg = tree.stats.preflop_avg_entries as usize;
        let mut regrets = Vec::with_capacity(n_reg);
        regrets.resize_with(n_reg, || AtomicI32::new(0));
        let mut preflop_avg = Vec::with_capacity(n_avg);
        preflop_avg.resize_with(n_avg, || AtomicI64::new(0));
        Self {
            tree,
            abstraction,
            regrets,
            preflop_avg,
            iterations: AtomicU64::new(0),
            discount_steps: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub fn add_regret_clamped(&self, idx: usize, delta: i32) {
        if delta == 0 {
            return;
        }
        let cur = self.regrets[idx].load(Ordering::Relaxed) as i64;
        let next = (cur + delta as i64).clamp(-MAX_REGRET, MAX_REGRET) as i32;
        self.regrets[idx].store(next, Ordering::Relaxed);
    }

    /// Update all explored actions in an infoset together; if any regret exceeds `RESCALE_LIMIT`,
    /// halve the entire infoset's regrets together so Regret Matching ratios stay exact forever
    /// (critical for deep 100bb runs over hundreds of millions of deals).
    #[inline]
    pub fn update_infoset_regrets(
        &self,
        offset: usize,
        num_actions: usize,
        vals: &[f64; 16],
        explored: &[bool; 16],
        node_ev: f64,
    ) {
        let mut next = [0i64; 16];
        let mut overflow = false;
        for a in 0..num_actions {
            let cur = self.regrets[offset + a].load(Ordering::Relaxed) as i64;
            let v = if explored[a] {
                cur + (vals[a] - node_ev).round() as i64
            } else {
                cur
            };
            if v.abs() > RESCALE_LIMIT {
                overflow = true;
            }
            next[a] = v;
        }
        if overflow {
            for a in 0..num_actions {
                let scaled = (next[a] >> 1).clamp(-MAX_REGRET, MAX_REGRET) as i32;
                self.regrets[offset + a].store(scaled, Ordering::Relaxed);
            }
        } else {
            for a in 0..num_actions {
                if explored[a] {
                    self.regrets[offset + a].store(next[a] as i32, Ordering::Relaxed);
                }
            }
        }
    }

    #[inline(always)]
    pub fn regret_matching(&self, offset: usize, num_actions: usize, out: &mut [f32; 16]) {
        let mut sum = 0.0f32;
        for a in 0..num_actions {
            let r = self.regrets[offset + a].load(Ordering::Relaxed);
            let pos = if r > 0 { r as f32 } else { 0.0 };
            out[a] = pos;
            sum += pos;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for a in 0..num_actions {
                out[a] *= inv;
            }
        } else {
            let u = 1.0 / (num_actions as f32);
            for a in 0..num_actions {
                out[a] = u;
            }
        }
    }

    /// Apply Discounted CFR (DCFR: alpha=1.5, beta=0.5, gamma=2.0) across regrets and preflop avg.
    /// Positive regrets decay slowly (`d^1.5 / (d^1.5 + 1)`), negative regrets decay faster
    /// (`d^0.5 / (d^0.5 + 1)`) to escape early MCCFR exploration noise while preserving Pluribus
    /// negative-regret pruning, and preflop average sums use quadratic `(d / (d + 1))^2` weighting.
    /// Called between parallel batches (single-threaded synchronization point, race-free).
    pub fn apply_linear_discount(&self, num_threads: usize) {
        let d = (self.discount_steps.fetch_add(1, Ordering::Relaxed) + 1) as f64;
        let da = d.powf(1.5);
        let pos_factor = da / (da + 1.0);
        let db = d.sqrt();
        let neg_factor = db / (db + 1.0);
        let lin = d / (d + 1.0);
        let avg_factor = lin * lin;
        let nt = num_threads.max(1);
        let n = self.regrets.len();
        let chunk = (n + nt - 1) / nt;
        std::thread::scope(|s| {
            for slice in self.regrets.chunks(chunk.max(1)) {
                s.spawn(move || {
                    for cell in slice {
                        let v = cell.load(Ordering::Relaxed);
                        if v > 0 {
                            cell.store(((v as f64) * pos_factor).round() as i32, Ordering::Relaxed);
                        } else if v < 0 {
                            cell.store(((v as f64) * neg_factor).round() as i32, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        for cell in &self.preflop_avg {
            let v = cell.load(Ordering::Relaxed);
            if v != 0 {
                cell.store(((v as f64) * avg_factor).round() as i64, Ordering::Relaxed);
            }
        }
    }

    /// Compute quantized postflop strategies for all `nb` buckets of a single decision node
    /// into `dst[..nb * na]` with zero heap allocations and one linear pass over regrets.
    ///
    /// During MCCFR training, unvisited infosets (`all regrets == 0`) start uniform for
    /// exploration. At inference time, exporting uniform `[25% check, ..., 25% ALL-IN]` on
    /// unvisited deep river nodes would poison depth-limited search continuations. Instead:
    ///   1. If `(node_id, bucket)` was visited (`any regret != 0`), use learned regret-matching
    ///      (falling back to `argmax(regret)` if all regrets are non-positive).
    ///   2. Otherwise, borrow the learned strategy from the nearest visited bucket within `±15`
    ///      at the same node (buckets are strictly ordered by ascending mean equity `0..nb-1`).
    ///   3. If no nearby bucket was visited, emit a conservative strength-calibrated baseline
    ///      without random multi-pot all-in jams.
    fn fill_postflop_node_quantized(
        &self,
        node_id: u32,
        data_offset: usize,
        na: usize,
        nb: usize,
        dst: &mut [u8],
    ) {
        let mut visited_stack = [false; 512];
        let mut visited_vec = Vec::new();
        let visited: &mut [bool] = if nb <= 512 {
            &mut visited_stack[..nb]
        } else {
            visited_vec.resize(nb, false);
            &mut visited_vec[..nb]
        };

        let mut probs = [0.0f32; 16];
        let mut any_visited = false;
        let mut all_visited = true;

        // Pass 1: single linear scan over this node's regrets, quantizing every visited bucket.
        for b in 0..nb {
            let off = data_offset + b * na;
            let mut any_nz = false;
            let mut sum_pos = 0.0f32;
            let mut best_a = 0usize;
            let mut best_r = i32::MIN;
            for a in 0..na {
                let r = self.regrets[off + a].load(Ordering::Relaxed);
                if r != 0 {
                    any_nz = true;
                }
                if r > best_r {
                    best_r = r;
                    best_a = a;
                }
                let pos = if r > 0 { r as f32 } else { 0.0 };
                probs[a] = pos;
                sum_pos += pos;
            }
            if any_nz {
                visited[b] = true;
                any_visited = true;
                if sum_pos > 0.0 {
                    let inv = 1.0 / sum_pos;
                    for a in 0..na {
                        probs[a] *= inv;
                    }
                } else {
                    for a in 0..na {
                        probs[a] = if a == best_a { 1.0 } else { 0.0 };
                    }
                }
                quantize_probs(&probs[..na], &mut dst[b * na..(b + 1) * na]);
            } else {
                all_visited = false;
            }
        }
        if all_visited {
            return;
        }

        // Precompute the 3 strength-tier fallback policies once per node (stack-only, zero alloc).
        let acts = self.tree.node_actions(node_id);
        let idx_check = acts.iter().position(|a| a.kind == ActionKind::Check);
        let idx_fold = acts.iter().position(|a| a.kind == ActionKind::Fold);
        let idx_call = acts.iter().position(|a| a.kind == ActionKind::Call);
        let idx_allin = acts.iter().position(|a| a.kind == ActionKind::AllIn);
        let mut small_b: Option<(usize, f32)> = None;
        let mut med_b: Option<(usize, f32)> = None;
        for (i, a) in acts.iter().enumerate() {
            if matches!(a.kind, ActionKind::Bet | ActionKind::Raise) {
                if small_b.map_or(true, |(_, p)| a.pot_pct < p) {
                    small_b = Some((i, a.pot_pct));
                }
                let d_med = (a.pot_pct - 70.0).abs();
                if med_b.map_or(true, |(_, dp)| d_med < dp) {
                    med_b = Some((i, d_med));
                }
            }
        }
        let small_bi = small_b.map(|(i, _)| i);
        let med_bi = med_b.map(|(i, _)| i);

        let (node_pot, node_to_call) = match self.tree.nodes[node_id as usize] {
            NodeKind::Decision { pot, to_call, .. } => (pot.max(1) as f32, to_call.max(0) as f32),
            _ => (1.0, 0.0),
        };
        let pot_odds = if node_to_call > 0.0 {
            node_to_call / (node_pot + node_to_call)
        } else {
            0.0
        };
        // Pot-odds & MDF-calibrated defense thresholds: prevent unvisited deep River nodes from
        // over-calling overbets/shoves (which otherwise causes Turn monsters to flat-call 100%).
        let call_th = (pot_odds * 1.15 + 0.16).clamp(0.36, 0.78);
        let value_th = (call_th + 0.20).clamp(0.78, 0.90);
        let mid_call_p = if pot_odds >= 0.45 { 0.50f32 } else { 0.75f32 };

        let make_fallback = |tier: u8, out_q: &mut [u8; 16]| {
            let mut p = [0.0f32; 16];
            if let Some(ci) = idx_check {
                match tier {
                    2 => {
                        if let Some(mb) = med_bi {
                            p[mb] = 0.65;
                            if let Some(sb) = small_bi {
                                p[sb] += 0.15;
                            }
                            p[ci] = 0.20;
                        } else if let Some(ai) = idx_allin {
                            p[ai] = 0.50;
                            p[ci] = 0.50;
                        } else {
                            p[ci] = 1.0;
                        }
                    }
                    1 => {
                        if let Some(sb) = small_bi {
                            p[ci] = 0.85;
                            p[sb] = 0.15;
                        } else {
                            p[ci] = 1.0;
                        }
                    }
                    _ => {
                        if let Some(mb) = med_bi.or(small_bi) {
                            p[ci] = 0.92;
                            p[mb] = 0.08;
                        } else {
                            p[ci] = 1.0;
                        }
                    }
                }
            } else if let Some(fi) = idx_fold {
                let call_like = idx_call.or(idx_allin);
                match tier {
                    0 => {
                        p[fi] = 0.96;
                        if let Some(ci) = call_like {
                            p[ci] = 0.04;
                        } else {
                            p[fi] = 1.0;
                        }
                    }
                    1 => {
                        if let Some(ci) = call_like {
                            p[ci] = mid_call_p;
                            p[fi] = 1.0 - mid_call_p;
                        } else {
                            p[fi] = 1.0;
                        }
                    }
                    _ => {
                        if let Some(ci) = idx_call {
                            if let Some(ri) = small_bi {
                                p[ci] = 0.55;
                                p[ri] = 0.40;
                                if let Some(ai) = idx_allin {
                                    p[ai] = 0.05;
                                } else {
                                    p[ci] += 0.05;
                                }
                            } else if let Some(ai) = idx_allin {
                                p[ci] = 0.75;
                                p[ai] = 0.25;
                            } else {
                                p[ci] = 1.0;
                            }
                        } else if let Some(ai) = idx_allin {
                            p[ai] = 0.85;
                            p[fi] = 0.15;
                        } else {
                            p[fi] = 1.0;
                        }
                    }
                }
            } else {
                let u = 1.0 / (na as f32);
                for a in 0..na {
                    p[a] = u;
                }
            }
            quantize_probs(&p[..na], &mut out_q[..na]);
        };

        let mut fb_q = [[0u8; 16]; 3];
        make_fallback(0, &mut fb_q[0]);
        make_fallback(1, &mut fb_q[1]);
        make_fallback(2, &mut fb_q[2]);
        let is_check_node = idx_check.is_some();
        let inv_nb = 1.0 / (nb.max(1) as f32);
        let max_d = (nb / 12).max(15).min(nb);

        // Pass 2: fill unvisited buckets from nearest visited neighbor or precomputed fallback.
        for b in 0..nb {
            if visited[b] {
                continue;
            }
            if any_visited {
                let mut src_b = None;
                for d in 1..=max_d {
                    if b >= d && visited[b - d] {
                        src_b = Some(b - d);
                        break;
                    }
                    if b + d < nb && visited[b + d] {
                        src_b = Some(b + d);
                        break;
                    }
                }
                if let Some(sb) = src_b {
                    let s_off = sb * na;
                    let d_off = b * na;
                    for a in 0..na {
                        dst[d_off + a] = dst[s_off + a];
                    }
                    continue;
                }
            }
            let s = (b as f32 + 0.5) * inv_nb;
            let tier = if is_check_node {
                if s >= 0.85 { 2 } else if s >= 0.45 { 1 } else { 0 }
            } else if s >= value_th {
                2
            } else if s >= call_th {
                1
            } else {
                0
            };
            dst[b * na..(b + 1) * na].copy_from_slice(&fb_q[tier][..na]);
        }
    }

    /// Stream current training state directly to a `.bp` inference file with ~0 extra RAM
    /// (avoids cloning `GameTree` or allocating a multi-GB policy buffer alongside training regrets).
    pub fn save_inference_streaming<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        write_file_atomic(path, 1 << 20, |w| {
            w.write_all(BP_MAGIC)?;
            let cfg_str = self.tree.config.to_json().to_string_compact();
            let cfg_bytes = cfg_str.as_bytes();
            w.write_all(&(cfg_bytes.len() as u32).to_le_bytes())?;
            w.write_all(cfg_bytes)?;
            w.write_all(&self.iterations.load(Ordering::Relaxed).to_le_bytes())?;
            w.write_all(&(self.regrets.len() as u64).to_le_bytes())?;
            w.write_all(&(self.preflop_avg.len() as u64).to_le_bytes())?;

            // Pass 1: stream quantized `u8` policy in exact `data_offset` order (tree nodes are
            // allocated sequentially in `data_offset` order!).
            let mut preflop_exact = vec![0.0f32; self.preflop_avg.len()];
            let mut probs = [0.0f32; 16];
            let mut qbuf = [0u8; 16];
            let mut node_qbuf: Vec<u8> = Vec::with_capacity(4096);
            let mut expected_off = 0u64;

            for (nid, node) in self.tree.nodes.iter().enumerate() {
                if let NodeKind::Decision {
                    street,
                    num_actions,
                    data_offset,
                    preflop_avg_offset,
                    ..
                } = *node
                {
                    debug_assert_eq!(data_offset, expected_off);
                    let na = num_actions as usize;
                    let nb = self.abstraction.num_buckets(street as usize);
                    if street > 0 {
                        node_qbuf.resize(nb * na, 0);
                        self.fill_postflop_node_quantized(
                            nid as u32,
                            data_offset as usize,
                            na,
                            nb,
                            &mut node_qbuf,
                        );
                        w.write_all(&node_qbuf)?;
                    } else {
                        for b in 0..nb {
                            let doff = data_offset as usize + b * na;
                            if preflop_avg_offset != u64::MAX {
                                let poff = preflop_avg_offset as usize + b * na;
                                let mut sum = 0.0f64;
                                for a in 0..na {
                                    let v = self.preflop_avg[poff + a].load(Ordering::Relaxed).max(0) as f64;
                                    probs[a] = v as f32;
                                    sum += v;
                                }
                                if sum > 0.0 {
                                    for a in 0..na {
                                        probs[a] = (probs[a] as f64 / sum) as f32;
                                    }
                                } else {
                                    self.regret_matching(doff, na, &mut probs);
                                }
                                for a in 0..na {
                                    preflop_exact[poff + a] = probs[a];
                                }
                            } else {
                                self.regret_matching(doff, na, &mut probs);
                            }
                            quantize_probs(&probs[..na], &mut qbuf[..na]);
                            w.write_all(&qbuf[..na])?;
                        }
                    }
                    expected_off += (nb * na) as u64;
                }
            }
            debug_assert_eq!(expected_off as usize, self.regrets.len());

            // Pass 2: write exact float32 preflop average strategies.
            for &v in &preflop_exact {
                w.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        })
    }

    /// Export current state to a compact quantized `InferenceBlueprint`.
    pub fn to_inference(&self) -> InferenceBlueprint {
        let n_pol = self.regrets.len();
        let mut policy = vec![0u8; n_pol];
        let mut preflop_exact = vec![0.0f32; self.preflop_avg.len()];

        for (nid, node) in self.tree.nodes.iter().enumerate() {
            if let NodeKind::Decision {
                street,
                num_actions,
                data_offset,
                preflop_avg_offset,
                ..
            } = *node
            {
                let na = num_actions as usize;
                let nb = self.abstraction.num_buckets(street as usize);
                if street > 0 {
                    let doff = data_offset as usize;
                    self.fill_postflop_node_quantized(
                        nid as u32,
                        doff,
                        na,
                        nb,
                        &mut policy[doff..doff + nb * na],
                    );
                } else {
                    let mut probs = [0.0f32; 16];
                    for b in 0..nb {
                        let doff = data_offset as usize + b * na;
                        if preflop_avg_offset != u64::MAX {
                            let poff = preflop_avg_offset as usize + b * na;
                            let mut sum = 0.0f64;
                            for a in 0..na {
                                let v = self.preflop_avg[poff + a].load(Ordering::Relaxed).max(0) as f64;
                                probs[a] = v as f32;
                                sum += v;
                            }
                            if sum > 0.0 {
                                for a in 0..na {
                                    probs[a] = (probs[a] as f64 / sum) as f32;
                                }
                            } else {
                                self.regret_matching(doff, na, &mut probs);
                            }
                            for a in 0..na {
                                preflop_exact[poff + a] = probs[a];
                            }
                        } else {
                            self.regret_matching(doff, na, &mut probs);
                        }
                        quantize_probs(&probs[..na], &mut policy[doff..doff + na]);
                    }
                }
            }
        }

        // Rebuild lightweight abstraction clone (sharing centroids, fresh caches).
        let cfg = self.tree.config.clone();
        let tree = GameTree::build(cfg);
        let abs = clone_abstraction(&self.abstraction);
        InferenceBlueprint {
            tree,
            abstraction: abs,
            policy: PolicyData::Owned(policy),
            preflop_exact: PreflopExactData::Owned(preflop_exact),
            iterations: self.iterations.load(Ordering::Relaxed),
        }
    }

    pub fn save_checkpoint<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        write_file_atomic(path, 1 << 20, |w| {
            w.write_all(CKPT_MAGIC)?;
            let cfg_str = self.tree.config.to_json().to_string_compact();
            let cfg_bytes = cfg_str.as_bytes();
            w.write_all(&(cfg_bytes.len() as u32).to_le_bytes())?;
            w.write_all(cfg_bytes)?;
            w.write_all(&self.iterations.load(Ordering::Relaxed).to_le_bytes())?;
            w.write_all(&self.discount_steps.load(Ordering::Relaxed).to_le_bytes())?;
            w.write_all(&(self.regrets.len() as u64).to_le_bytes())?;
            w.write_all(&(self.preflop_avg.len() as u64).to_le_bytes())?;
            const CHUNK: usize = 262_144; // 1 MB of i32s
            let mut buf = vec![0u8; CHUNK * 4];
            for slice in self.regrets.chunks(CHUNK) {
                for (i, cell) in slice.iter().enumerate() {
                    buf[i * 4..(i + 1) * 4].copy_from_slice(&cell.load(Ordering::Relaxed).to_le_bytes());
                }
                w.write_all(&buf[..slice.len() * 4])?;
            }
            let mut buf8 = vec![0u8; 65_536 * 8];
            for slice in self.preflop_avg.chunks(65_536) {
                for (i, cell) in slice.iter().enumerate() {
                    buf8[i * 8..(i + 1) * 8].copy_from_slice(&cell.load(Ordering::Relaxed).to_le_bytes());
                }
                w.write_all(&buf8[..slice.len() * 8])?;
            }
            Ok(())
        })
    }

    pub fn load_checkpoint<P: AsRef<Path>>(
        path: P,
        abstraction: CardAbstraction,
    ) -> Result<Self, String> {
        let mut r = BufReader::with_capacity(1 << 20, File::open(path).map_err(|e| e.to_string())?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != CKPT_MAGIC {
            return Err("invalid checkpoint magic".into());
        }
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b4).map_err(|e| e.to_string())?;
        let cfg_len = u32::from_le_bytes(b4) as usize;
        let mut cfg_bytes = vec![0u8; cfg_len];
        r.read_exact(&mut cfg_bytes).map_err(|e| e.to_string())?;
        let cfg_str = String::from_utf8(cfg_bytes).map_err(|e| e.to_string())?;
        let cfg = SolverConfig::from_json(&Json::parse(&cfg_str)?)?;

        r.read_exact(&mut b8).map_err(|e| e.to_string())?;
        let iterations = u64::from_le_bytes(b8);
        r.read_exact(&mut b8).map_err(|e| e.to_string())?;
        let discount_steps = u64::from_le_bytes(b8);
        r.read_exact(&mut b8).map_err(|e| e.to_string())?;
        let n_reg = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b8).map_err(|e| e.to_string())?;
        let n_avg = u64::from_le_bytes(b8) as usize;

        let bp = Self::new(cfg, abstraction);
        if bp.abstraction.flop_buckets != bp.tree.config.flop_buckets
            || bp.abstraction.turn_buckets != bp.tree.config.turn_buckets
            || bp.abstraction.river_buckets != bp.tree.config.river_buckets
        {
            return Err(format!(
                "bucket count mismatch: buckets file has ({}/{}/{}), checkpoint expects ({}/{}/{})",
                bp.abstraction.flop_buckets,
                bp.abstraction.turn_buckets,
                bp.abstraction.river_buckets,
                bp.tree.config.flop_buckets,
                bp.tree.config.turn_buckets,
                bp.tree.config.river_buckets,
            ));
        }
        if bp.regrets.len() != n_reg || bp.preflop_avg.len() != n_avg {
            return Err(format!(
                "checkpoint shape mismatch: got ({}, {}), expected ({}, {})",
                n_reg,
                n_avg,
                bp.regrets.len(),
                bp.preflop_avg.len()
            ));
        }
        bp.iterations.store(iterations, Ordering::Relaxed);
        bp.discount_steps.store(discount_steps, Ordering::Relaxed);
        const CHUNK: usize = 262_144; // 1 MB of i32s
        let mut buf = vec![0u8; CHUNK * 4];
        for slice in bp.regrets.chunks(CHUNK) {
            let bytes = slice.len() * 4;
            r.read_exact(&mut buf[..bytes]).map_err(|e| e.to_string())?;
            for (i, cell) in slice.iter().enumerate() {
                let v = i32::from_le_bytes([
                    buf[i * 4],
                    buf[i * 4 + 1],
                    buf[i * 4 + 2],
                    buf[i * 4 + 3],
                ]);
                cell.store(v, Ordering::Relaxed);
            }
        }
        let mut buf8 = vec![0u8; 65_536 * 8];
        for slice in bp.preflop_avg.chunks(65_536) {
            let bytes = slice.len() * 8;
            r.read_exact(&mut buf8[..bytes]).map_err(|e| e.to_string())?;
            for (i, cell) in slice.iter().enumerate() {
                let v = i64::from_le_bytes([
                    buf8[i * 8],
                    buf8[i * 8 + 1],
                    buf8[i * 8 + 2],
                    buf8[i * 8 + 3],
                    buf8[i * 8 + 4],
                    buf8[i * 8 + 5],
                    buf8[i * 8 + 6],
                    buf8[i * 8 + 7],
                ]);
                cell.store(v, Ordering::Relaxed);
            }
        }
        Ok(bp)
    }
}

#[inline]
fn quantize_probs(probs: &[f32], out: &mut [u8]) {
    let mut sum = 0u32;
    let mut max_i = 0usize;
    let mut max_p = -1.0f32;
    for (i, &p) in probs.iter().enumerate() {
        if p > max_p {
            max_p = p;
            max_i = i;
        }
        let q = (p.clamp(0.0, 1.0) * 255.0).round() as u8;
        out[i] = q;
        sum += q as u32;
    }
    if sum == 0 && !out.is_empty() {
        out[max_i] = 255;
    }
}

fn clone_abstraction(src: &CardAbstraction) -> CardAbstraction {
    src.clone_fresh_caches()
}

/// Backing store for quantized (`u8`) blueprint policy entries: either heap-owned or
/// zero-copy OS memory-mapped (`MmapFile`) directly from the `.bp` file on SSD.
pub enum PolicyData {
    Owned(Vec<u8>),
    Mapped {
        mmap: Arc<MmapFile>,
        offset: usize,
        len: usize,
    },
}

impl PolicyData {
    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            PolicyData::Owned(v) => v.as_slice(),
            PolicyData::Mapped { mmap, offset, len } => &mmap.as_slice()[*offset..*offset + *len],
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            PolicyData::Owned(v) => v.len(),
            PolicyData::Mapped { len, .. } => *len,
        }
    }

    #[inline(always)]
    pub fn is_mapped(&self) -> bool {
        matches!(self, PolicyData::Mapped { .. })
    }
}

/// Backing store for exact `f32` preflop average strategies: either heap-owned or read
/// on-demand from the same memory-mapped `.bp` file via unaligned little-endian decode.
pub enum PreflopExactData {
    Owned(Vec<f32>),
    Mapped {
        mmap: Arc<MmapFile>,
        offset: usize,
        len: usize,
    },
}

impl PreflopExactData {
    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            PreflopExactData::Owned(v) => v.len(),
            PreflopExactData::Mapped { len, .. } => *len,
        }
    }

    #[inline(always)]
    pub fn get(&self, idx: usize) -> f32 {
        match self {
            PreflopExactData::Owned(v) => v[idx],
            PreflopExactData::Mapped { mmap, offset, .. } => {
                let s = mmap.as_slice();
                let o = *offset + idx * 4;
                f32::from_le_bytes([s[o], s[o + 1], s[o + 2], s[o + 3]])
            }
        }
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> std::io::Result<()> {
        match self {
            PreflopExactData::Owned(v) => {
                for &x in v {
                    w.write_all(&x.to_le_bytes())?;
                }
                Ok(())
            }
            PreflopExactData::Mapped { mmap, offset, len } => {
                w.write_all(&mmap.as_slice()[*offset..*offset + *len * 4])
            }
        }
    }
}

/// Compact read-only blueprint used during live real-time play & depth-limited search.
pub struct InferenceBlueprint {
    pub tree: GameTree,
    pub abstraction: CardAbstraction,
    /// Quantized strategies (`u8`, 1 byte/entry) across all nodes & buckets.
    pub policy: PolicyData,
    /// Exact float32 preflop average strategies.
    pub preflop_exact: PreflopExactData,
    pub iterations: u64,
}

impl InferenceBlueprint {
    #[inline(always)]
    pub fn is_mapped(&self) -> bool {
        self.policy.is_mapped()
    }

    /// Read normalized probabilities for `(node_id, bucket)` into `out[..num_actions]`.
    #[inline]
    pub fn strategy(&self, node_id: u32, bucket: usize, out: &mut [f32; 16]) -> usize {
        if let NodeKind::Decision {
            street,
            num_actions,
            data_offset,
            preflop_avg_offset,
            ..
        } = self.tree.nodes[node_id as usize]
        {
            let na = num_actions as usize;
            if street == 0 && preflop_avg_offset != u64::MAX {
                let off = preflop_avg_offset as usize + bucket * na;
                let mut s = 0.0f32;
                for a in 0..na {
                    out[a] = self.preflop_exact.get(off + a);
                    s += out[a];
                }
                if s > 0.0 {
                    let inv = 1.0 / s;
                    for a in 0..na {
                        out[a] *= inv;
                    }
                    return na;
                }
            }
            let pol = self.policy.as_slice();
            let off = data_offset as usize + bucket * na;
            let mut sum = 0u32;
            for a in 0..na {
                sum += pol[off + a] as u32;
            }
            if sum > 0 {
                let inv = 1.0 / (sum as f32);
                for a in 0..na {
                    out[a] = (pol[off + a] as f32) * inv;
                }
            } else {
                let u = 1.0 / (na as f32);
                for a in 0..na {
                    out[a] = u;
                }
            }
            na
        } else {
            0
        }
    }

    /// Biased blueprint strategy for Pluribus k-continuations:
    ///   k = 0: unmodified blueprint
    ///   k = 1: fold-biased (5x weight on fold actions)
    ///   k = 2: call/check-biased (5x weight on check/call actions)
    ///   k = 3: raise/bet-biased (5x weight on bet/raise/allin actions)
    #[inline]
    pub fn biased_strategy(&self, node_id: u32, bucket: usize, k: usize, out: &mut [f32; 16]) -> usize {
        let na = self.strategy(node_id, bucket, out);
        if k == 0 || na <= 1 {
            return na;
        }
        let target_group = (k - 1) as u8; // 0=fold, 1=call/check, 2=bet/raise/allin
        let acts = self.tree.node_actions(node_id);
        let mut sum = 0.0f32;
        for a in 0..na {
            if acts[a].kind.continuation_group() == target_group {
                out[a] *= 5.0;
            }
            sum += out[a];
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for a in 0..na {
                out[a] *= inv;
            }
        }
        na
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        write_file_atomic(path, 1 << 20, |w| {
            w.write_all(BP_MAGIC)?;
            let cfg_str = self.tree.config.to_json().to_string_compact();
            let cfg_bytes = cfg_str.as_bytes();
            w.write_all(&(cfg_bytes.len() as u32).to_le_bytes())?;
            w.write_all(cfg_bytes)?;
            w.write_all(&self.iterations.to_le_bytes())?;
            w.write_all(&(self.policy.len() as u64).to_le_bytes())?;
            w.write_all(&(self.preflop_exact.len() as u64).to_le_bytes())?;
            w.write_all(self.policy.as_slice())?;
            self.preflop_exact.write_to(w)?;
            Ok(())
        })
    }

    pub fn load<P: AsRef<Path>>(path: P, abstraction: CardAbstraction) -> Result<Self, String> {
        Self::load_with_options(path, abstraction, default_use_mmap())
    }

    pub fn load_with_options<P: AsRef<Path>>(
        path: P,
        abstraction: CardAbstraction,
        use_mmap: bool,
    ) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let mut r = BufReader::new(File::open(path_ref).map_err(|e| e.to_string())?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != BP_MAGIC {
            return Err("invalid blueprint file magic".into());
        }
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b4).map_err(|e| e.to_string())?;
        let cfg_len = u32::from_le_bytes(b4) as usize;
        let mut cfg_bytes = vec![0u8; cfg_len];
        r.read_exact(&mut cfg_bytes).map_err(|e| e.to_string())?;
        let cfg_str = String::from_utf8(cfg_bytes).map_err(|e| e.to_string())?;
        let cfg = SolverConfig::from_json(&Json::parse(&cfg_str)?)?;

        r.read_exact(&mut b8).map_err(|e| e.to_string())?;
        let iterations = u64::from_le_bytes(b8);
        r.read_exact(&mut b8).map_err(|e| e.to_string())?;
        let n_pol = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b8).map_err(|e| e.to_string())?;
        let n_pre = u64::from_le_bytes(b8) as usize;

        let tree = GameTree::build(cfg);
        if abstraction.flop_buckets != tree.config.flop_buckets
            || abstraction.turn_buckets != tree.config.turn_buckets
            || abstraction.river_buckets != tree.config.river_buckets
        {
            return Err(format!(
                "bucket count mismatch: buckets file has ({}/{}/{}), blueprint expects ({}/{}/{})",
                abstraction.flop_buckets,
                abstraction.turn_buckets,
                abstraction.river_buckets,
                tree.config.flop_buckets,
                tree.config.turn_buckets,
                tree.config.river_buckets,
            ));
        }
        if tree.stats.total_regret_entries as usize != n_pol
            || tree.stats.preflop_avg_entries as usize != n_pre
        {
            return Err("blueprint tree shape mismatch".into());
        }

        let policy_offset = 8 + 4 + cfg_len + 24;
        let pre_bytes = n_pre
            .checked_mul(4)
            .ok_or_else(|| "blueprint preflop_exact size overflow".to_string())?;
        let pre_offset = policy_offset
            .checked_add(n_pol)
            .ok_or_else(|| "blueprint policy offset overflow".to_string())?;
        let min_file_len = pre_offset
            .checked_add(pre_bytes)
            .ok_or_else(|| "blueprint file length overflow".to_string())?;

        if use_mmap {
            // Release buffered reader before opening share-read mmap handle on Windows.
            drop(r);
            if let Ok(mm) = MmapFile::open(path_ref) {
                if mm.len() < min_file_len {
                    return Err(format!(
                        "truncated blueprint file: got {} bytes, expected at least {}",
                        mm.len(),
                        min_file_len
                    ));
                }
                let arc = Arc::new(mm);
                return Ok(Self {
                    tree,
                    abstraction,
                    policy: PolicyData::Mapped {
                        mmap: Arc::clone(&arc),
                        offset: policy_offset,
                        len: n_pol,
                    },
                    preflop_exact: PreflopExactData::Mapped {
                        mmap: arc,
                        offset: pre_offset,
                        len: n_pre,
                    },
                    iterations,
                });
            }
            // Fallback to heap read if mmap isn't supported on this filesystem.
            r = BufReader::new(File::open(path_ref).map_err(|e| e.to_string())?);
            let mut skip = vec![0u8; policy_offset];
            r.read_exact(&mut skip).map_err(|e| e.to_string())?;
        }

        let mut policy = vec![0u8; n_pol];
        r.read_exact(&mut policy).map_err(|e| e.to_string())?;
        let mut preflop_exact = vec![0.0f32; n_pre];
        for v in &mut preflop_exact {
            r.read_exact(&mut b4).map_err(|e| e.to_string())?;
            *v = f32::from_le_bytes(b4);
        }

        Ok(Self {
            tree,
            abstraction,
            policy: PolicyData::Owned(policy),
            preflop_exact: PreflopExactData::Owned(preflop_exact),
            iterations,
        })
    }

    /// Average multiple `.bp` snapshot files into a single smoothed `.bp` file in a streaming
    /// pass (~4 MB RAM regardless of blueprint size, safe for 100+ GB server blueprints).
    pub fn average_snapshots_streaming<P: AsRef<Path>>(
        paths: &[P],
        out_path: P,
    ) -> Result<(), String> {
        if paths.is_empty() {
            return Err("no snapshots provided".into());
        }
        struct SnapHeader {
            reader: BufReader<File>,
            cfg_bytes: Vec<u8>,
            iterations: u64,
            n_pol: u64,
            n_pre: u64,
        }
        let mut snaps = Vec::with_capacity(paths.len());
        for p in paths {
            let mut r = BufReader::with_capacity(1 << 18, File::open(p).map_err(|e| e.to_string())?);
            let mut magic = [0u8; 8];
            r.read_exact(&mut magic).map_err(|e| e.to_string())?;
            if &magic != BP_MAGIC {
                return Err("invalid snapshot magic".into());
            }
            let mut b4 = [0u8; 4];
            let mut b8 = [0u8; 8];
            r.read_exact(&mut b4).map_err(|e| e.to_string())?;
            let cfg_len = u32::from_le_bytes(b4) as usize;
            let mut cfg_bytes = vec![0u8; cfg_len];
            r.read_exact(&mut cfg_bytes).map_err(|e| e.to_string())?;
            r.read_exact(&mut b8).map_err(|e| e.to_string())?;
            let iterations = u64::from_le_bytes(b8);
            r.read_exact(&mut b8).map_err(|e| e.to_string())?;
            let n_pol = u64::from_le_bytes(b8);
            r.read_exact(&mut b8).map_err(|e| e.to_string())?;
            let n_pre = u64::from_le_bytes(b8);
            snaps.push(SnapHeader {
                reader: r,
                cfg_bytes,
                iterations,
                n_pol,
                n_pre,
            });
        }
        let n_pol = snaps[0].n_pol;
        let n_pre = snaps[0].n_pre;
        let max_iter = snaps.iter().map(|s| s.iterations).max().unwrap_or(0);
        for s in &snaps[1..] {
            if s.n_pol != n_pol || s.n_pre != n_pre {
                return Err("snapshot size mismatch".into());
            }
        }

        let k = snaps.len() as f64;
        write_file_atomic(out_path, 1 << 20, |w| {
            w.write_all(BP_MAGIC)?;
            w.write_all(&(snaps[0].cfg_bytes.len() as u32).to_le_bytes())?;
            w.write_all(&snaps[0].cfg_bytes)?;
            w.write_all(&max_iter.to_le_bytes())?;
            w.write_all(&n_pol.to_le_bytes())?;
            w.write_all(&n_pre.to_le_bytes())?;

            const CHUNK: usize = 1 << 20; // 1 MB chunk
            let mut buf = vec![0u8; CHUNK];
            let mut sum = vec![0u32; CHUNK];
            let mut out_b = vec![0u8; CHUNK];
            let mut rem = n_pol as usize;
            while rem > 0 {
                let take = rem.min(CHUNK);
                sum[..take].fill(0);
                for s in &mut snaps {
                    s.reader.read_exact(&mut buf[..take])?;
                    for i in 0..take {
                        sum[i] += buf[i] as u32;
                    }
                }
                for i in 0..take {
                    out_b[i] = (sum[i] as f64 / k).round() as u8;
                }
                w.write_all(&out_b[..take])?;
                rem -= take;
            }

            // Stream float32 preflop exact strategies
            let mut b4 = [0u8; 4];
            for _ in 0..n_pre {
                let mut acc = 0.0f64;
                for s in &mut snaps {
                    s.reader.read_exact(&mut b4)?;
                    acc += f32::from_le_bytes(b4) as f64;
                }
                let avg = (acc / k) as f32;
                w.write_all(&avg.to_le_bytes())?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())
    }

    /// Average multiple `.bp` snapshot files into a single smoothed `.bp` file (Pluribus postflop averaging).
    pub fn average_snapshots<P: AsRef<Path>>(
        paths: &[P],
        abstraction: CardAbstraction,
        out_path: P,
    ) -> Result<(), String> {
        if paths.is_empty() {
            return Err("no snapshots provided".into());
        }
        let first = Self::load(&paths[0], clone_abstraction(&abstraction))?;
        let mut pol_sum = vec![0u32; first.policy.len()];
        let mut pre_sum = vec![0.0f64; first.preflop_exact.len()];
        let mut max_iter = first.iterations;
        for (i, &v) in first.policy.as_slice().iter().enumerate() {
            pol_sum[i] += v as u32;
        }
        for i in 0..first.preflop_exact.len() {
            pre_sum[i] += first.preflop_exact.get(i) as f64;
        }
        for p in &paths[1..] {
            let cur = Self::load(p, clone_abstraction(&abstraction))?;
            if cur.policy.len() != pol_sum.len() || cur.preflop_exact.len() != pre_sum.len() {
                return Err("snapshot size mismatch".into());
            }
            max_iter = max_iter.max(cur.iterations);
            for (i, &v) in cur.policy.as_slice().iter().enumerate() {
                pol_sum[i] += v as u32;
            }
            for i in 0..cur.preflop_exact.len() {
                pre_sum[i] += cur.preflop_exact.get(i) as f64;
            }
        }
        let k = paths.len() as f64;
        let policy: Vec<u8> = pol_sum.iter().map(|&s| (s as f64 / k).round() as u8).collect();
        let preflop_exact: Vec<f32> = pre_sum.iter().map(|&s| (s / k) as f32).collect();
        let merged = InferenceBlueprint {
            tree: first.tree,
            abstraction,
            policy: PolicyData::Owned(policy),
            preflop_exact: PreflopExactData::Owned(preflop_exact),
            iterations: max_iter,
        };
        merged.save(out_path).map_err(|e| e.to_string())
    }

    /// Export all preflop decision nodes with exact reach & strategy (169 classes) as JSON
    /// compatible with `preflop_hud/lines.py` and `gtopen.py` chart exports.
    pub fn export_preflop_json(&self, min_prob: f64) -> Json {
        self.export_preflop_json_with_profile(min_prob, crate::mccfr::OpponentProfile::Gto, 0.0)
    }

    /// Export preflop charts to JSON. When `opp_profile != Gto && opp_mix > 0`, child reach and
    /// branch probability follow `(1 - opp_mix) * hero_strat + opp_mix * opp_profile_strat` while
    /// each node's exported `strategy` remains Hero's exact trained strategy (so off-equilibrium
    /// opponent limp/call nodes stay exported with realistic soft-pool villain reaches!).
    pub fn export_preflop_json_with_profile(
        &self,
        min_prob: f64,
        opp_profile: crate::mccfr::OpponentProfile,
        opp_mix: f32,
    ) -> Json {
        let mut weights_169 = [0.0f64; NUM_PREFLOP_CLASSES];
        for c in 0..NUM_PREFLOP_CLASSES {
            weights_169[c] = preflop_class_combos(c).len() as f64 / 1326.0;
        }
        let preflop_str = crate::mccfr::preflop_strength_table();
        let opp_mix = opp_mix.clamp(0.0, 1.0);

        let n = self.tree.config.num_players;
        let mut meta_by_node: BTreeMap<u32, usize> = BTreeMap::new();
        for (i, m) in self.tree.preflop_meta.iter().enumerate() {
            meta_by_node.insert(m.node_id, i);
        }

        let mut lines_out: BTreeMap<String, Json> = BTreeMap::new();

        #[allow(clippy::too_many_arguments)]
        fn walk(
            bp: &InferenceBlueprint,
            node_id: u32,
            reaches: &[[f64; NUM_PREFLOP_CLASSES]; 8],
            prob: f64,
            rare: f64,
            min_prob: f64,
            opp_profile: crate::mccfr::OpponentProfile,
            opp_mix: f32,
            preflop_str: &[f32; 169],
            weights_169: &[f64; NUM_PREFLOP_CLASSES],
            meta_by_node: &BTreeMap<u32, usize>,
            out: &mut BTreeMap<String, Json>,
        ) {
            if prob < min_prob {
                return;
            }
            let NodeKind::Decision {
                player,
                street,
                num_actions,
                to_call,
                ..
            } = bp.tree.nodes[node_id as usize]
            else {
                return;
            };
            if street != 0 {
                return;
            }
            let p = player as usize;
            let na = num_actions as usize;
            let acts = bp.tree.node_actions(node_id);
            let kids = bp.tree.node_children(node_id);

            let mut strat = vec![vec![0.0f64; NUM_PREFLOP_CLASSES]; na];
            let mut walk_strat = vec![vec![0.0f64; NUM_PREFLOP_CLASSES]; na];
            let mut probs = [0.0f32; 16];
            let mut dist = [0.0f32; 16];
            let use_opp = opp_profile != crate::mccfr::OpponentProfile::Gto && opp_mix > 0.0;
            for h in 0..NUM_PREFLOP_CLASSES {
                bp.strategy(node_id, h, &mut probs);
                if use_opp {
                    crate::mccfr::distort_opponent_strat(
                        opp_profile,
                        0,
                        to_call,
                        h,
                        NUM_PREFLOP_CLASSES,
                        acts,
                        &probs,
                        preflop_str,
                        &mut dist,
                    );
                }
                for a in 0..na {
                    let hs = probs[a] as f64;
                    strat[a][h] = hs;
                    walk_strat[a][h] = if use_opp {
                        (1.0 - opp_mix as f64) * hs + (opp_mix as f64) * (dist[a] as f64)
                    } else {
                        hs
                    };
                }
            }

            if let Some(&mi) = meta_by_node.get(&node_id) {
                let meta = &bp.tree.preflop_meta[mi];
                let mut obj = BTreeMap::new();
                obj.insert(
                    "actions".into(),
                    Json::Arr(acts.iter().map(|a| Json::Str(a.kind.as_str().into())).collect()),
                );
                let high_bet_chips = (meta.facing_bb as f64 * CHIPS_PER_BB as f64).round() as i32;
                obj.insert(
                    "amounts_bb".into(),
                    Json::Arr(
                        acts.iter()
                            .map(|a| Json::Num(((a.amount as f64 / CHIPS_PER_BB as f64) * 100.0).round() / 100.0))
                            .collect(),
                    ),
                );
                obj.insert(
                    "tokens".into(),
                    Json::Arr(
                        (0..na)
                            .map(|i| Json::Str(preflop_action_token(acts, i, high_bet_chips)))
                            .collect(),
                    ),
                );
                obj.insert(
                    "reach".into(),
                    Json::Arr(reaches[p].iter().map(|&x| Json::Num((x * 1e5).round() / 1e5)).collect()),
                );
                obj.insert(
                    "strategy".into(),
                    Json::Arr(
                        strat
                            .iter()
                            .map(|row| {
                                Json::Arr(row.iter().map(|&x| Json::Num((x * 1e4).round() / 1e4)).collect())
                            })
                            .collect(),
                    ),
                );
                obj.insert("prob".into(), Json::Num(prob));
                obj.insert("rare".into(), Json::Num(rare));
                obj.insert("facing".into(), Json::Num(meta.facing_bb as f64));
                obj.insert("others".into(), Json::Num(meta.others_in as f64));
                out.insert(meta.line_key.clone(), Json::Obj(obj));
            }

            let reach_mass: f64 = (0..NUM_PREFLOP_CLASSES)
                .map(|h| weights_169[h] * reaches[p][h])
                .sum();
            for a in 0..na {
                let act_mass: f64 = (0..NUM_PREFLOP_CLASSES)
                    .map(|h| weights_169[h] * reaches[p][h] * walk_strat[a][h])
                    .sum();
                let freq = if reach_mass > 1e-12 { act_mass / reach_mass } else { 0.0 };
                let mut next_r = *reaches;
                for h in 0..NUM_PREFLOP_CLASSES {
                    next_r[p][h] *= walk_strat[a][h];
                }
                walk(
                    bp,
                    kids[a],
                    &next_r,
                    prob * freq,
                    rare.min(freq),
                    min_prob,
                    opp_profile,
                    opp_mix,
                    preflop_str,
                    weights_169,
                    meta_by_node,
                    out,
                );
            }
        }

        let mut init_r = [[0.0f64; NUM_PREFLOP_CLASSES]; 8];
        for p in 0..n {
            init_r[p] = [1.0; NUM_PREFLOP_CLASSES];
        }
        walk(
            self,
            0,
            &init_r,
            1.0,
            1.0,
            min_prob,
            opp_profile,
            opp_mix,
            &preflop_str,
            &weights_169,
            &meta_by_node,
            &mut lines_out,
        );

        let mut root = BTreeMap::new();
        root.insert("config".into(), self.tree.config.to_json());
        root.insert("iterations".into(), Json::Num(self.iterations as f64));
        if opp_profile != crate::mccfr::OpponentProfile::Gto && opp_mix > 0.0 {
            root.insert("opp_profile".into(), Json::Str(opp_profile.as_str().into()));
            root.insert("opp_mix".into(), Json::Num(opp_mix as f64));
        }
        root.insert("lines".into(), Json::Obj(lines_out));
        Json::Obj(root)
    }
}

#[cfg(test)]
mod mmap_tests {
    use super::*;

    #[test]
    fn mmap_and_owned_blueprint_strategies_match_exactly() {
        let mut cfg = SolverConfig::preset("lean", 3, 20.0).unwrap();
        cfg.flop_buckets = 12;
        cfg.turn_buckets = 12;
        cfg.river_buckets = 12;
        let abs = CardAbstraction::fast_default(12, 12, 12);
        let tb = TrainingBlueprint::new(cfg, abs);
        let mut params = crate::mccfr::TrainParams::default();
        params.iterations = 200;
        params.batch_size = 50;
        params.num_threads = 2;
        crate::mccfr::train(&tb, &params, false);

        let mut path = std::env::temp_dir();
        path.push(format!("sv2_bp_mmap_test_{}.bp", std::process::id()));
        tb.save_inference_streaming(&path).unwrap();

        let owned = InferenceBlueprint::load_with_options(
            &path,
            CardAbstraction::fast_default(12, 12, 12),
            false,
        )
        .unwrap();
        let mapped = InferenceBlueprint::load_with_options(
            &path,
            CardAbstraction::fast_default(12, 12, 12),
            true,
        )
        .unwrap();
        assert!(!owned.is_mapped());
        assert!(mapped.is_mapped());
        assert_eq!(owned.policy.as_slice(), mapped.policy.as_slice());
        assert_eq!(owned.preflop_exact.len(), mapped.preflop_exact.len());
        for i in 0..owned.preflop_exact.len() {
            assert_eq!(owned.preflop_exact.get(i).to_bits(), mapped.preflop_exact.get(i).to_bits());
        }

        let mut p1 = [0.0f32; 16];
        let mut p2 = [0.0f32; 16];
        for nid in (0..owned.tree.nodes.len()).step_by(17) {
            if let NodeKind::Decision { street, .. } = owned.tree.nodes[nid] {
                let nb = owned.abstraction.num_buckets(street as usize);
                for b in [0, nb / 2, nb - 1] {
                    let n1 = owned.strategy(nid as u32, b, &mut p1);
                    let n2 = mapped.strategy(nid as u32, b, &mut p2);
                    assert_eq!(n1, n2);
                    assert_eq!(&p1[..n1], &p2[..n2]);
                }
            }
        }
        drop(mapped);
        let _ = std::fs::remove_file(&path);
    }
}
