//! Neural Turn Value Network (`TurnValueNet`, `SV2TVN01`) for sub-5s depth-limited HU Flop
//! search (`flop_dl.rs`), plus parallel exact Turn PBS dataset generation (`SV2TDT01`) and
//! pure-Rust parallel AdamW training.
//!
//! Architecture & Theory (DeepStack / ReBeL exact-checkdown residual formulation):
//!   - Input (`D_in = 6 * B + 24`, default `B = 100` `SV2BKT02` Turn buckets -> `D_in = 624`):
//!       * `P_oop[B], sqrt(P_oop[B]), (E_oop[B] - 0.5) * mask` (`3B`)
//!       * `P_ip[B],  sqrt(P_ip[B]),  (E_ip[B]  - 0.5) * mask` (`3B`)
//!         where `P_p[b]` is exact card-removal pair-weighted reach mass and `E_p[b]` is exact
//!         48-river card-removal checkdown equity against the opponent's live range.
//!       * `24` global context scalars: SPR transforms (`log(1+SPR)`, `1/(1+SPR)`, `1-exp(-SPR)`,
//!         `min(SPR,20)/20`), rake & marginal-rake headroom, 8 Turn-board texture indicators, and
//!         8 range-advantage / nut-advantage / polarization summaries.
//!   - Backbone: Pre-Norm Residual MLP (`D_in -> H -> L * ResBlock(H) -> 2*B + 1`) with SiLU
//!     activations and LayerNorm.
//!   - Output + Exact Zero-Sum / Rake Conservation Layer:
//!       * Predicts pot-normalized Turn equity-realization residuals `dv_oop[B], dv_ip[B]` plus
//!         an optional marginal Turn/River rake term `extra_rake` (identically `0` when unraked or
//!         already capped).
//!       * Scales smoothly by `spr_scale = 1 - exp(-SPR)` so `SPR == 0` recovers exact checkdown
//!         with **zero error** (`1e-7`).
//!       * Analytically projects `(dv_oop, dv_ip)` so
//!           `sum_b P_oop[b] * dv_oop[b] + sum_b P_ip[b] * dv_ip[b] == -extra_rake`
//!         to machine precision at EVERY Turn PBS (both during training and live Flop DCFR+).
//!   - Self-contained `.tvn` (`SV2TVN01`) binary embeds the exact `SV2BKT02` Turn centroids so
//!     training and inference are guaranteed never to drift across abstraction files.

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::cards::{card_rank, card_suit, combo_cards, preflop_class_169, NUM_COMBOS};
use crate::config::{StreetMenu, CHIPS_PER_BB};
use crate::cuda_gpu::{GpuBlockOffsets, GpuNetOffsets, GpuTurnNet};
use crate::eval::{evaluate7, init_tables};
use crate::exact_hu::solve_exact_hu_turn_cfvs;
use crate::rng::Rng;
use crate::search::SearchRequest;

pub const TVN_MAGIC: &[u8; 8] = b"SV2TVN02";
pub const TDT_MAGIC: &[u8; 8] = b"SV2TDT02";
pub const NUM_HAND_CLASSES: usize = 4;
pub const NUM_GLOBAL_SCALARS: usize = 24;

const STRAIGHT_WINDOWS: [u16; 10] = [
    0x100F, 0x001F, 0x003E, 0x007C, 0x00F8, 0x01F0, 0x03E0, 0x07C0, 0x0F80, 0x1F00,
];

// ============================================================================
// Fast FP32 GEMM (Zen 5 AVX-512F + runtime-dispatched AVX2+FMA + scalar)
// ============================================================================

/// `C[m x n] = A[m x k] * B[n x k]^T` (overwrites `c`).
#[allow(unreachable_code)]
pub(crate) fn gemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    debug_assert_eq!(c.len(), m * n);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        unsafe { gemm_nt_avx512(m, n, k, a, b, c) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { gemm_nt_avx2(m, n, k, a, b, c) };
            return;
        }
    }
    gemm_nt_scalar(m, n, k, a, b, c);
}

/// `C[m x n] = A[m x k] * B[k x n]` (overwrites `c`).
#[allow(unreachable_code)]
pub(crate) fn gemm_nn(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        unsafe { gemm_nn_avx512(m, n, k, a, b, c) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { gemm_nn_avx2(m, n, k, a, b, c) };
            return;
        }
    }
    gemm_nn_scalar(m, n, k, a, b, c);
}

/// `C[m x n] += A[k x m]^T * B[k x n]` (accumulates into `c`).
#[allow(unreachable_code)]
pub(crate) fn gemm_tn_add(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    debug_assert_eq!(a.len(), k * m);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        unsafe { gemm_tn_add_avx512(m, n, k, a, b, c) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { gemm_tn_add_avx2(m, n, k, a, b, c) };
            return;
        }
    }
    gemm_tn_add_scalar(m, n, k, a, b, c);
}

fn gemm_nt_scalar(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += a_row[p] * b_row[p];
            }
            c_row[j] = sum;
        }
    }
}

fn gemm_nn_scalar(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    c.fill(0.0);
    for i in 0..m {
        let c_row = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let av = a[i * k + p];
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] += av * b_row[j];
            }
        }
    }
}

fn gemm_tn_add_scalar(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for p in 0..k {
        let a_row = &a[p * m..(p + 1) * m];
        let b_row = &b[p * n..(p + 1) * n];
        for i in 0..m {
            let av = a_row[i];
            let c_row = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                c_row[j] += av * b_row[j];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline]
unsafe fn hsum512(v: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
    hsum256(_mm256_add_ps(lo, hi))
}

/// Full-width 512-bit AVX-512F (`4x4` ZMM tile = 16 ZMM accumulators, zero spills on 32-reg Zen 4/5).
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
unsafe fn gemm_nt_avx512(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    use std::arch::x86_64::*;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();
    let k16 = k & !15;

    let mut i = 0usize;
    while i + 4 <= m {
        let a0 = ap.add(i * k);
        let a1 = ap.add((i + 1) * k);
        let a2 = ap.add((i + 2) * k);
        let a3 = ap.add((i + 3) * k);
        let mut j = 0usize;
        while j + 4 <= n {
            let b0 = bp.add(j * k);
            let b1 = bp.add((j + 1) * k);
            let b2 = bp.add((j + 2) * k);
            let b3 = bp.add((j + 3) * k);
            let mut acc00 = _mm512_setzero_ps();
            let mut acc01 = _mm512_setzero_ps();
            let mut acc02 = _mm512_setzero_ps();
            let mut acc03 = _mm512_setzero_ps();
            let mut acc10 = _mm512_setzero_ps();
            let mut acc11 = _mm512_setzero_ps();
            let mut acc12 = _mm512_setzero_ps();
            let mut acc13 = _mm512_setzero_ps();
            let mut acc20 = _mm512_setzero_ps();
            let mut acc21 = _mm512_setzero_ps();
            let mut acc22 = _mm512_setzero_ps();
            let mut acc23 = _mm512_setzero_ps();
            let mut acc30 = _mm512_setzero_ps();
            let mut acc31 = _mm512_setzero_ps();
            let mut acc32 = _mm512_setzero_ps();
            let mut acc33 = _mm512_setzero_ps();
            let mut p = 0usize;
            while p < k16 {
                let va0 = _mm512_loadu_ps(a0.add(p));
                let va1 = _mm512_loadu_ps(a1.add(p));
                let va2 = _mm512_loadu_ps(a2.add(p));
                let va3 = _mm512_loadu_ps(a3.add(p));
                let vb0 = _mm512_loadu_ps(b0.add(p));
                acc00 = _mm512_fmadd_ps(va0, vb0, acc00);
                acc10 = _mm512_fmadd_ps(va1, vb0, acc10);
                acc20 = _mm512_fmadd_ps(va2, vb0, acc20);
                acc30 = _mm512_fmadd_ps(va3, vb0, acc30);
                let vb1 = _mm512_loadu_ps(b1.add(p));
                acc01 = _mm512_fmadd_ps(va0, vb1, acc01);
                acc11 = _mm512_fmadd_ps(va1, vb1, acc11);
                acc21 = _mm512_fmadd_ps(va2, vb1, acc21);
                acc31 = _mm512_fmadd_ps(va3, vb1, acc31);
                let vb2 = _mm512_loadu_ps(b2.add(p));
                acc02 = _mm512_fmadd_ps(va0, vb2, acc02);
                acc12 = _mm512_fmadd_ps(va1, vb2, acc12);
                acc22 = _mm512_fmadd_ps(va2, vb2, acc22);
                acc32 = _mm512_fmadd_ps(va3, vb2, acc32);
                let vb3 = _mm512_loadu_ps(b3.add(p));
                acc03 = _mm512_fmadd_ps(va0, vb3, acc03);
                acc13 = _mm512_fmadd_ps(va1, vb3, acc13);
                acc23 = _mm512_fmadd_ps(va2, vb3, acc23);
                acc33 = _mm512_fmadd_ps(va3, vb3, acc33);
                p += 16;
            }
            let mut s00 = hsum512(acc00);
            let mut s01 = hsum512(acc01);
            let mut s02 = hsum512(acc02);
            let mut s03 = hsum512(acc03);
            let mut s10 = hsum512(acc10);
            let mut s11 = hsum512(acc11);
            let mut s12 = hsum512(acc12);
            let mut s13 = hsum512(acc13);
            let mut s20 = hsum512(acc20);
            let mut s21 = hsum512(acc21);
            let mut s22 = hsum512(acc22);
            let mut s23 = hsum512(acc23);
            let mut s30 = hsum512(acc30);
            let mut s31 = hsum512(acc31);
            let mut s32 = hsum512(acc32);
            let mut s33 = hsum512(acc33);
            while p < k {
                let x0 = *a0.add(p);
                let x1 = *a1.add(p);
                let x2 = *a2.add(p);
                let x3 = *a3.add(p);
                let y0 = *b0.add(p);
                let y1 = *b1.add(p);
                let y2 = *b2.add(p);
                let y3 = *b3.add(p);
                s00 += x0 * y0; s01 += x0 * y1; s02 += x0 * y2; s03 += x0 * y3;
                s10 += x1 * y0; s11 += x1 * y1; s12 += x1 * y2; s13 += x1 * y3;
                s20 += x2 * y0; s21 += x2 * y1; s22 += x2 * y2; s23 += x2 * y3;
                s30 += x3 * y0; s31 += x3 * y1; s32 += x3 * y2; s33 += x3 * y3;
                p += 1;
            }
            *cp.add(i * n + j) = s00;
            *cp.add(i * n + j + 1) = s01;
            *cp.add(i * n + j + 2) = s02;
            *cp.add(i * n + j + 3) = s03;
            *cp.add((i + 1) * n + j) = s10;
            *cp.add((i + 1) * n + j + 1) = s11;
            *cp.add((i + 1) * n + j + 2) = s12;
            *cp.add((i + 1) * n + j + 3) = s13;
            *cp.add((i + 2) * n + j) = s20;
            *cp.add((i + 2) * n + j + 1) = s21;
            *cp.add((i + 2) * n + j + 2) = s22;
            *cp.add((i + 2) * n + j + 3) = s23;
            *cp.add((i + 3) * n + j) = s30;
            *cp.add((i + 3) * n + j + 1) = s31;
            *cp.add((i + 3) * n + j + 2) = s32;
            *cp.add((i + 3) * n + j + 3) = s33;
            j += 4;
        }
        while j < n {
            let b0 = bp.add(j * k);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();
            let mut p = 0usize;
            while p < k16 {
                let vb = _mm512_loadu_ps(b0.add(p));
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0.add(p)), vb, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a1.add(p)), vb, acc1);
                acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a2.add(p)), vb, acc2);
                acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a3.add(p)), vb, acc3);
                p += 16;
            }
            let mut s0 = hsum512(acc0);
            let mut s1 = hsum512(acc1);
            let mut s2 = hsum512(acc2);
            let mut s3 = hsum512(acc3);
            while p < k {
                let y = *b0.add(p);
                s0 += *a0.add(p) * y;
                s1 += *a1.add(p) * y;
                s2 += *a2.add(p) * y;
                s3 += *a3.add(p) * y;
                p += 1;
            }
            *cp.add(i * n + j) = s0;
            *cp.add((i + 1) * n + j) = s1;
            *cp.add((i + 2) * n + j) = s2;
            *cp.add((i + 3) * n + j) = s3;
            j += 1;
        }
        i += 4;
    }
    while i < m {
        let a0 = ap.add(i * k);
        let mut j = 0usize;
        while j < n {
            let b0 = bp.add(j * k);
            let mut acc = _mm512_setzero_ps();
            let mut p = 0usize;
            while p < k16 {
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(a0.add(p)), _mm512_loadu_ps(b0.add(p)), acc);
                p += 16;
            }
            let mut s = hsum512(acc);
            while p < k {
                s += *a0.add(p) * *b0.add(p);
                p += 1;
            }
            *cp.add(i * n + j) = s;
            j += 1;
        }
        i += 1;
    }
}

/// Full-width 512-bit AVX-512F (`4x64` ZMM tile = 16 ZMM accumulators, dual-FMA saturated on Zen 5).
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
unsafe fn gemm_nn_avx512(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    use std::arch::x86_64::*;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();

    let mut i = 0usize;
    while i + 4 <= m {
        let mut j = 0usize;
        while j + 64 <= n {
            let mut c00 = _mm512_setzero_ps();
            let mut c01 = _mm512_setzero_ps();
            let mut c02 = _mm512_setzero_ps();
            let mut c03 = _mm512_setzero_ps();
            let mut c10 = _mm512_setzero_ps();
            let mut c11 = _mm512_setzero_ps();
            let mut c12 = _mm512_setzero_ps();
            let mut c13 = _mm512_setzero_ps();
            let mut c20 = _mm512_setzero_ps();
            let mut c21 = _mm512_setzero_ps();
            let mut c22 = _mm512_setzero_ps();
            let mut c23 = _mm512_setzero_ps();
            let mut c30 = _mm512_setzero_ps();
            let mut c31 = _mm512_setzero_ps();
            let mut c32 = _mm512_setzero_ps();
            let mut c33 = _mm512_setzero_ps();
            for p in 0..k {
                let brow = bp.add(p * n + j);
                let b0 = _mm512_loadu_ps(brow);
                let b1 = _mm512_loadu_ps(brow.add(16));
                let b2 = _mm512_loadu_ps(brow.add(32));
                let b3 = _mm512_loadu_ps(brow.add(48));
                let a0 = _mm512_set1_ps(*ap.add(i * k + p));
                c00 = _mm512_fmadd_ps(a0, b0, c00);
                c01 = _mm512_fmadd_ps(a0, b1, c01);
                c02 = _mm512_fmadd_ps(a0, b2, c02);
                c03 = _mm512_fmadd_ps(a0, b3, c03);
                let a1 = _mm512_set1_ps(*ap.add((i + 1) * k + p));
                c10 = _mm512_fmadd_ps(a1, b0, c10);
                c11 = _mm512_fmadd_ps(a1, b1, c11);
                c12 = _mm512_fmadd_ps(a1, b2, c12);
                c13 = _mm512_fmadd_ps(a1, b3, c13);
                let a2 = _mm512_set1_ps(*ap.add((i + 2) * k + p));
                c20 = _mm512_fmadd_ps(a2, b0, c20);
                c21 = _mm512_fmadd_ps(a2, b1, c21);
                c22 = _mm512_fmadd_ps(a2, b2, c22);
                c23 = _mm512_fmadd_ps(a2, b3, c23);
                let a3 = _mm512_set1_ps(*ap.add((i + 3) * k + p));
                c30 = _mm512_fmadd_ps(a3, b0, c30);
                c31 = _mm512_fmadd_ps(a3, b1, c31);
                c32 = _mm512_fmadd_ps(a3, b2, c32);
                c33 = _mm512_fmadd_ps(a3, b3, c33);
            }
            _mm512_storeu_ps(cp.add(i * n + j), c00);
            _mm512_storeu_ps(cp.add(i * n + j + 16), c01);
            _mm512_storeu_ps(cp.add(i * n + j + 32), c02);
            _mm512_storeu_ps(cp.add(i * n + j + 48), c03);
            _mm512_storeu_ps(cp.add((i + 1) * n + j), c10);
            _mm512_storeu_ps(cp.add((i + 1) * n + j + 16), c11);
            _mm512_storeu_ps(cp.add((i + 1) * n + j + 32), c12);
            _mm512_storeu_ps(cp.add((i + 1) * n + j + 48), c13);
            _mm512_storeu_ps(cp.add((i + 2) * n + j), c20);
            _mm512_storeu_ps(cp.add((i + 2) * n + j + 16), c21);
            _mm512_storeu_ps(cp.add((i + 2) * n + j + 32), c22);
            _mm512_storeu_ps(cp.add((i + 2) * n + j + 48), c23);
            _mm512_storeu_ps(cp.add((i + 3) * n + j), c30);
            _mm512_storeu_ps(cp.add((i + 3) * n + j + 16), c31);
            _mm512_storeu_ps(cp.add((i + 3) * n + j + 32), c32);
            _mm512_storeu_ps(cp.add((i + 3) * n + j + 48), c33);
            j += 64;
        }
        while j + 16 <= n {
            let mut c0 = _mm512_setzero_ps();
            let mut c1 = _mm512_setzero_ps();
            let mut c2 = _mm512_setzero_ps();
            let mut c3 = _mm512_setzero_ps();
            for p in 0..k {
                let bv = _mm512_loadu_ps(bp.add(p * n + j));
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(i * k + p)), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add((i + 1) * k + p)), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add((i + 2) * k + p)), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add((i + 3) * k + p)), bv, c3);
            }
            _mm512_storeu_ps(cp.add(i * n + j), c0);
            _mm512_storeu_ps(cp.add((i + 1) * n + j), c1);
            _mm512_storeu_ps(cp.add((i + 2) * n + j), c2);
            _mm512_storeu_ps(cp.add((i + 3) * n + j), c3);
            j += 16;
        }
        while j < n {
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for p in 0..k {
                let bv = *bp.add(p * n + j);
                s0 += *ap.add(i * k + p) * bv;
                s1 += *ap.add((i + 1) * k + p) * bv;
                s2 += *ap.add((i + 2) * k + p) * bv;
                s3 += *ap.add((i + 3) * k + p) * bv;
            }
            *cp.add(i * n + j) = s0;
            *cp.add((i + 1) * n + j) = s1;
            *cp.add((i + 2) * n + j) = s2;
            *cp.add((i + 3) * n + j) = s3;
            j += 1;
        }
        i += 4;
    }
    while i < m {
        let mut j = 0usize;
        while j + 16 <= n {
            let mut c0 = _mm512_setzero_ps();
            for p in 0..k {
                c0 = _mm512_fmadd_ps(
                    _mm512_set1_ps(*ap.add(i * k + p)),
                    _mm512_loadu_ps(bp.add(p * n + j)),
                    c0,
                );
            }
            _mm512_storeu_ps(cp.add(i * n + j), c0);
            j += 16;
        }
        while j < n {
            let mut s = 0.0f32;
            for p in 0..k {
                s += *ap.add(i * k + p) * *bp.add(p * n + j);
            }
            *cp.add(i * n + j) = s;
            j += 1;
        }
        i += 1;
    }
}

/// Full-width 512-bit AVX-512F (`4x64` ZMM tile) accumulating weight-gradient GEMM.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
unsafe fn gemm_tn_add_avx512(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    use std::arch::x86_64::*;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();

    let mut i = 0usize;
    while i + 4 <= m {
        let mut j = 0usize;
        while j + 64 <= n {
            let mut c00 = _mm512_loadu_ps(cp.add(i * n + j));
            let mut c01 = _mm512_loadu_ps(cp.add(i * n + j + 16));
            let mut c02 = _mm512_loadu_ps(cp.add(i * n + j + 32));
            let mut c03 = _mm512_loadu_ps(cp.add(i * n + j + 48));
            let mut c10 = _mm512_loadu_ps(cp.add((i + 1) * n + j));
            let mut c11 = _mm512_loadu_ps(cp.add((i + 1) * n + j + 16));
            let mut c12 = _mm512_loadu_ps(cp.add((i + 1) * n + j + 32));
            let mut c13 = _mm512_loadu_ps(cp.add((i + 1) * n + j + 48));
            let mut c20 = _mm512_loadu_ps(cp.add((i + 2) * n + j));
            let mut c21 = _mm512_loadu_ps(cp.add((i + 2) * n + j + 16));
            let mut c22 = _mm512_loadu_ps(cp.add((i + 2) * n + j + 32));
            let mut c23 = _mm512_loadu_ps(cp.add((i + 2) * n + j + 48));
            let mut c30 = _mm512_loadu_ps(cp.add((i + 3) * n + j));
            let mut c31 = _mm512_loadu_ps(cp.add((i + 3) * n + j + 16));
            let mut c32 = _mm512_loadu_ps(cp.add((i + 3) * n + j + 32));
            let mut c33 = _mm512_loadu_ps(cp.add((i + 3) * n + j + 48));
            for p in 0..k {
                let brow = bp.add(p * n + j);
                let b0 = _mm512_loadu_ps(brow);
                let b1 = _mm512_loadu_ps(brow.add(16));
                let b2 = _mm512_loadu_ps(brow.add(32));
                let b3 = _mm512_loadu_ps(brow.add(48));
                let a0 = _mm512_set1_ps(*ap.add(p * m + i));
                c00 = _mm512_fmadd_ps(a0, b0, c00);
                c01 = _mm512_fmadd_ps(a0, b1, c01);
                c02 = _mm512_fmadd_ps(a0, b2, c02);
                c03 = _mm512_fmadd_ps(a0, b3, c03);
                let a1 = _mm512_set1_ps(*ap.add(p * m + i + 1));
                c10 = _mm512_fmadd_ps(a1, b0, c10);
                c11 = _mm512_fmadd_ps(a1, b1, c11);
                c12 = _mm512_fmadd_ps(a1, b2, c12);
                c13 = _mm512_fmadd_ps(a1, b3, c13);
                let a2 = _mm512_set1_ps(*ap.add(p * m + i + 2));
                c20 = _mm512_fmadd_ps(a2, b0, c20);
                c21 = _mm512_fmadd_ps(a2, b1, c21);
                c22 = _mm512_fmadd_ps(a2, b2, c22);
                c23 = _mm512_fmadd_ps(a2, b3, c23);
                let a3 = _mm512_set1_ps(*ap.add(p * m + i + 3));
                c30 = _mm512_fmadd_ps(a3, b0, c30);
                c31 = _mm512_fmadd_ps(a3, b1, c31);
                c32 = _mm512_fmadd_ps(a3, b2, c32);
                c33 = _mm512_fmadd_ps(a3, b3, c33);
            }
            _mm512_storeu_ps(cp.add(i * n + j), c00);
            _mm512_storeu_ps(cp.add(i * n + j + 16), c01);
            _mm512_storeu_ps(cp.add(i * n + j + 32), c02);
            _mm512_storeu_ps(cp.add(i * n + j + 48), c03);
            _mm512_storeu_ps(cp.add((i + 1) * n + j), c10);
            _mm512_storeu_ps(cp.add((i + 1) * n + j + 16), c11);
            _mm512_storeu_ps(cp.add((i + 1) * n + j + 32), c12);
            _mm512_storeu_ps(cp.add((i + 1) * n + j + 48), c13);
            _mm512_storeu_ps(cp.add((i + 2) * n + j), c20);
            _mm512_storeu_ps(cp.add((i + 2) * n + j + 16), c21);
            _mm512_storeu_ps(cp.add((i + 2) * n + j + 32), c22);
            _mm512_storeu_ps(cp.add((i + 2) * n + j + 48), c23);
            _mm512_storeu_ps(cp.add((i + 3) * n + j), c30);
            _mm512_storeu_ps(cp.add((i + 3) * n + j + 16), c31);
            _mm512_storeu_ps(cp.add((i + 3) * n + j + 32), c32);
            _mm512_storeu_ps(cp.add((i + 3) * n + j + 48), c33);
            j += 64;
        }
        while j + 16 <= n {
            let mut c0 = _mm512_loadu_ps(cp.add(i * n + j));
            let mut c1 = _mm512_loadu_ps(cp.add((i + 1) * n + j));
            let mut c2 = _mm512_loadu_ps(cp.add((i + 2) * n + j));
            let mut c3 = _mm512_loadu_ps(cp.add((i + 3) * n + j));
            for p in 0..k {
                let bv = _mm512_loadu_ps(bp.add(p * n + j));
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(p * m + i)), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(p * m + i + 1)), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(p * m + i + 2)), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(p * m + i + 3)), bv, c3);
            }
            _mm512_storeu_ps(cp.add(i * n + j), c0);
            _mm512_storeu_ps(cp.add((i + 1) * n + j), c1);
            _mm512_storeu_ps(cp.add((i + 2) * n + j), c2);
            _mm512_storeu_ps(cp.add((i + 3) * n + j), c3);
            j += 16;
        }
        while j < n {
            let mut s0 = *cp.add(i * n + j);
            let mut s1 = *cp.add((i + 1) * n + j);
            let mut s2 = *cp.add((i + 2) * n + j);
            let mut s3 = *cp.add((i + 3) * n + j);
            for p in 0..k {
                let bv = *bp.add(p * n + j);
                s0 += *ap.add(p * m + i) * bv;
                s1 += *ap.add(p * m + i + 1) * bv;
                s2 += *ap.add(p * m + i + 2) * bv;
                s3 += *ap.add(p * m + i + 3) * bv;
            }
            *cp.add(i * n + j) = s0;
            *cp.add((i + 1) * n + j) = s1;
            *cp.add((i + 2) * n + j) = s2;
            *cp.add((i + 3) * n + j) = s3;
            j += 1;
        }
        i += 4;
    }
    while i < m {
        let mut j = 0usize;
        while j + 16 <= n {
            let mut c0 = _mm512_loadu_ps(cp.add(i * n + j));
            for p in 0..k {
                c0 = _mm512_fmadd_ps(
                    _mm512_set1_ps(*ap.add(p * m + i)),
                    _mm512_loadu_ps(bp.add(p * n + j)),
                    c0,
                );
            }
            _mm512_storeu_ps(cp.add(i * n + j), c0);
            j += 16;
        }
        while j < n {
            let mut s = *cp.add(i * n + j);
            for p in 0..k {
                s += *ap.add(p * m + i) * *bp.add(p * n + j);
            }
            *cp.add(i * n + j) = s;
            j += 1;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nt_avx2(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    use std::arch::x86_64::*;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();
    let k8 = k & !7;

    let mut i = 0usize;
    while i + 3 <= m {
        let a0 = ap.add(i * k);
        let a1 = ap.add((i + 1) * k);
        let a2 = ap.add((i + 2) * k);
        let mut j = 0usize;
        while j + 3 <= n {
            let b0 = bp.add(j * k);
            let b1 = bp.add((j + 1) * k);
            let b2 = bp.add((j + 2) * k);
            let mut acc00 = _mm256_setzero_ps();
            let mut acc01 = _mm256_setzero_ps();
            let mut acc02 = _mm256_setzero_ps();
            let mut acc10 = _mm256_setzero_ps();
            let mut acc11 = _mm256_setzero_ps();
            let mut acc12 = _mm256_setzero_ps();
            let mut acc20 = _mm256_setzero_ps();
            let mut acc21 = _mm256_setzero_ps();
            let mut acc22 = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k8 {
                let va0 = _mm256_loadu_ps(a0.add(p));
                let va1 = _mm256_loadu_ps(a1.add(p));
                let va2 = _mm256_loadu_ps(a2.add(p));
                let vb0 = _mm256_loadu_ps(b0.add(p));
                acc00 = _mm256_fmadd_ps(va0, vb0, acc00);
                acc10 = _mm256_fmadd_ps(va1, vb0, acc10);
                acc20 = _mm256_fmadd_ps(va2, vb0, acc20);
                let vb1 = _mm256_loadu_ps(b1.add(p));
                acc01 = _mm256_fmadd_ps(va0, vb1, acc01);
                acc11 = _mm256_fmadd_ps(va1, vb1, acc11);
                acc21 = _mm256_fmadd_ps(va2, vb1, acc21);
                let vb2 = _mm256_loadu_ps(b2.add(p));
                acc02 = _mm256_fmadd_ps(va0, vb2, acc02);
                acc12 = _mm256_fmadd_ps(va1, vb2, acc12);
                acc22 = _mm256_fmadd_ps(va2, vb2, acc22);
                p += 8;
            }
            let mut s00 = hsum256(acc00);
            let mut s01 = hsum256(acc01);
            let mut s02 = hsum256(acc02);
            let mut s10 = hsum256(acc10);
            let mut s11 = hsum256(acc11);
            let mut s12 = hsum256(acc12);
            let mut s20 = hsum256(acc20);
            let mut s21 = hsum256(acc21);
            let mut s22 = hsum256(acc22);
            while p < k {
                let x0 = *a0.add(p);
                let x1 = *a1.add(p);
                let x2 = *a2.add(p);
                let y0 = *b0.add(p);
                let y1 = *b1.add(p);
                let y2 = *b2.add(p);
                s00 += x0 * y0;
                s01 += x0 * y1;
                s02 += x0 * y2;
                s10 += x1 * y0;
                s11 += x1 * y1;
                s12 += x1 * y2;
                s20 += x2 * y0;
                s21 += x2 * y1;
                s22 += x2 * y2;
                p += 1;
            }
            *cp.add(i * n + j) = s00;
            *cp.add(i * n + j + 1) = s01;
            *cp.add(i * n + j + 2) = s02;
            *cp.add((i + 1) * n + j) = s10;
            *cp.add((i + 1) * n + j + 1) = s11;
            *cp.add((i + 1) * n + j + 2) = s12;
            *cp.add((i + 2) * n + j) = s20;
            *cp.add((i + 2) * n + j + 1) = s21;
            *cp.add((i + 2) * n + j + 2) = s22;
            j += 3;
        }
        while j < n {
            let b0 = bp.add(j * k);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k8 {
                let vb = _mm256_loadu_ps(b0.add(p));
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0.add(p)), vb, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1.add(p)), vb, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2.add(p)), vb, acc2);
                p += 8;
            }
            let mut s0 = hsum256(acc0);
            let mut s1 = hsum256(acc1);
            let mut s2 = hsum256(acc2);
            while p < k {
                let y = *b0.add(p);
                s0 += *a0.add(p) * y;
                s1 += *a1.add(p) * y;
                s2 += *a2.add(p) * y;
                p += 1;
            }
            *cp.add(i * n + j) = s0;
            *cp.add((i + 1) * n + j) = s1;
            *cp.add((i + 2) * n + j) = s2;
            j += 1;
        }
        i += 3;
    }
    while i < m {
        let a0 = ap.add(i * k);
        let mut j = 0usize;
        while j < n {
            let b0 = bp.add(j * k);
            let mut acc = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k8 {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(a0.add(p)), _mm256_loadu_ps(b0.add(p)), acc);
                p += 8;
            }
            let mut s = hsum256(acc);
            while p < k {
                s += *a0.add(p) * *b0.add(p);
                p += 1;
            }
            *cp.add(i * n + j) = s;
            j += 1;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nn_avx2(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    use std::arch::x86_64::*;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();

    let mut i = 0usize;
    while i + 4 <= m {
        let mut j = 0usize;
        while j + 16 <= n {
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c30 = _mm256_setzero_ps();
            let mut c31 = _mm256_setzero_ps();
            for p in 0..k {
                let b0 = _mm256_loadu_ps(bp.add(p * n + j));
                let b1 = _mm256_loadu_ps(bp.add(p * n + j + 8));
                let a0 = _mm256_set1_ps(*ap.add(i * k + p));
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);
                let a1 = _mm256_set1_ps(*ap.add((i + 1) * k + p));
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);
                let a2 = _mm256_set1_ps(*ap.add((i + 2) * k + p));
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);
                let a3 = _mm256_set1_ps(*ap.add((i + 3) * k + p));
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);
            }
            _mm256_storeu_ps(cp.add(i * n + j), c00);
            _mm256_storeu_ps(cp.add(i * n + j + 8), c01);
            _mm256_storeu_ps(cp.add((i + 1) * n + j), c10);
            _mm256_storeu_ps(cp.add((i + 1) * n + j + 8), c11);
            _mm256_storeu_ps(cp.add((i + 2) * n + j), c20);
            _mm256_storeu_ps(cp.add((i + 2) * n + j + 8), c21);
            _mm256_storeu_ps(cp.add((i + 3) * n + j), c30);
            _mm256_storeu_ps(cp.add((i + 3) * n + j + 8), c31);
            j += 16;
        }
        while j < n {
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for p in 0..k {
                let bv = *bp.add(p * n + j);
                s0 += *ap.add(i * k + p) * bv;
                s1 += *ap.add((i + 1) * k + p) * bv;
                s2 += *ap.add((i + 2) * k + p) * bv;
                s3 += *ap.add((i + 3) * k + p) * bv;
            }
            *cp.add(i * n + j) = s0;
            *cp.add((i + 1) * n + j) = s1;
            *cp.add((i + 2) * n + j) = s2;
            *cp.add((i + 3) * n + j) = s3;
            j += 1;
        }
        i += 4;
    }
    while i < m {
        let mut j = 0usize;
        while j + 8 <= n {
            let mut c0 = _mm256_setzero_ps();
            for p in 0..k {
                let av = _mm256_set1_ps(*ap.add(i * k + p));
                let bv = _mm256_loadu_ps(bp.add(p * n + j));
                c0 = _mm256_fmadd_ps(av, bv, c0);
            }
            _mm256_storeu_ps(cp.add(i * n + j), c0);
            j += 8;
        }
        while j < n {
            let mut s = 0.0f32;
            for p in 0..k {
                s += *ap.add(i * k + p) * *bp.add(p * n + j);
            }
            *cp.add(i * n + j) = s;
            j += 1;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_tn_add_avx2(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    use std::arch::x86_64::*;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();

    let mut i = 0usize;
    while i + 4 <= m {
        let mut j = 0usize;
        while j + 16 <= n {
            let mut c00 = _mm256_loadu_ps(cp.add(i * n + j));
            let mut c01 = _mm256_loadu_ps(cp.add(i * n + j + 8));
            let mut c10 = _mm256_loadu_ps(cp.add((i + 1) * n + j));
            let mut c11 = _mm256_loadu_ps(cp.add((i + 1) * n + j + 8));
            let mut c20 = _mm256_loadu_ps(cp.add((i + 2) * n + j));
            let mut c21 = _mm256_loadu_ps(cp.add((i + 2) * n + j + 8));
            let mut c30 = _mm256_loadu_ps(cp.add((i + 3) * n + j));
            let mut c31 = _mm256_loadu_ps(cp.add((i + 3) * n + j + 8));
            for p in 0..k {
                let b0 = _mm256_loadu_ps(bp.add(p * n + j));
                let b1 = _mm256_loadu_ps(bp.add(p * n + j + 8));
                let a0 = _mm256_set1_ps(*ap.add(p * m + i));
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);
                let a1 = _mm256_set1_ps(*ap.add(p * m + i + 1));
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);
                let a2 = _mm256_set1_ps(*ap.add(p * m + i + 2));
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);
                let a3 = _mm256_set1_ps(*ap.add(p * m + i + 3));
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);
            }
            _mm256_storeu_ps(cp.add(i * n + j), c00);
            _mm256_storeu_ps(cp.add(i * n + j + 8), c01);
            _mm256_storeu_ps(cp.add((i + 1) * n + j), c10);
            _mm256_storeu_ps(cp.add((i + 1) * n + j + 8), c11);
            _mm256_storeu_ps(cp.add((i + 2) * n + j), c20);
            _mm256_storeu_ps(cp.add((i + 2) * n + j + 8), c21);
            _mm256_storeu_ps(cp.add((i + 3) * n + j), c30);
            _mm256_storeu_ps(cp.add((i + 3) * n + j + 8), c31);
            j += 16;
        }
        while j < n {
            let mut s0 = *cp.add(i * n + j);
            let mut s1 = *cp.add((i + 1) * n + j);
            let mut s2 = *cp.add((i + 2) * n + j);
            let mut s3 = *cp.add((i + 3) * n + j);
            for p in 0..k {
                let bv = *bp.add(p * n + j);
                s0 += *ap.add(p * m + i) * bv;
                s1 += *ap.add(p * m + i + 1) * bv;
                s2 += *ap.add(p * m + i + 2) * bv;
                s3 += *ap.add(p * m + i + 3) * bv;
            }
            *cp.add(i * n + j) = s0;
            *cp.add((i + 1) * n + j) = s1;
            *cp.add((i + 2) * n + j) = s2;
            *cp.add((i + 3) * n + j) = s3;
            j += 1;
        }
        i += 4;
    }
    while i < m {
        let mut j = 0usize;
        while j + 8 <= n {
            let mut c0 = _mm256_loadu_ps(cp.add(i * n + j));
            for p in 0..k {
                let av = _mm256_set1_ps(*ap.add(p * m + i));
                let bv = _mm256_loadu_ps(bp.add(p * n + j));
                c0 = _mm256_fmadd_ps(av, bv, c0);
            }
            _mm256_storeu_ps(cp.add(i * n + j), c0);
            j += 8;
        }
        while j < n {
            let mut s = *cp.add(i * n + j);
            for p in 0..k {
                s += *ap.add(p * m + i) * *bp.add(p * n + j);
            }
            *cp.add(i * n + j) = s;
            j += 1;
        }
        i += 1;
    }
}

// ============================================================================
// Canonical Turn PBS Feature Extraction
// ============================================================================

/// Fast deterministic 4-class Turn hand-potential & blocker classifier (`~15 ns`, zero Monte Carlo):
///   - `0`: Static hand (air, high card, one pair with no flush/straight draw or nut-flush blocker)
///   - `1`: 4-card straight draw (gutshot/OESD) OR nut-flush blocker (`A`/`K` of 3-flush board suit)
///   - `2`: Pure 9-out flush draw (4 cards of one suit, hero contributes >=1, not yet flush)
///   - `3`: Monster / Combo draw (made 2-pair/set/trips/straight/flush/full-house+ OR FD+SD combo)
#[inline]
pub(crate) fn turn_hand_class_4(hole: [u8; 2], board4: [u8; 4]) -> u8 {
    let mut b_suit = [0u8; 4];
    let mut b_rank = [0u8; 13];
    let mut b_rmask = 0u16;
    for &c in &board4 {
        b_suit[card_suit(c) as usize] += 1;
        b_rank[card_rank(c) as usize] += 1;
        b_rmask |= 1u16 << card_rank(c);
    }
    let mut a_suit = b_suit;
    let mut a_rank = b_rank;
    let r0 = card_rank(hole[0]);
    let r1 = card_rank(hole[1]);
    let s0 = card_suit(hole[0]);
    let s1 = card_suit(hole[1]);
    a_suit[s0 as usize] += 1;
    a_suit[s1 as usize] += 1;
    a_rank[r0 as usize] += 1;
    a_rank[r1 as usize] += 1;
    let a_rmask = b_rmask | (1u16 << r0) | (1u16 << r1);

    let mut made_flush = false;
    let mut flush_draw = false;
    let mut nut_flush_blocker = false;
    for s in 0..4u8 {
        let su = s as usize;
        if a_suit[su] >= 5 {
            made_flush = true;
        } else if a_suit[su] == 4 && a_suit[su] > b_suit[su] {
            flush_draw = true;
        }
        if b_suit[su] >= 3 && !made_flush {
            let has_hi = (s0 == s && r0 >= 11) || (s1 == s && r1 >= 11);
            if has_hi {
                nut_flush_blocker = true;
            }
        }
    }

    let mut max_sw_a = 0u32;
    let mut max_sw_b = 0u32;
    for &w in &STRAIGHT_WINDOWS {
        let ca = (a_rmask & w).count_ones();
        if ca > max_sw_a {
            max_sw_a = ca;
        }
        let cb = (b_rmask & w).count_ones();
        if cb > max_sw_b {
            max_sw_b = cb;
        }
    }
    let made_straight = max_sw_a >= 5;
    let straight_draw = !made_straight && max_sw_a == 4 && max_sw_a > max_sw_b;

    let mut max_m_a = 0u8;
    let mut max_m_b = 0u8;
    let mut pairs_a = 0u8;
    let mut pairs_b = 0u8;
    for r in 0..13 {
        if a_rank[r] > max_m_a {
            max_m_a = a_rank[r];
        }
        if b_rank[r] > max_m_b {
            max_m_b = b_rank[r];
        }
        if a_rank[r] >= 2 {
            pairs_a += 1;
        }
        if b_rank[r] >= 2 {
            pairs_b += 1;
        }
    }
    let made_strong = made_flush
        || made_straight
        || (max_m_a >= 3 && (max_m_a > max_m_b || r0 == r1))
        || (pairs_a >= 2 && pairs_a > pairs_b);

    if made_strong || (flush_draw && straight_draw) {
        3
    } else if flush_draw {
        2
    } else if straight_draw || nut_flush_blocker {
        1
    } else {
        0
    }
}

/// Map `(live exact checkdown equity against opponent range, 4-class potential)` -> bucket ID
/// `0 .. num_eq_bins * 4`. Every Turn board uses full resolution across all live equity tiers!
#[inline(always)]
pub(crate) fn live_turn_bucket(eq_cd: f64, hand_class: u8, num_eq_bins: usize) -> u16 {
    let eb = ((eq_cd.clamp(0.0, 1.0) * (num_eq_bins as f64)) as usize).min(num_eq_bins - 1);
    (eb * NUM_HAND_CLASSES + (hand_class as usize).min(NUM_HAND_CLASSES - 1)) as u16
}

/// Compute the 8 static Turn-board texture scalars for a 4-card board.
pub(crate) fn board4_texture_scalars(board4: [u8; 4]) -> [f32; 8] {
    let mut suit_cnt = [0u8; 4];
    let mut rank_cnt = [0u8; 13];
    let mut rank_mask = 0u16;
    let mut hi_rank = 0u8;
    let mut sum_rank = 0u32;
    for &c in &board4 {
        let r = card_rank(c);
        let s = card_suit(c);
        suit_cnt[s as usize] += 1;
        rank_cnt[r as usize] += 1;
        rank_mask |= 1u16 << r;
        if r > hi_rank {
            hi_rank = r;
        }
        sum_rank += r as u32;
    }
    let max_suit = *suit_cnt.iter().max().unwrap_or(&1);
    let two_tone_22 = suit_cnt.iter().filter(|&&c| c == 2).count() == 2;
    let max_rank_mult = *rank_cnt.iter().max().unwrap_or(&1);
    let num_pairs = rank_cnt.iter().filter(|&&c| c >= 2).count();
    let max_straight = STRAIGHT_WINDOWS
        .iter()
        .map(|&w| (rank_mask & w).count_ones())
        .max()
        .unwrap_or(0);

    [
        max_suit as f32 / 4.0,
        if max_suit >= 3 { 1.0 } else { 0.0 },
        if two_tone_22 { 1.0 } else { 0.0 },
        if max_rank_mult >= 2 { 1.0 } else { 0.0 },
        if max_rank_mult >= 3 || num_pairs >= 2 { 1.0 } else { 0.0 },
        max_straight as f32 / 4.0,
        hi_rank as f32 / 12.0,
        (sum_rank as f32 / 4.0) / 12.0,
    ]
}

/// Extract the canonical `6 * B + 24` feature vector for one Turn PBS into `out_x`.
/// Returns `true` on success, or `false` if total valid pair mass `Z <= 1e-12`.
pub(crate) fn extract_turn_features(
    num_buckets: usize,
    board_tex: &[f32; 8],
    pot: f64,
    eff: f64,
    rake_pct: f64,
    rake_cap: f64,
    buckets: &[&[u16]; 2],
    weights: &[&[f32]; 2],
    denom: &[&[f64]; 2],
    eq_cd: &[&[f64]; 2],
    out_x: &mut [f32],
) -> bool {
    let b = num_buckets;
    debug_assert_eq!(out_x.len(), 6 * b + NUM_GLOBAL_SCALARS);
    out_x.fill(0.0);

    // Pair mass Z = sum_i w0[i] * denom0[i] == sum_j w1[j] * denom1[j].
    let mut z = [0.0f64; 2];
    for p in 0..2 {
        for i in 0..weights[p].len() {
            let pw = (weights[p][i] as f64) * denom[p][i];
            if pw > 0.0 {
                z[p] += pw;
            }
        }
    }
    if z[0] <= 1e-12 || z[1] <= 1e-12 || pot <= 1e-6 {
        return false;
    }

    let mut mean_eq = [0.0f64; 2];
    let mut mean_eq2 = [0.0f64; 2];
    let mut nut_frac = [0.0f64; 2];
    let mut air_frac = [0.0f64; 2];

    for p in 0..2 {
        let inv_z = 1.0 / z[p];
        let off = p * 3 * b;
        // Temporarily store unnormalized weighted equity sum in `out_x[off + 2*b .. off + 3*b]`.
        for i in 0..weights[p].len() {
            let pw = (weights[p][i] as f64) * denom[p][i];
            if pw <= 0.0 {
                continue;
            }
            let prob = pw * inv_z;
            let eq = eq_cd[p][i].clamp(0.0, 1.0);
            let bi = (buckets[p][i] as usize).min(b - 1);
            out_x[off + bi] += prob as f32;
            out_x[off + 2 * b + bi] += (prob * eq) as f32;

            mean_eq[p] += prob * eq;
            mean_eq2[p] += prob * eq * eq;
            if eq >= 0.85 {
                nut_frac[p] += prob;
            } else if eq <= 0.20 {
                air_frac[p] += prob;
            }
        }
        // Normalize exact P sum to 1.0 and compute sqrt(P) and centered equity.
        let mut p_sum = 0.0f64;
        for bi in 0..b {
            p_sum += out_x[off + bi] as f64;
        }
        let inv_ps = if p_sum > 1e-12 { 1.0 / p_sum } else { 0.0 };
        for bi in 0..b {
            let raw_p = out_x[off + bi] as f64;
            let p_norm = raw_p * inv_ps;
            out_x[off + bi] = p_norm as f32;
            if p_norm > 1e-12 {
                out_x[off + b + bi] = (p_norm as f32).sqrt();
                let eq_b = ((out_x[off + 2 * b + bi] as f64) / raw_p.max(1e-12)).clamp(0.0, 1.0);
                out_x[off + 2 * b + bi] = (eq_b - 0.5) as f32;
            } else {
                out_x[off + b + bi] = 0.0;
                out_x[off + 2 * b + bi] = 0.0;
            }
        }
    }

    let g = &mut out_x[6 * b..6 * b + NUM_GLOBAL_SCALARS];
    let spr = (eff.max(0.0) / pot).max(0.0);
    g[0] = ((1.0 + spr).ln() / 4.0) as f32;
    g[1] = (1.0 / (1.0 + spr)) as f32;
    g[2] = (1.0 - (-spr).exp()) as f32;
    g[3] = (spr / 20.0).min(1.0) as f32;

    let rake_at_pot = if rake_pct > 0.0 {
        (pot * rake_pct).min(rake_cap.max(0.0))
    } else {
        0.0
    };
    let max_extra_rake = if rake_pct > 0.0 {
        ((rake_cap.max(0.0) - rake_at_pot).max(0.0) / pot).min(1.0)
    } else {
        0.0
    };
    g[4] = rake_pct as f32;
    g[5] = (rake_at_pot / pot) as f32;
    g[6] = (rake_cap.max(0.0) / pot).min(1.0) as f32;
    g[7] = max_extra_rake as f32;

    g[8..16].copy_from_slice(board_tex);

    let std0 = (mean_eq2[0] - mean_eq[0] * mean_eq[0]).max(0.0).sqrt();
    let std1 = (mean_eq2[1] - mean_eq[1] * mean_eq[1]).max(0.0).sqrt();
    g[16] = (mean_eq[0] - 0.5) as f32;
    g[17] = nut_frac[0] as f32;
    g[18] = nut_frac[1] as f32;
    g[19] = (nut_frac[0] - nut_frac[1]) as f32;
    g[20] = air_frac[0] as f32;
    g[21] = air_frac[1] as f32;
    g[22] = std0 as f32;
    g[23] = std1 as f32;

    true
}

// ============================================================================
// Neural Network: Pre-Norm Residual MLP + Exact Zero-Sum / Rake Projection
// ============================================================================

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[derive(Clone, Debug)]
struct NetLayout {
    num_buckets: usize,
    hidden_dim: usize,
    num_blocks: usize,
    feat_dim: usize,
    out_dim: usize, // 2 * B + 1
    // Parameter offsets inside flat `params: Vec<f32>`
    in_w: usize,
    in_b: usize,
    in_ln_g: usize,
    in_ln_b: usize,
    blocks: Vec<BlockOffsets>,
    out_ln_g: usize,
    out_ln_b: usize,
    out_w: usize,
    out_b: usize,
    total_params: usize,
}

#[derive(Clone, Debug)]
struct BlockOffsets {
    ln_g: usize,
    ln_b: usize,
    w1: usize,
    b1: usize,
    w2: usize,
    b2: usize,
}

impl NetLayout {
    fn new(num_buckets: usize, hidden_dim: usize, num_blocks: usize) -> Self {
        let feat_dim = 6 * num_buckets + NUM_GLOBAL_SCALARS;
        let out_dim = 2 * num_buckets + 1;
        let mut off = 0usize;
        let mut alloc = |sz: usize| {
            let p = off;
            off += sz;
            p
        };
        let in_w = alloc(hidden_dim * feat_dim);
        let in_b = alloc(hidden_dim);
        let in_ln_g = alloc(hidden_dim);
        let in_ln_b = alloc(hidden_dim);
        let mut blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            let ln_g = alloc(hidden_dim);
            let ln_b = alloc(hidden_dim);
            let w1 = alloc(hidden_dim * hidden_dim);
            let b1 = alloc(hidden_dim);
            let w2 = alloc(hidden_dim * hidden_dim);
            let b2 = alloc(hidden_dim);
            blocks.push(BlockOffsets { ln_g, ln_b, w1, b1, w2, b2 });
        }
        let out_ln_g = alloc(hidden_dim);
        let out_ln_b = alloc(hidden_dim);
        let out_w = alloc(out_dim * hidden_dim);
        let out_b = alloc(out_dim);
        Self {
            num_buckets,
            hidden_dim,
            num_blocks,
            feat_dim,
            out_dim,
            in_w,
            in_b,
            in_ln_g,
            in_ln_b,
            blocks,
            out_ln_g,
            out_ln_b,
            out_w,
            out_b,
            total_params: off,
        }
    }
}

/// Reusable zero-allocation inference scratchpad for `TurnValueNet::forward_batch_with_ws`.
pub struct TurnNetWorkspace {
    h: Vec<f32>,
    u: Vec<f32>,
    z: Vec<f32>,
    delta: Vec<f32>,
    raw: Vec<f32>,
}

impl TurnNetWorkspace {
    pub fn new() -> Self {
        Self {
            h: Vec::new(),
            u: Vec::new(),
            z: Vec::new(),
            delta: Vec::new(),
            raw: Vec::new(),
        }
    }

    fn ensure(&mut self, batch: usize, hidden: usize, out_dim: usize) {
        if self.h.len() < batch * hidden {
            self.h.resize(batch * hidden, 0.0);
        }
        if self.u.len() < batch * hidden {
            self.u.resize(batch * hidden, 0.0);
        }
        if self.z.len() < batch * hidden {
            self.z.resize(batch * hidden, 0.0);
        }
        if self.delta.len() < batch * hidden {
            self.delta.resize(batch * hidden, 0.0);
        }
        if self.raw.len() < batch * out_dim {
            self.raw.resize(batch * out_dim, 0.0);
        }
    }
}

/// Self-contained Neural Turn Value Network (`SV2TVN02`) using dynamic live-equity x 4-class
/// river-potential Turn bucketing (`num_buckets = num_eq_bins * 4`, zero `.bkt` file dependency).
pub struct TurnValueNet {
    layout: NetLayout,
    num_eq_bins: usize,
    params: Vec<f32>,
    gpu: Option<Arc<GpuTurnNet>>,
    pub val_ev_mae_pct: f32,
    pub train_samples: u32,
}

impl TurnValueNet {
    fn build_gpu_offsets(layout: &NetLayout) -> GpuNetOffsets {
        GpuNetOffsets {
            num_buckets: layout.num_buckets,
            hidden_dim: layout.hidden_dim,
            feat_dim: layout.feat_dim,
            out_dim: layout.out_dim,
            in_w: layout.in_w,
            in_b: layout.in_b,
            in_ln_g: layout.in_ln_g,
            in_ln_b: layout.in_ln_b,
            blocks: layout
                .blocks
                .iter()
                .map(|b| GpuBlockOffsets {
                    ln_g: b.ln_g,
                    ln_b: b.ln_b,
                    w1: b.w1,
                    b1: b.b1,
                    w2: b.w2,
                    b2: b.b2,
                })
                .collect(),
            out_ln_g: layout.out_ln_g,
            out_ln_b: layout.out_ln_b,
            out_w: layout.out_w,
            out_b: layout.out_b,
        }
    }

    /// Upload current parameters to NVIDIA GPU if CUDA is available (`false` if CPU-only).
    pub fn enable_gpu(&mut self) -> bool {
        if self.gpu.is_some() {
            return true;
        }
        let off = Self::build_gpu_offsets(&self.layout);
        if let Some(g) = GpuTurnNet::try_new(off, &self.params) {
            self.gpu = Some(Arc::new(g));
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn has_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// Zero-residual `TurnValueNet` (exact zero-sum 48-river checkdown `dv == 0`, used in unit tests).
    pub fn new_zero(num_eq_bins: usize, hidden_dim: usize, num_blocks: usize) -> Self {
        assert!(num_eq_bins >= 2, "need >= 2 equity bins");
        let num_buckets = num_eq_bins * NUM_HAND_CLASSES;
        let layout = NetLayout::new(num_buckets, hidden_dim, num_blocks);
        let params = vec![0.0f32; layout.total_params];
        Self {
            layout,
            num_eq_bins,
            params,
            gpu: None,
            val_ev_mae_pct: 0.0,
            train_samples: 0,
        }
    }

    pub fn new_random(
        num_eq_bins: usize,
        hidden_dim: usize,
        num_blocks: usize,
        seed: u64,
    ) -> Self {
        assert!(num_eq_bins >= 2, "need >= 2 equity bins");
        let num_buckets = num_eq_bins * NUM_HAND_CLASSES;
        let layout = NetLayout::new(num_buckets, hidden_dim, num_blocks);
        let mut params = vec![0.0f32; layout.total_params];
        let mut rng = Rng::seed_from_u64(seed);

        let init_xavier = |slice: &mut [f32], rows: usize, cols: usize, scale: f32, rng: &mut Rng| {
            let lim = scale * (6.0f32 / (rows + cols) as f32).sqrt();
            for v in slice.iter_mut() {
                *v = (rng.next_f32() * 2.0 - 1.0) * lim;
            }
        };

        init_xavier(
            &mut params[layout.in_w..layout.in_w + hidden_dim * layout.feat_dim],
            hidden_dim,
            layout.feat_dim,
            1.0,
            &mut rng,
        );
        params[layout.in_ln_g..layout.in_ln_g + hidden_dim].fill(1.0);
        let res_scale = 1.0 / ((2 * num_blocks.max(1)) as f32).sqrt();
        for blk in &layout.blocks {
            params[blk.ln_g..blk.ln_g + hidden_dim].fill(1.0);
            init_xavier(
                &mut params[blk.w1..blk.w1 + hidden_dim * hidden_dim],
                hidden_dim,
                hidden_dim,
                1.0,
                &mut rng,
            );
            init_xavier(
                &mut params[blk.w2..blk.w2 + hidden_dim * hidden_dim],
                hidden_dim,
                hidden_dim,
                res_scale,
                &mut rng,
            );
        }
        params[layout.out_ln_g..layout.out_ln_g + hidden_dim].fill(1.0);
        // Small output init so initial network starts very close to exact checkdown!
        init_xavier(
            &mut params[layout.out_w..layout.out_w + layout.out_dim * hidden_dim],
            layout.out_dim,
            hidden_dim,
            0.05,
            &mut rng,
        );
        // Bias extra_rake logit slightly negative (~10% of headroom initially).
        params[layout.out_b + 2 * num_buckets] = -2.0;

        Self {
            layout,
            num_eq_bins,
            params,
            gpu: None,
            val_ev_mae_pct: 99.0,
            train_samples: 0,
        }
    }

    #[inline]
    pub fn num_eq_bins(&self) -> usize {
        self.num_eq_bins
    }

    #[inline]
    pub fn num_buckets(&self) -> usize {
        self.layout.num_buckets
    }

    #[inline]
    pub fn feat_dim(&self) -> usize {
        self.layout.feat_dim
    }

    #[inline]
    pub fn hidden_dim(&self) -> usize {
        self.layout.hidden_dim
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.layout.num_blocks
    }

    #[inline]
    pub fn total_params(&self) -> usize {
        self.layout.total_params
    }

    /// Execute batched inference on resident NVIDIA GPU if enabled. Returns `false` if unavailable.
    pub fn forward_batch_gpu(
        &self,
        x: &[f32],
        batch: usize,
        out_dv: &mut [f32],
        out_rake: &mut [f32],
    ) -> bool {
        if batch == 0 {
            return true;
        }
        if let Some(gpu) = &self.gpu {
            let l = &self.layout;
            debug_assert_eq!(x.len(), batch * l.feat_dim);
            debug_assert_eq!(out_dv.len(), batch * 2 * l.num_buckets);
            debug_assert_eq!(out_rake.len(), batch);
            return gpu.forward_batch(x, batch, out_dv, out_rake);
        }
        false
    }

    /// Batched forward inference producing exact zero-sum/rake-projected residuals
    /// `out_dv[batch * 2 * B]` and `out_rake[batch]`. Thread-safe (`&self`).
    /// Automatically dispatches to GPU when enabled and `batch >= 16`.
    pub fn forward_batch_with_ws(
        &self,
        x: &[f32],
        batch: usize,
        out_dv: &mut [f32],
        out_rake: &mut [f32],
        ws: &mut TurnNetWorkspace,
    ) {
        if batch == 0 {
            return;
        }
        if batch >= 16 && self.forward_batch_gpu(x, batch, out_dv, out_rake) {
            return;
        }
        self.forward_batch_cpu(x, batch, out_dv, out_rake, ws);
    }

    /// Pure-CPU AVX2+FMA batched forward inference (used for small batches, CPU-only fallback,
    /// and GPU parity testing).
    pub fn forward_batch_cpu(
        &self,
        x: &[f32],
        batch: usize,
        out_dv: &mut [f32],
        out_rake: &mut [f32],
        ws: &mut TurnNetWorkspace,
    ) {
        if batch == 0 {
            return;
        }
        let l = &self.layout;
        let d_in = l.feat_dim;
        let h_dim = l.hidden_dim;
        let o_dim = l.out_dim;
        let b = l.num_buckets;
        debug_assert_eq!(x.len(), batch * d_in);
        debug_assert_eq!(out_dv.len(), batch * 2 * b);
        debug_assert_eq!(out_rake.len(), batch);

        ws.ensure(batch, h_dim, o_dim);
        let h = &mut ws.h[..batch * h_dim];
        let u = &mut ws.u[..batch * h_dim];
        let z = &mut ws.z[..batch * h_dim];
        let delta = &mut ws.delta[..batch * h_dim];
        let raw = &mut ws.raw[..batch * o_dim];

        // 1. Input projection + bias + LayerNorm + SiLU
        gemm_nt(batch, h_dim, d_in, x, &self.params[l.in_w..l.in_w + h_dim * d_in], u);
        add_bias_inplace(u, batch, h_dim, &self.params[l.in_b..l.in_b + h_dim]);
        layernorm_forward(
            u,
            batch,
            h_dim,
            &self.params[l.in_ln_g..l.in_ln_g + h_dim],
            &self.params[l.in_ln_b..l.in_ln_b + h_dim],
            h,
        );
        for v in h.iter_mut() {
            *v = *v * sigmoid(*v);
        }

        // 2. Pre-Norm Residual Blocks
        for blk in &l.blocks {
            layernorm_forward(
                h,
                batch,
                h_dim,
                &self.params[blk.ln_g..blk.ln_g + h_dim],
                &self.params[blk.ln_b..blk.ln_b + h_dim],
                u,
            );
            gemm_nt(batch, h_dim, h_dim, u, &self.params[blk.w1..blk.w1 + h_dim * h_dim], z);
            add_bias_inplace(z, batch, h_dim, &self.params[blk.b1..blk.b1 + h_dim]);
            for v in z.iter_mut() {
                *v = *v * sigmoid(*v);
            }
            gemm_nt(batch, h_dim, h_dim, z, &self.params[blk.w2..blk.w2 + h_dim * h_dim], delta);
            add_bias_inplace(delta, batch, h_dim, &self.params[blk.b2..blk.b2 + h_dim]);
            for k in 0..batch * h_dim {
                h[k] += delta[k];
            }
        }

        // 3. Output LayerNorm + Linear
        layernorm_forward(
            h,
            batch,
            h_dim,
            &self.params[l.out_ln_g..l.out_ln_g + h_dim],
            &self.params[l.out_ln_b..l.out_ln_b + h_dim],
            u,
        );
        gemm_nt(batch, o_dim, h_dim, u, &self.params[l.out_w..l.out_w + o_dim * h_dim], raw);
        add_bias_inplace(raw, batch, o_dim, &self.params[l.out_b..l.out_b + o_dim]);

        // 4. Exact SPR scaling + Analytical Zero-Sum / Rake Conservation Projection
        for m in 0..batch {
            let xm = &x[m * d_in..(m + 1) * d_in];
            let p0 = &xm[0..b];
            let p1 = &xm[3 * b..4 * b];
            let spr_scale = xm[6 * b + 2];
            let max_extra_rake = xm[6 * b + 7];
            let rm = &raw[m * o_dim..(m + 1) * o_dim];
            let extra_rake = spr_scale * max_extra_rake * sigmoid(rm[2 * b]);
            out_rake[m] = extra_rake;

            let mut s = 0.0f64;
            for bi in 0..b {
                s += (p0[bi] as f64) * ((spr_scale * rm[bi]) as f64);
                s += (p1[bi] as f64) * ((spr_scale * rm[b + bi]) as f64);
            }
            let shift = (0.5 * (s + extra_rake as f64)) as f32;
            let om = &mut out_dv[m * 2 * b..(m + 1) * 2 * b];
            for k in 0..2 * b {
                om[k] = spr_scale * rm[k] - shift;
            }
        }
    }

    /// Forward + backward pass for a mini-batch, accumulating parameter gradients into `grad`
    /// and returning `(sum_loss, sum_ev_mae, sum_ev_mse, sum_range_mae)`.
    fn forward_backward_batch(
        &self,
        x: &[f32],
        tgt: &[f32],
        batch: usize,
        grad: &mut [f32],
    ) -> (f64, f64, f64, f64) {
        let l = &self.layout;
        let d_in = l.feat_dim;
        let h_dim = l.hidden_dim;
        let o_dim = l.out_dim;
        let b = l.num_buckets;

        // Forward pass saving intermediate activations for exact backprop.
        let mut in_lin = vec![0.0f32; batch * h_dim];
        gemm_nt(batch, h_dim, d_in, x, &self.params[l.in_w..l.in_w + h_dim * d_in], &mut in_lin);
        add_bias_inplace(&mut in_lin, batch, h_dim, &self.params[l.in_b..l.in_b + h_dim]);
        let (in_ln, in_xhat, in_invstd) = layernorm_forward_cache(
            &in_lin,
            batch,
            h_dim,
            &self.params[l.in_ln_g..l.in_ln_g + h_dim],
            &self.params[l.in_ln_b..l.in_ln_b + h_dim],
        );
        let mut h = vec![0.0f32; batch * h_dim];
        for i in 0..batch * h_dim {
            let v = in_ln[i];
            h[i] = v * sigmoid(v);
        }

        struct BlockCache {
            h_in: Vec<f32>,
            xhat: Vec<f32>,
            invstd: Vec<f32>,
            u: Vec<f32>,
            pre_silu: Vec<f32>,
            z: Vec<f32>,
        }
        let mut b_caches = Vec::with_capacity(l.num_blocks);
        for blk in &l.blocks {
            let h_in = h.clone();
            let (u, xhat, invstd) = layernorm_forward_cache(
                &h_in,
                batch,
                h_dim,
                &self.params[blk.ln_g..blk.ln_g + h_dim],
                &self.params[blk.ln_b..blk.ln_b + h_dim],
            );
            let mut pre_silu = vec![0.0f32; batch * h_dim];
            gemm_nt(batch, h_dim, h_dim, &u, &self.params[blk.w1..blk.w1 + h_dim * h_dim], &mut pre_silu);
            add_bias_inplace(&mut pre_silu, batch, h_dim, &self.params[blk.b1..blk.b1 + h_dim]);
            let mut z = vec![0.0f32; batch * h_dim];
            for i in 0..batch * h_dim {
                let v = pre_silu[i];
                z[i] = v * sigmoid(v);
            }
            let mut delta = vec![0.0f32; batch * h_dim];
            gemm_nt(batch, h_dim, h_dim, &z, &self.params[blk.w2..blk.w2 + h_dim * h_dim], &mut delta);
            add_bias_inplace(&mut delta, batch, h_dim, &self.params[blk.b2..blk.b2 + h_dim]);
            for i in 0..batch * h_dim {
                h[i] = h_in[i] + delta[i];
            }
            b_caches.push(BlockCache { h_in, xhat, invstd, u, pre_silu, z });
        }

        let (out_u, out_xhat, out_invstd) = layernorm_forward_cache(
            &h,
            batch,
            h_dim,
            &self.params[l.out_ln_g..l.out_ln_g + h_dim],
            &self.params[l.out_ln_b..l.out_ln_b + h_dim],
        );
        let mut raw = vec![0.0f32; batch * o_dim];
        gemm_nt(batch, o_dim, h_dim, &out_u, &self.params[l.out_w..l.out_w + o_dim * h_dim], &mut raw);
        add_bias_inplace(&mut raw, batch, o_dim, &self.params[l.out_b..l.out_b + o_dim]);

        // Loss + Exact Projection Backward -> d_raw[batch * o_dim]
        let mut d_raw = vec![0.0f32; batch * o_dim];
        let mut sum_loss = 0.0f64;
        let mut sum_ev_mae = 0.0f64;
        let mut sum_ev_mse = 0.0f64;
        let mut sum_range_mae = 0.0f64;
        let delta_huber = 0.05f64;
        let rake_huber = 0.02f64;
        let mut d_pred = vec![0.0f64; 2 * b];

        for m in 0..batch {
            let xm = &x[m * d_in..(m + 1) * d_in];
            let p0 = &xm[0..b];
            let p1 = &xm[3 * b..4 * b];
            let sq0 = &xm[b..2 * b];
            let sq1 = &xm[4 * b..5 * b];
            let spr_scale = xm[6 * b + 2] as f64;
            let max_extra_rake = xm[6 * b + 7] as f64;
            let rm = &raw[m * o_dim..(m + 1) * o_dim];
            let tm = &tgt[m * 2 * b..(m + 1) * 2 * b];

            let s_rk = sigmoid(rm[2 * b]) as f64;
            let extra_rake = spr_scale * max_extra_rake * s_rk;

            let mut s = 0.0f64;
            for bi in 0..b {
                s += (p0[bi] as f64) * (spr_scale * rm[bi] as f64);
                s += (p1[bi] as f64) * (spr_scale * rm[b + bi] as f64);
            }
            let shift = 0.5 * (s + extra_rake);

            let sum_sq0: f64 = sq0.iter().map(|&v| v as f64).sum::<f64>().max(1e-12);
            let sum_sq1: f64 = sq1.iter().map(|&v| v as f64).sum::<f64>().max(1e-12);

            let mut ev_mae_m = 0.0f64;
            let mut ev_mse_m = 0.0f64;
            let mut rng_err0 = 0.0f64;
            let mut tgt_sum = 0.0f64;

            for p in 0..2 {
                let ps = if p == 0 { p0 } else { p1 };
                let sqs = if p == 0 { sq0 } else { sq1 };
                let inv_sq = 1.0 / if p == 0 { sum_sq0 } else { sum_sq1 };
                for bi in 0..b {
                    let k = p * b + bi;
                    let pb = ps[bi] as f64;
                    let pred_k = spr_scale * (rm[k] as f64) - shift;
                    let tgt_k = tm[k] as f64;
                    if pb > 1e-12 {
                        let err = pred_k - tgt_k;
                        let hi_mult = 1.0 + 1.5 * tgt_k.abs().min(1.5);
                        let wb = (0.5 * pb + 0.5 * (sqs[bi] as f64 * inv_sq)) * hi_mult;
                        let abs_e = err.abs();
                        if abs_e <= delta_huber {
                            sum_loss += wb * 0.5 * err * err / delta_huber;
                            d_pred[k] = wb * err / delta_huber;
                        } else {
                            sum_loss += wb * (abs_e - 0.5 * delta_huber);
                            d_pred[k] = wb * err.signum();
                        }
                        ev_mae_m += 0.5 * pb * abs_e;
                        ev_mse_m += 0.5 * pb * err * err;
                        if p == 0 {
                            rng_err0 += pb * err;
                        }
                        tgt_sum += pb * tgt_k;
                    } else {
                        d_pred[k] = 0.0;
                    }
                }
            }
            sum_ev_mae += ev_mae_m;
            sum_ev_mse += ev_mse_m;
            sum_range_mae += rng_err0.abs();

            // Auxiliary extra-rake loss when uncapped rake is active.
            let mut d_extra_rake = 0.0f64;
            if max_extra_rake > 1e-6 && spr_scale > 1e-6 {
                let tgt_rake = (-tgt_sum).clamp(0.0, max_extra_rake);
                let r_err = extra_rake - tgt_rake;
                let abs_r = r_err.abs();
                if abs_r <= rake_huber {
                    sum_loss += 2.0 * 0.5 * r_err * r_err / rake_huber;
                    d_extra_rake = 2.0 * r_err / rake_huber;
                } else {
                    sum_loss += 2.0 * (abs_r - 0.5 * rake_huber);
                    d_extra_rake = 2.0 * r_err.signum();
                }
            }

            // Backprop through analytical zero-sum / rake projection:
            //   pred[k] = spr_scale * raw[k] - 0.5 * (S + extra_rake)
            let d_shift: f64 = -d_pred.iter().sum::<f64>();
            let d_s = 0.5 * d_shift;
            let d_er_tot = d_extra_rake + 0.5 * d_shift;
            let drm = &mut d_raw[m * o_dim..(m + 1) * o_dim];
            for bi in 0..b {
                drm[bi] = (spr_scale * (d_pred[bi] + d_s * (p0[bi] as f64))) as f32;
                drm[b + bi] = (spr_scale * (d_pred[b + bi] + d_s * (p1[bi] as f64))) as f32;
            }
            drm[2 * b] = (d_er_tot * spr_scale * max_extra_rake * s_rk * (1.0 - s_rk)) as f32;
        }

        // Output Linear backward
        let mut d_out_u = vec![0.0f32; batch * h_dim];
        gemm_nn(batch, h_dim, o_dim, &d_raw, &self.params[l.out_w..l.out_w + o_dim * h_dim], &mut d_out_u);
        gemm_tn_add(o_dim, h_dim, batch, &d_raw, &out_u, &mut grad[l.out_w..l.out_w + o_dim * h_dim]);
        add_bias_grad(&d_raw, batch, o_dim, &mut grad[l.out_b..l.out_b + o_dim]);

        // Output LayerNorm backward -> d_h (`out_ln_b == out_ln_g + h_dim`)
        let mut d_h = vec![0.0f32; batch * h_dim];
        {
            let (dg, db) = grad[l.out_ln_g..l.out_ln_g + 2 * h_dim].split_at_mut(h_dim);
            layernorm_backward(
                &d_out_u,
                &out_xhat,
                &out_invstd,
                &self.params[l.out_ln_g..l.out_ln_g + h_dim],
                batch,
                h_dim,
                &mut d_h,
                dg,
                db,
            );
        }

        // Residual Blocks backward (reverse order)
        let mut d_z = vec![0.0f32; batch * h_dim];
        let mut d_u = vec![0.0f32; batch * h_dim];
        let mut d_h_ln = vec![0.0f32; batch * h_dim];
        for (blk, cache) in l.blocks.iter().zip(b_caches.iter()).rev() {
            // h_out = h_in + delta  => d_delta = d_h, d_h_in starts at d_h
            gemm_nn(batch, h_dim, h_dim, &d_h, &self.params[blk.w2..blk.w2 + h_dim * h_dim], &mut d_z);
            gemm_tn_add(h_dim, h_dim, batch, &d_h, &cache.z, &mut grad[blk.w2..blk.w2 + h_dim * h_dim]);
            add_bias_grad(&d_h, batch, h_dim, &mut grad[blk.b2..blk.b2 + h_dim]);

            // SiLU backward in place on d_z
            for i in 0..batch * h_dim {
                let v = cache.pre_silu[i];
                let s = sigmoid(v);
                d_z[i] *= s * (1.0 + v * (1.0 - s));
            }

            gemm_nn(batch, h_dim, h_dim, &d_z, &self.params[blk.w1..blk.w1 + h_dim * h_dim], &mut d_u);
            gemm_tn_add(h_dim, h_dim, batch, &d_z, &cache.u, &mut grad[blk.w1..blk.w1 + h_dim * h_dim]);
            add_bias_grad(&d_z, batch, h_dim, &mut grad[blk.b1..blk.b1 + h_dim]);

            {
                let (dg, db) = grad[blk.ln_g..blk.ln_g + 2 * h_dim].split_at_mut(h_dim);
                layernorm_backward(
                    &d_u,
                    &cache.xhat,
                    &cache.invstd,
                    &self.params[blk.ln_g..blk.ln_g + h_dim],
                    batch,
                    h_dim,
                    &mut d_h_ln,
                    dg,
                    db,
                );
            }
            for i in 0..batch * h_dim {
                d_h[i] += d_h_ln[i];
            }
        }

        // Input SiLU backward
        for i in 0..batch * h_dim {
            let v = in_ln[i];
            let s = sigmoid(v);
            d_h[i] *= s * (1.0 + v * (1.0 - s));
        }
        // Input LayerNorm backward
        let mut d_in_lin = vec![0.0f32; batch * h_dim];
        {
            let (dg, db) = grad[l.in_ln_g..l.in_ln_g + 2 * h_dim].split_at_mut(h_dim);
            layernorm_backward(
                &d_h,
                &in_xhat,
                &in_invstd,
                &self.params[l.in_ln_g..l.in_ln_g + h_dim],
                batch,
                h_dim,
                &mut d_in_lin,
                dg,
                db,
            );
        }
        // Input Linear backward (only weight/bias grads needed)
        gemm_tn_add(h_dim, d_in, batch, &d_in_lin, x, &mut grad[l.in_w..l.in_w + h_dim * d_in]);
        add_bias_grad(&d_in_lin, batch, h_dim, &mut grad[l.in_b..l.in_b + h_dim]);

        (sum_loss, sum_ev_mae, sum_ev_mse, sum_range_mae)
    }

    /// Save self-contained `SV2TVN02` binary file atomically.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        crate::blueprint::write_file_atomic(path, 1 << 20, |w| {
            w.write_all(TVN_MAGIC)?;
            w.write_all(&(self.num_eq_bins as u32).to_le_bytes())?;
            w.write_all(&(self.layout.hidden_dim as u32).to_le_bytes())?;
            w.write_all(&(self.layout.num_blocks as u32).to_le_bytes())?;
            w.write_all(&(self.layout.feat_dim as u32).to_le_bytes())?;
            w.write_all(&self.val_ev_mae_pct.to_le_bytes())?;
            w.write_all(&self.train_samples.to_le_bytes())?;
            w.write_all(&(self.params.len() as u32).to_le_bytes())?;
            for &v in &self.params {
                w.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        })
    }

    /// Load self-contained `SV2TVN02` binary file.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let f = File::open(path.as_ref())
            .map_err(|e| format!("failed to open turn-net {}: {}", path.as_ref().display(), e))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != TVN_MAGIC {
            return Err("invalid TurnValueNet magic (expected SV2TVN02)".into());
        }
        let read_u32 = |r: &mut BufReader<File>| -> Result<u32, String> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(u32::from_le_bytes(b))
        };
        let read_f32 = |r: &mut BufReader<File>| -> Result<f32, String> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(f32::from_le_bytes(b))
        };
        let num_eq_bins = read_u32(&mut r)? as usize;
        let hidden_dim = read_u32(&mut r)? as usize;
        let num_blocks = read_u32(&mut r)? as usize;
        let feat_dim = read_u32(&mut r)? as usize;
        let val_ev_mae_pct = read_f32(&mut r)?;
        let train_samples = read_u32(&mut r)?;

        let num_buckets = num_eq_bins * NUM_HAND_CLASSES;
        let layout = NetLayout::new(num_buckets, hidden_dim, num_blocks);
        if feat_dim != layout.feat_dim {
            return Err(format!(
                "TurnValueNet feat_dim mismatch: file {} vs expected {}",
                feat_dim, layout.feat_dim
            ));
        }
        let n_params = read_u32(&mut r)? as usize;
        if n_params != layout.total_params {
            return Err(format!(
                "TurnValueNet param count mismatch: file {} vs expected {}",
                n_params, layout.total_params
            ));
        }
        let mut params = vec![0.0f32; n_params];
        let mut buf = vec![0u8; n_params * 4];
        r.read_exact(&mut buf).map_err(|e| e.to_string())?;
        for (i, ch) in buf.chunks_exact(4).enumerate() {
            params[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        }
        let mut net = Self {
            layout,
            num_eq_bins,
            params,
            gpu: None,
            val_ev_mae_pct,
            train_samples,
        };
        let _ = net.enable_gpu();
        Ok(net)
    }
}

#[inline]
fn add_bias_inplace(y: &mut [f32], batch: usize, dim: usize, bias: &[f32]) {
    for m in 0..batch {
        let row = &mut y[m * dim..(m + 1) * dim];
        for j in 0..dim {
            row[j] += bias[j];
        }
    }
}

#[inline]
fn add_bias_grad(dy: &[f32], batch: usize, dim: usize, db: &mut [f32]) {
    for m in 0..batch {
        let row = &dy[m * dim..(m + 1) * dim];
        for j in 0..dim {
            db[j] += row[j];
        }
    }
}

#[inline]
fn layernorm_forward(x: &[f32], batch: usize, dim: usize, g: &[f32], b: &[f32], out: &mut [f32]) {
    let inv_d = 1.0f32 / dim as f32;
    for m in 0..batch {
        let xr = &x[m * dim..(m + 1) * dim];
        let or = &mut out[m * dim..(m + 1) * dim];
        let mut mean = 0.0f32;
        for &v in xr {
            mean += v;
        }
        mean *= inv_d;
        let mut var = 0.0f32;
        for &v in xr {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0f32 / (var * inv_d + 1e-5).sqrt();
        for j in 0..dim {
            or[j] = ((xr[j] - mean) * inv_std) * g[j] + b[j];
        }
    }
}

fn layernorm_forward_cache(
    x: &[f32],
    batch: usize,
    dim: usize,
    g: &[f32],
    b: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let inv_d = 1.0f32 / dim as f32;
    let mut out = vec![0.0f32; batch * dim];
    let mut xhat = vec![0.0f32; batch * dim];
    let mut invstd = vec![0.0f32; batch];
    for m in 0..batch {
        let xr = &x[m * dim..(m + 1) * dim];
        let or = &mut out[m * dim..(m + 1) * dim];
        let hr = &mut xhat[m * dim..(m + 1) * dim];
        let mut mean = 0.0f32;
        for &v in xr {
            mean += v;
        }
        mean *= inv_d;
        let mut var = 0.0f32;
        for &v in xr {
            let d = v - mean;
            var += d * d;
        }
        let is = 1.0f32 / (var * inv_d + 1e-5).sqrt();
        invstd[m] = is;
        for j in 0..dim {
            let xh = (xr[j] - mean) * is;
            hr[j] = xh;
            or[j] = xh * g[j] + b[j];
        }
    }
    (out, xhat, invstd)
}

fn layernorm_backward(
    dy: &[f32],
    xhat: &[f32],
    invstd: &[f32],
    g: &[f32],
    batch: usize,
    dim: usize,
    dx: &mut [f32],
    dg: &mut [f32],
    db: &mut [f32],
) {
    let inv_d = 1.0f32 / dim as f32;
    for m in 0..batch {
        let dyr = &dy[m * dim..(m + 1) * dim];
        let xhr = &xhat[m * dim..(m + 1) * dim];
        let dxr = &mut dx[m * dim..(m + 1) * dim];
        let is = invstd[m];
        let mut mean_u = 0.0f32;
        let mut mean_ux = 0.0f32;
        for j in 0..dim {
            let d = dyr[j];
            let xh = xhr[j];
            dg[j] += d * xh;
            db[j] += d;
            let u = d * g[j];
            mean_u += u;
            mean_ux += u * xh;
        }
        mean_u *= inv_d;
        mean_ux *= inv_d;
        for j in 0..dim {
            let u = dyr[j] * g[j];
            dxr[j] = is * (u - mean_u - xhr[j] * mean_ux);
        }
    }
}

// ============================================================================
// Binary Turn PBS Dataset (`SV2TDT01`) + Exact Data Generator
// ============================================================================

#[derive(Clone)]
pub struct TurnSample {
    pub board4: [u8; 4],
    pub pot_chips: i32,
    pub eff_chips: i32,
    pub rake_pct: f32,
    pub rake_cap_chips: i32,
    pub exploit_pct: f32,
    pub within_bkt_mae: f32,
    pub x: Vec<f32>,
    pub tgt: Vec<f32>,
}

pub struct TurnDataset {
    pub num_eq_bins: usize,
    pub num_buckets: usize,
    pub feat_dim: usize,
    pub samples: Vec<TurnSample>,
}

impl TurnDataset {
    pub fn save<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        crate::blueprint::write_file_atomic(path, 1 << 20, |w| {
            w.write_all(TDT_MAGIC)?;
            w.write_all(&(self.num_eq_bins as u32).to_le_bytes())?;
            w.write_all(&(self.feat_dim as u32).to_le_bytes())?;
            w.write_all(&(self.samples.len() as u32).to_le_bytes())?;
            for s in &self.samples {
                w.write_all(&s.board4)?;
                w.write_all(&s.pot_chips.to_le_bytes())?;
                w.write_all(&s.eff_chips.to_le_bytes())?;
                w.write_all(&s.rake_pct.to_le_bytes())?;
                w.write_all(&s.rake_cap_chips.to_le_bytes())?;
                w.write_all(&s.exploit_pct.to_le_bytes())?;
                w.write_all(&s.within_bkt_mae.to_le_bytes())?;
                for &v in &s.x {
                    w.write_all(&v.to_le_bytes())?;
                }
                for &v in &s.tgt {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
            Ok(())
        })
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let f = File::open(path.as_ref())
            .map_err(|e| format!("failed to open dataset {}: {}", path.as_ref().display(), e))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != TDT_MAGIC {
            return Err("invalid TurnDataset magic (expected SV2TDT02)".into());
        }
        let read_u32 = |r: &mut BufReader<File>| -> Result<u32, String> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(u32::from_le_bytes(b))
        };
        let read_i32 = |r: &mut BufReader<File>| -> Result<i32, String> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(i32::from_le_bytes(b))
        };
        let read_f32 = |r: &mut BufReader<File>| -> Result<f32, String> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(f32::from_le_bytes(b))
        };
        let num_eq_bins = read_u32(&mut r)? as usize;
        let num_buckets = num_eq_bins * NUM_HAND_CLASSES;
        let feat_dim = read_u32(&mut r)? as usize;
        let n_samples = read_u32(&mut r)? as usize;
        if feat_dim != 6 * num_buckets + NUM_GLOBAL_SCALARS {
            return Err("TurnDataset feat_dim mismatch".into());
        }
        let mut samples = Vec::with_capacity(n_samples);
        let mut x_buf = vec![0u8; feat_dim * 4];
        let mut t_buf = vec![0u8; 2 * num_buckets * 4];
        for _ in 0..n_samples {
            let mut board4 = [0u8; 4];
            r.read_exact(&mut board4).map_err(|e| e.to_string())?;
            let pot_chips = read_i32(&mut r)?;
            let eff_chips = read_i32(&mut r)?;
            let rake_pct = read_f32(&mut r)?;
            let rake_cap_chips = read_i32(&mut r)?;
            let exploit_pct = read_f32(&mut r)?;
            let within_bkt_mae = read_f32(&mut r)?;
            r.read_exact(&mut x_buf).map_err(|e| e.to_string())?;
            r.read_exact(&mut t_buf).map_err(|e| e.to_string())?;
            let mut x = vec![0.0f32; feat_dim];
            for (i, ch) in x_buf.chunks_exact(4).enumerate() {
                x[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
            let mut tgt = vec![0.0f32; 2 * num_buckets];
            for (i, ch) in t_buf.chunks_exact(4).enumerate() {
                tgt[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
            samples.push(TurnSample {
                board4,
                pot_chips,
                eff_chips,
                rake_pct,
                rake_cap_chips,
                exploit_pct,
                within_bkt_mae,
                x,
                tgt,
            });
        }
        Ok(Self {
            num_eq_bins,
            num_buckets,
            feat_dim,
            samples,
        })
    }
}

/// Heuristic preflop class strength score in `[0, 1]` for generating realistic HU & 6-max
/// preflop ranges (pairs, broadways, suited aces/kings/connectors, gappers).
pub(crate) fn preflop_class_strength(cls: usize) -> f32 {
    let r = cls / 13;
    let c = cls % 13;
    let hi = (12 - r.min(c)) as f32; // 0=2 .. 12=A
    let lo = (12 - r.max(c)) as f32;
    let is_pair = r == c;
    let is_suited = r < c;
    let gap = (hi - lo).abs();

    let mut score = if is_pair {
        0.56 + 0.44 * (hi / 12.0).powf(0.85)
    } else {
        let mut s = 0.08 + 0.42 * (hi / 12.0).powf(1.25) + 0.24 * (lo / 12.0).powf(1.1);
        if is_suited {
            s += 0.12;
        }
        if gap <= 1.0 && lo >= 2.0 {
            s += 0.08;
        } else if gap <= 2.0 && lo >= 3.0 {
            s += 0.04;
        } else if gap >= 4.0 {
            s -= 0.05;
        }
        if hi == 12.0 && is_suited {
            s += 0.07; // Axs playability
        }
        if hi == 11.0 && is_suited && lo >= 4.0 {
            s += 0.03;
        }
        s
    };
    score = score.clamp(0.0, 1.0);
    score
}

/// Sample realistic preflop `(oop_169, ip_169, flop_pot_bb, eff_bb, rake_pct, rake_cap_bb)`
/// across HU 200bb unraked, 100bb raked/unraked, 60bb/40bb, SRP, 3-bet, 4-bet, limped & iso pots.
fn sample_preflop_scenario(rng: &mut Rng) -> ([f32; 169], [f32; 169], f64, f64, f64, f64) {
    let mut base_str = [0.0f32; 169];
    for cls in 0..169 {
        base_str[cls] = preflop_class_strength(cls);
    }

    // Helper: soft threshold range [lo_cut .. hi_cut] with jitter.
    let make_range = |rng: &mut Rng, lo_cut: f32, hi_cut: f32, cap_prob: f32| -> [f32; 169] {
        let mut w = [0.0f32; 169];
        for cls in 0..169 {
            let s = base_str[cls] + (rng.next_f32() - 0.5) * 0.07;
            if s < lo_cut {
                continue;
            }
            let p_in = ((s - lo_cut) / 0.09).clamp(0.0, 1.0);
            let p_top = if s > hi_cut {
                (1.0 - ((s - hi_cut) / 0.08).clamp(0.0, 1.0)) * (1.0 - cap_prob) + cap_prob
            } else {
                1.0
            };
            let wt = p_in * p_top * (0.65 + 0.35 * rng.next_f32());
            if wt > 0.03 {
                w[cls] = wt.min(1.0);
            }
        }
        w
    };

    // Choose rake regime (60% unraked HU/MTT/OpenPoker, 40% raked 5%/3bb online cash).
    let is_raked = rng.next_f32() < 0.40;
    let (rake_pct, rake_cap_bb) = if is_raked { (0.05, 3.0) } else { (0.0, 0.0) };

    // Choose effective stack depth across full 10-350bb range (MTT short -> 100bb -> 200bb HU -> 300bb deep).
    let u_stack = rng.next_f32();
    let total_stack_bb: f64 = if u_stack < 0.12 {
        // Deep 220-350bb (200-300bb cash, early MTT deepstacks, deep OpenPoker tables)
        220.0 + (rng.next_f64() * 130.0)
    } else if !is_raked && u_stack < 0.54 {
        // Heavy focus on HU 200bb (our frozen hu_flop benchmark & GTO Wizard depth!)
        180.0 + (rng.next_f64() * 40.0)
    } else if u_stack < 0.78 {
        80.0 + (rng.next_f64() * 50.0)
    } else if u_stack < 0.91 {
        30.0 + (rng.next_f64() * 50.0)
    } else {
        10.0 + (rng.next_f64() * 20.0)
    };

    // Choose preflop pot archetype (SRPs, OOP & IP 3-bet pots, 4-bet pots, limped, OOP-iso & IP-iso).
    let u_pot = rng.next_f32();
    if u_pot < 0.34 {
        // HU / 6-max / 8-max / MTT SRP: IP opens, OOP defends condensed (3-betting top ~14%).
        let pot = 4.5 + rng.next_f64() * 3.0;
        let ip_lo = 0.24 + rng.next_f32() * 0.20;
        let ip = make_range(rng, ip_lo, 1.1, 1.0);
        let oop_lo = 0.26 + rng.next_f32() * 0.18;
        let oop_hi = 0.80 + rng.next_f32() * 0.08;
        let oop = make_range(rng, oop_lo, oop_hi, 0.20);
        (oop, ip, pot, (total_stack_bb - pot * 0.5).max(3.0), rake_pct, rake_cap_bb)
    } else if u_pot < 0.65 {
        // 3-bet pot: 65% OOP 3-bet vs IP call (BvB/HU/BB), 35% IP 3-bet vs OOP open-call (6m/8m CO/BTN vs EP).
        let pot = (16.0 + rng.next_f64() * 10.0).min(total_stack_bb * 0.75);
        let ip_is_3bettor = rng.next_f32() < 0.35;
        let agg_lo = 0.64 + rng.next_f32() * 0.08;
        let mut agg = make_range(rng, agg_lo, 1.1, 1.0);
        // Add polarized suited bluff 3-bets (A2s-A5s, suited connectors/gappers).
        for cls in 0..169 {
            let r = cls / 13;
            let c = cls % 13;
            if r < c && base_str[cls] > 0.36 && base_str[cls] < 0.62 && rng.next_f32() < 0.32 {
                agg[cls] = agg[cls].max(0.25 + 0.65 * rng.next_f32());
            }
        }
        let def_lo = 0.46 + rng.next_f32() * 0.12;
        let def_hi = 0.86 + rng.next_f32() * 0.07;
        let def = make_range(rng, def_lo, def_hi, 0.30);
        let (oop, ip) = if ip_is_3bettor { (def, agg) } else { (agg, def) };
        (oop, ip, pot, (total_stack_bb - pot * 0.5).max(3.0), rake_pct, rake_cap_bb)
    } else if u_pot < 0.80 {
        // 4-bet pot: narrow, polarized/top-heavy ranges, low-to-medium SPR.
        let pot = (38.0 + rng.next_f64() * 18.0).min(total_stack_bb * 0.85);
        let oop_lo = 0.74 + rng.next_f32() * 0.07;
        let mut oop = make_range(rng, oop_lo, 1.1, 1.0);
        let ip_lo = 0.72 + rng.next_f32() * 0.08;
        let mut ip = make_range(rng, ip_lo, 1.1, 1.0);
        for cls in 0..169 {
            let r = cls / 13;
            let c = cls % 13;
            if r < c && r == 0 && c >= 7 && rng.next_f32() < 0.45 {
                oop[cls] = oop[cls].max(0.35 + 0.55 * rng.next_f32());
                ip[cls] = ip[cls].max(0.35 + 0.55 * rng.next_f32());
            }
        }
        (oop, ip, pot, (total_stack_bb - pot * 0.5).max(3.0), rake_pct, rake_cap_bb)
    } else if u_pot < 0.87 {
        // Limped pot (HU BvB 2bb or MTT/ante/overlimp 2.5-4.5bb): very wide capped ranges, high SPR!
        let pot = 2.0 + rng.next_f64() * 2.5;
        let oop_lo = 0.12 + rng.next_f32() * 0.14;
        let oop = make_range(rng, oop_lo, 0.76, 0.25);
        let ip_lo = 0.14 + rng.next_f32() * 0.14;
        let ip = make_range(rng, ip_lo, 0.74, 0.20);
        (oop, ip, pot, (total_stack_bb - pot * 0.5).max(3.0), rake_pct, rake_cap_bb)
    } else if u_pot < 0.93 {
        // OOP Limp-Iso pot (SB limp -> BB iso-raise): medium SPR, OOP linear-polarized vs IP capped.
        let pot = 7.0 + rng.next_f64() * 4.0;
        let oop_lo = 0.44 + rng.next_f32() * 0.14;
        let oop = make_range(rng, oop_lo, 1.1, 1.0);
        let ip_lo = 0.22 + rng.next_f32() * 0.14;
        let ip = make_range(rng, ip_lo, 0.76, 0.15);
        (oop, ip, pot, (total_stack_bb - pot * 0.5).max(3.0), rake_pct, rake_cap_bb)
    } else {
        // IP Limp-Iso pot (UTG/HJ/CO capped limper -> CO/BTN iso-raise): #1 live/weak-field 6m/8m pot!
        let pot = 7.5 + rng.next_f64() * 5.0;
        let ip_lo = 0.42 + rng.next_f32() * 0.14;
        let ip = make_range(rng, ip_lo, 1.1, 1.0);
        let oop_lo = 0.20 + rng.next_f32() * 0.15;
        let oop = make_range(rng, oop_lo, 0.74, 0.12);
        (oop, ip, pot, (total_stack_bb - pot * 0.5).max(3.0), rake_pct, rake_cap_bb)
    }
}

/// Fast approximate Flop hand strength + draw score for every live combo on `b3`
/// (used to apply realistic Flop continuation / check-call / check-raise / polarization filters).
fn fast_flop_strength_and_draw(
    hole: [u8; 2],
    b3: [u8; 3],
    rng: &mut Rng,
) -> (f32, f32) {
    let mut b_suit = [0u8; 4];
    let mut rank_mask = 0u16;
    for &c in &b3 {
        b_suit[card_suit(c) as usize] += 1;
        rank_mask |= 1u16 << card_rank(c);
    }
    let mut h_suit = b_suit;
    h_suit[card_suit(hole[0]) as usize] += 1;
    h_suit[card_suit(hole[1]) as usize] += 1;
    let full_mask = rank_mask | (1u16 << card_rank(hole[0])) | (1u16 << card_rank(hole[1]));
    let max_s = *h_suit.iter().max().unwrap_or(&0);
    let max_bs = *b_suit.iter().max().unwrap_or(&0);
    let fd = if max_s >= 4 && max_s > max_bs { 1.0f32 } else if max_s == 3 && max_s > max_bs { 0.25 } else { 0.0 };
    let max_sw = STRAIGHT_WINDOWS.iter().map(|&w| (full_mask & w).count_ones()).max().unwrap_or(0);
    let sd = if max_sw >= 4 { 0.8f32 } else if max_sw == 3 { 0.2 } else { 0.0 };
    let draw = fd.max(sd);

    // Quick 6-sample Monte Carlo Flop equity vs random villain hand (~1 us).
    let dead: u64 = (1u64 << hole[0])
        | (1u64 << hole[1])
        | (1u64 << b3[0])
        | (1u64 << b3[1])
        | (1u64 << b3[2]);
    let mut avail = [0u8; 47];
    let mut na = 0usize;
    for c in 0..52u8 {
        if (dead >> c) & 1 == 0 {
            avail[na] = c;
            na += 1;
        }
    }
    let mut wins = 0.0f32;
    const N_SAMP: usize = 8;
    for _ in 0..N_SAMP {
        let i0 = rng.gen_range_usize(na);
        let mut i1 = rng.gen_range_usize(na - 1);
        if i1 >= i0 { i1 += 1; }
        let mut i2 = rng.gen_range_usize(na - 2);
        let (lo0, hi0) = if i0 < i1 { (i0, i1) } else { (i1, i0) };
        if i2 >= lo0 { i2 += 1; }
        if i2 >= hi0 { i2 += 1; }
        let mut i3 = rng.gen_range_usize(na - 3);
        let mut excl = [i0, i1, i2];
        excl.sort_unstable();
        for &e in &excl {
            if i3 >= e { i3 += 1; }
        }
        let t = avail[i0];
        let r = avail[i1];
        let o1 = avail[i2];
        let o2 = avail[i3];
        let hs = evaluate7([hole[0], hole[1], b3[0], b3[1], b3[2], t, r]);
        let os = evaluate7([o1, o2, b3[0], b3[1], b3[2], t, r]);
        if hs > os {
            wins += 1.0;
        } else if hs == os {
            wins += 0.5;
        }
    }
    (wins / N_SAMP as f32, draw)
}

/// Apply realistic Flop action filtering to `(oop_combos, ip_combos)` and return updated
/// `(turn_pot_bb, turn_eff_bb)` matching the sampled Flop action line.
fn simulate_flop_line(
    b3: [u8; 3],
    b4_turn: u8,
    oop_cls: &[f32; 169],
    ip_cls: &[f32; 169],
    flop_pot_bb: f64,
    flop_eff_bb: f64,
    rng: &mut Rng,
) -> Option<(Vec<(u16, f32)>, Vec<(u16, f32)>, f64, f64)> {
    let b4_mask: u64 =
        (1u64 << b3[0]) | (1u64 << b3[1]) | (1u64 << b3[2]) | (1u64 << b4_turn);

    let mut raw_ranges: [Vec<(u16, f32, f32, f32)>; 2] = [Vec::new(), Vec::new()];
    for cidx in 0..NUM_COMBOS {
        let (c1, c2) = combo_cards(cidx);
        if ((b4_mask >> c1) & 1 != 0) || ((b4_mask >> c2) & 1 != 0) {
            continue;
        }
        let cls = preflop_class_169(c1, c2);
        let w0 = oop_cls[cls];
        let w1 = ip_cls[cls];
        if w0 <= 1e-4 && w1 <= 1e-4 {
            continue;
        }
        let (s, d) = fast_flop_strength_and_draw([c1, c2], b3, rng);
        if w0 > 1e-4 {
            raw_ranges[0].push((cidx as u16, w0, s, d));
        }
        if w1 > 1e-4 {
            raw_ranges[1].push((cidx as u16, w1, s, d));
        }
    }
    if raw_ranges[0].len() < 12 || raw_ranges[1].len() < 12 {
        return None;
    }

    // Sample a Flop action line:
    //   0: x-x (pot unchanged)
    //   1: x-b(small 25-40%)-c
    //   2: x-b(med 60-80%)-c
    //   3: x-b(overbet 110-150%)-c
    //   4: x-b-r-c (OOP check-raise & IP call -> OOP polarized, IP condensed)
    //   5: b-c (OOP c-bet/donk & IP call)
    //   6: b-r-c (OOP c-bet, IP raise, OOP call -> IP polarized, OOP condensed)
    //   7: Broad / CFR-iterate perturbed line (keeps intermediate CFR iterates in-distribution!)
    let u = rng.next_f32();
    let (line_id, add_each_bb): (u8, f64) = if u < 0.21 {
        (0, 0.0)
    } else if u < 0.38 {
        (1, flop_pot_bb * (0.22 + 0.20 * rng.next_f64()))
    } else if u < 0.55 {
        (2, flop_pot_bb * (0.55 + 0.30 * rng.next_f64()))
    } else if u < 0.67 {
        (3, flop_pot_bb * (1.05 + 0.50 * rng.next_f64()))
    } else if u < 0.75 {
        let bet = flop_pot_bb * (0.33 + 0.45 * rng.next_f64());
        (4, bet * (2.6 + 1.2 * rng.next_f64()))
    } else if u < 0.83 {
        (5, flop_pot_bb * (0.25 + 0.55 * rng.next_f64()))
    } else if u < 0.90 {
        let bet = flop_pot_bb * (0.25 + 0.45 * rng.next_f64());
        (6, bet * (2.6 + 1.2 * rng.next_f64()))
    } else {
        let mult = if rng.next_f32() < 0.35 { 0.0 } else { 0.25 + 1.2 * rng.next_f64() };
        (7, flop_pot_bb * mult)
    };

    // Ensure non-zero Turn stack behind (at least 0.15 * pot or 1bb).
    let clamped_add = if add_each_bb >= flop_eff_bb * 0.92 {
        if flop_eff_bb <= flop_pot_bb * 0.25 {
            0.0
        } else {
            flop_eff_bb * (0.25 + 0.45 * rng.next_f64())
        }
    } else {
        add_each_bb
    };
    let turn_pot_bb = flop_pot_bb + 2.0 * clamped_add;
    let turn_eff_bb = (flop_eff_bb - clamped_add).max(0.5);

    let mut out = [Vec::new(), Vec::new()];
    for p in 0..2 {
        let mut filtered = Vec::with_capacity(raw_ranges[p].len());
        for &(cidx, w, s, d) in &raw_ranges[p] {
            let mult = match (line_id, p) {
                (0, 0) => {
                    // OOP check (weak/med + slowplays)
                    if s > 0.78 { 0.35 + 0.45 * rng.next_f32() } else { 0.70 + 0.30 * rng.next_f32() }
                }
                (0, 1) => {
                    // IP check-back (medium showdown + some weak/traps)
                    if s > 0.82 {
                        0.25 + 0.35 * rng.next_f32()
                    } else if s < 0.30 && d < 0.5 {
                        0.40 + 0.40 * rng.next_f32()
                    } else {
                        0.75 + 0.25 * rng.next_f32()
                    }
                }
                (1, 0) => {
                    // OOP calls small bet (folds bottom trash)
                    if s > 0.30 || d > 0.35 { 0.85 + 0.15 * rng.next_f32() } else { 0.12 + 0.25 * rng.next_f32() }
                }
                (1, 1) => {
                    // IP small range c-bet
                    if s > 0.40 || d > 0.20 { 0.80 + 0.20 * rng.next_f32() } else { 0.45 + 0.40 * rng.next_f32() }
                }
                (2, 0) => {
                    // OOP calls medium bet (condensed: drops trash & raises some monsters)
                    if s > 0.86 {
                        0.55 + 0.35 * rng.next_f32()
                    } else if s > 0.42 || d >= 0.75 {
                        0.85 + 0.15 * rng.next_f32()
                    } else if s > 0.30 || d >= 0.25 {
                        0.28 + 0.35 * rng.next_f32()
                    } else {
                        0.03 * rng.next_f32()
                    }
                }
                (2, 1) => {
                    // IP medium polarized c-bet
                    if s > 0.68 || d >= 0.75 {
                        0.85 + 0.15 * rng.next_f32()
                    } else if s < 0.32 && d >= 0.20 {
                        0.45 + 0.35 * rng.next_f32()
                    } else if s < 0.28 {
                        0.18 + 0.25 * rng.next_f32()
                    } else {
                        0.25 + 0.35 * rng.next_f32()
                    }
                }
                (3, 0) => {
                    // OOP calls overbet (tight bluff-catchers + strong hands + nut draws)
                    if s > 0.56 || d >= 0.75 {
                        0.85 + 0.15 * rng.next_f32()
                    } else if s > 0.44 {
                        0.25 + 0.35 * rng.next_f32()
                    } else {
                        0.02 * rng.next_f32()
                    }
                }
                (3, 1) => {
                    // IP overbet: strongly polarized!
                    if s > 0.78 || d >= 0.75 {
                        0.90 + 0.10 * rng.next_f32()
                    } else if s < 0.26 {
                        0.30 + 0.45 * rng.next_f32()
                    } else {
                        0.06 + 0.14 * rng.next_f32()
                    }
                }
                (4, 0) => {
                    // OOP check-raise polarized!
                    if s > 0.80 || d >= 0.75 {
                        0.85 + 0.15 * rng.next_f32()
                    } else if s < 0.34 && d >= 0.20 {
                        0.40 + 0.45 * rng.next_f32()
                    } else {
                        0.04 * rng.next_f32()
                    }
                }
                (4, 1) => {
                    // IP calls check-raise (strong + draws + medium-strong)
                    if s > 0.62 || d >= 0.75 {
                        0.85 + 0.15 * rng.next_f32()
                    } else if s > 0.45 {
                        0.30 + 0.35 * rng.next_f32()
                    } else {
                        0.02 * rng.next_f32()
                    }
                }
                (5, 0) => {
                    // OOP c-bet / donk (3-bet pot c-bet or lead)
                    if s > 0.62 || d >= 0.70 {
                        0.80 + 0.20 * rng.next_f32()
                    } else if s < 0.30 {
                        0.25 + 0.35 * rng.next_f32()
                    } else {
                        0.35 + 0.35 * rng.next_f32()
                    }
                }
                (5, 1) => {
                    // IP calls OOP bet
                    if s > 0.38 || d >= 0.50 {
                        0.85 + 0.15 * rng.next_f32()
                    } else if s > 0.26 {
                        0.25 + 0.35 * rng.next_f32()
                    } else {
                        0.04 * rng.next_f32()
                    }
                }
                (6, 0) => {
                    // OOP calls IP raise vs OOP c-bet (strong + draws + medium-strong)
                    if s > 0.62 || d >= 0.75 {
                        0.85 + 0.15 * rng.next_f32()
                    } else if s > 0.45 {
                        0.30 + 0.35 * rng.next_f32()
                    } else {
                        0.02 * rng.next_f32()
                    }
                }
                (6, 1) => {
                    // IP raises OOP c-bet polarized!
                    if s > 0.80 || d >= 0.75 {
                        0.85 + 0.15 * rng.next_f32()
                    } else if s < 0.34 && d >= 0.20 {
                        0.40 + 0.45 * rng.next_f32()
                    } else {
                        0.04 * rng.next_f32()
                    }
                }
                _ => {
                    // Broad / Dirichlet-like perturbed ranges covering intermediate CFR iterates!
                    let r1 = rng.next_f32();
                    let r2 = rng.next_f32();
                    (r1 * r2).max(0.02)
                }
            };
            let nw = w * mult;
            if nw > 0.015 {
                filtered.push((cidx, nw.min(1.0)));
            }
        }
        // Fallback if filter was too aggressive: keep top combos.
        if filtered.len() < 12 {
            filtered.clear();
            for &(cidx, w, _, _) in &raw_ranges[p] {
                if w > 0.05 {
                    filtered.push((cidx, w));
                }
            }
        }
        if filtered.len() < 8 {
            return None;
        }
        // Cap ultra-wide ranges softly? No! Keep full combo realism — exact_hu handles up to 900 combos.
        out[p] = filtered;
    }

    Some((out[0].clone(), out[1].clone(), turn_pot_bb, turn_eff_bb))
}

/// Generate `num_samples` exact Turn PBS training records in parallel using `exact_hu`.
/// Uses dynamic live-equity x 4-class river-potential bucketing (`num_buckets = num_eq_bins * 4`).
pub fn generate_turn_dataset(
    num_eq_bins: usize,
    num_samples: usize,
    target_exploit_pct: f64,
    max_iters: u64,
    seed: u64,
    num_threads: usize,
    verbose: bool,
) -> Result<TurnDataset, String> {
    if num_eq_bins < 4 {
        return Err("num_eq_bins must be >= 4".into());
    }
    let num_buckets = num_eq_bins * NUM_HAND_CLASSES;
    let feat_dim = 6 * num_buckets + NUM_GLOBAL_SCALARS;
    init_tables();

    let nt = num_threads.max(1);
    let done = AtomicUsize::new(0);
    let collected: Mutex<Vec<TurnSample>> = Mutex::new(Vec::with_capacity(num_samples));
    let t0 = Instant::now();

    // L3-resident polarized Turn menu (`50%` geometric / `125%` overbet + `60%` raise):
    // matches wide exact_hu Turn EVs to <0.15% pot while keeping all 8 threads inside L3 cache (~5x faster!).
    let turn_menu_deep = StreetMenu {
        bet_pcts: vec![50.0, 125.0],
        raise_pcts: vec![60.0],
        bet_allin: false,
        raise_allin: true,
        max_raises: 2,
    };
    let turn_menu_shallow = StreetMenu {
        bet_pcts: vec![33.0, 75.0],
        raise_pcts: vec![60.0],
        bet_allin: true,
        raise_allin: true,
        max_raises: 2,
    };

    std::thread::scope(|s| {
        for tid in 0..nt {
            let done = &done;
            let collected = &collected;
            let turn_menu_deep = &turn_menu_deep;
            let turn_menu_shallow = &turn_menu_shallow;
            s.spawn(move || {
                let mut rng = Rng::seed_from_u64(
                    seed ^ ((tid as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)),
                );
                let mut local_buf = Vec::with_capacity(32);
                let mut deck4 = [0u8; 4];

                loop {
                    let cur = done.load(Ordering::Relaxed);
                    if cur >= num_samples {
                        break;
                    }
                    rng.deal_cards(&mut deck4);
                    let b3 = [deck4[0], deck4[1], deck4[2]];
                    let turn_c = deck4[3];
                    let board4 = [b3[0], b3[1], b3[2], turn_c];

                    let (oop_cls, ip_cls, flop_pot, flop_eff, rake_pct, rake_cap_bb) =
                        sample_preflop_scenario(&mut rng);
                    let Some((r0, r1, turn_pot_bb, turn_eff_bb)) =
                        simulate_flop_line(b3, turn_c, &oop_cls, &ip_cls, flop_pot, flop_eff, &mut rng)
                    else {
                        continue;
                    };

                    let pot_chips = (turn_pot_bb * CHIPS_PER_BB as f64).round().max(100.0) as i32;
                    let eff_chips = (turn_eff_bb * CHIPS_PER_BB as f64).round().max(100.0) as i32;
                    let rake_cap_chips = (rake_cap_bb * CHIPS_PER_BB as f64).round().max(0.0) as i32;
                    let spr = eff_chips as f64 / (pot_chips.max(1) as f64);
                    let menu = if spr <= 2.5 {
                        turn_menu_shallow.clone()
                    } else {
                        turn_menu_deep.clone()
                    };

                    let req = SearchRequest {
                        board: board4.to_vec(),
                        starting_pot_chips: pot_chips,
                        stacks_chips: vec![eff_chips, eff_chips],
                        ranges: vec![r0, r1],
                        preflop_key: None,
                        menu,
                        actions_so_far: Vec::new(),
                        rake_pct,
                        rake_cap_chips,
                        bubble_factors: vec![1.0, 1.0],
                        allin_frac: 0.67,
                        time_budget_ms: 15_000,
                        max_iterations: max_iters,
                        target_exploit_pct: Some(target_exploit_pct),
                        safe_resolve: false,
                        num_threads: 1,
                        seed: rng.next_u64(),
                        k_continuations: 4,
                        allow_oop_donk: true,
                        carry_only: false,
                        hero_player: None,
                        hero_combo: None,
                    };

                    let Some(res) = solve_exact_hu_turn_cfvs(&req) else {
                        continue;
                    };

                    // Compute exact dynamic (live checkdown equity bin x 4-class potential) Turn buckets.
                    let mut bkts = [
                        Vec::with_capacity(res.cards[0].len()),
                        Vec::with_capacity(res.cards[1].len()),
                    ];
                    for p in 0..2 {
                        for (i, &(c1, c2)) in res.cards[p].iter().enumerate() {
                            let hc = turn_hand_class_4([c1, c2], board4);
                            bkts[p].push(live_turn_bucket(res.eq_checkdown[p][i], hc, num_eq_bins));
                        }
                    }

                    let b_tex = board4_texture_scalars(board4);
                    let pot_f = pot_chips as f64;
                    let eff_f = eff_chips as f64;
                    let rcap_f = rake_cap_chips as f64;
                    let mut x = vec![0.0f32; feat_dim];
                    let ok = extract_turn_features(
                        num_buckets,
                        &b_tex,
                        pot_f,
                        eff_f,
                        rake_pct,
                        rcap_f,
                        &[&bkts[0], &bkts[1]],
                        &[&res.init_weights[0], &res.init_weights[1]],
                        &[&res.denom[0], &res.denom[1]],
                        &[&res.eq_checkdown[0], &res.eq_checkdown[1]],
                        &mut x,
                    );
                    if !ok {
                        continue;
                    }

                    let rake_at_pot = if rake_pct > 0.0 {
                        (pot_f * rake_pct).min(rcap_f)
                    } else {
                        0.0
                    };
                    let pot_net = pot_f - rake_at_pot;

                    // Aggregate exact pair-weighted pot-normalized bucket residual targets + measure
                    // irreducible within-bucket combo residual MAE.
                    let mut tgt = vec![0.0f32; 2 * num_buckets];
                    let mut b_wsum = vec![0.0f64; 2 * num_buckets];
                    let mut b_vsum = vec![0.0f64; 2 * num_buckets];
                    for p in 0..2 {
                        for i in 0..res.cards[p].len() {
                            let pw = (res.init_weights[p][i] as f64) * res.denom[p][i];
                            if pw <= 0.0 {
                                continue;
                            }
                            let u_cd = res.eq_checkdown[p][i] * pot_net;
                            let dv = (res.ev_eq_chips[p][i] - u_cd) / pot_f;
                            let k = p * num_buckets + (bkts[p][i] as usize).min(num_buckets - 1);
                            b_wsum[k] += pw;
                            b_vsum[k] += pw * dv;
                        }
                    }
                    for k in 0..2 * num_buckets {
                        if b_wsum[k] > 1e-12 {
                            tgt[k] = (b_vsum[k] / b_wsum[k]) as f32;
                        }
                    }
                    let mut wb_err = 0.0f64;
                    let mut wb_tot = 0.0f64;
                    for p in 0..2 {
                        for i in 0..res.cards[p].len() {
                            let pw = (res.init_weights[p][i] as f64) * res.denom[p][i];
                            if pw <= 0.0 {
                                continue;
                            }
                            let u_cd = res.eq_checkdown[p][i] * pot_net;
                            let dv = (res.ev_eq_chips[p][i] - u_cd) / pot_f;
                            let k = p * num_buckets + (bkts[p][i] as usize).min(num_buckets - 1);
                            wb_err += pw * (dv - tgt[k] as f64).abs();
                            wb_tot += pw;
                        }
                    }
                    let within_bkt_mae = if wb_tot > 1e-12 { (wb_err / wb_tot) as f32 } else { 0.0 };

                    local_buf.push(TurnSample {
                        board4,
                        pot_chips,
                        eff_chips,
                        rake_pct: rake_pct as f32,
                        rake_cap_chips,
                        exploit_pct: res.exploit_pct as f32,
                        within_bkt_mae,
                        x,
                        tgt,
                    });
                    let prev = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if local_buf.len() >= 16 || prev >= num_samples {
                        let mut g = collected.lock().unwrap();
                        g.append(&mut local_buf);
                    }
                    if verbose && (prev % 250 == 0 || prev == num_samples) {
                        let dt = t0.elapsed().as_secs_f64();
                        let rate = prev as f64 / dt.max(1e-6);
                        let eta = (num_samples.saturating_sub(prev)) as f64 / rate.max(1e-6);
                        eprintln!(
                            "[gen-turn-data] {}/{} ({:.1} samples/s, elapsed {:.1}s, ETA {:.1}s, last expl={:.3}% wb_mae={:.2}%)",
                            prev.min(num_samples),
                            num_samples,
                            rate,
                            dt,
                            eta,
                            res.exploit_pct,
                            within_bkt_mae * 100.0
                        );
                    }
                }
                if !local_buf.is_empty() {
                    let mut g = collected.lock().unwrap();
                    g.append(&mut local_buf);
                }
            });
        }
    });

    let mut samples = collected.into_inner().unwrap();
    samples.truncate(num_samples);
    Ok(TurnDataset {
        num_eq_bins,
        num_buckets,
        feat_dim,
        samples,
    })
}

/// Sample a stratified 3-card Flop (`18%` monotone, `20%` paired, `62%` random rainbow/two-tone)
/// so rare high-leverage textures (`Qs7s2s`, `AsAd7c`, `5s5cTd`) get rich ReBeL coverage.
fn sample_stratified_flop3(rng: &mut Rng) -> [u8; 3] {
    let u = rng.next_f32();
    if u < 0.18 {
        // Monotone Flop: 3 distinct ranks of one random suit.
        let s = rng.gen_range_usize(4) as u8;
        let r0 = rng.gen_range_usize(13) as u8;
        let mut r1 = rng.gen_range_usize(12) as u8;
        if r1 >= r0 {
            r1 += 1;
        }
        let mut r2 = rng.gen_range_usize(11) as u8;
        let (lo, hi) = if r0 < r1 { (r0, r1) } else { (r1, r0) };
        if r2 >= lo {
            r2 += 1;
        }
        if r2 >= hi {
            r2 += 1;
        }
        [r0 * 4 + s, r1 * 4 + s, r2 * 4 + s]
    } else if u < 0.38 {
        // Paired Flop: 2 cards of same rank + 1 distinct-rank kicker.
        let rp = rng.gen_range_usize(13) as u8;
        let s0 = rng.gen_range_usize(4) as u8;
        let mut s1 = rng.gen_range_usize(3) as u8;
        if s1 >= s0 {
            s1 += 1;
        }
        let mut rk = rng.gen_range_usize(12) as u8;
        if rk >= rp {
            rk += 1;
        }
        let sk = rng.gen_range_usize(4) as u8;
        [rp * 4 + s0, rp * 4 + s1, rk * 4 + sk]
    } else {
        let mut d = [0u8; 3];
        rng.deal_cards(&mut d);
        d
    }
}

/// Generate `num_samples` TRUE ReBeL Flop-equilibrium Turn PBS training records in parallel:
/// each worker solves random stratified Flops via 1-thread `flop_dl` using `net`, extracts real
/// equilibrium & intermediate-iterate Turn leaves (`x-x`, `x-b-c`, `x-b-r-c`, `b-r-c`, etc.),
/// and solves them EXACTLY with `exact_hu::solve_exact_hu_turn_cfvs`.
pub fn generate_rebel_turn_dataset(
    net: &TurnValueNet,
    num_samples: usize,
    target_exploit_pct: f64,
    max_iters: u64,
    seed: u64,
    num_threads: usize,
    verbose: bool,
) -> Result<TurnDataset, String> {
    let num_eq_bins = net.num_eq_bins();
    let num_buckets = net.num_buckets();
    let feat_dim = net.feat_dim();
    init_tables();

    let nt = num_threads.max(1);
    let done = AtomicUsize::new(0);
    let xr_done = AtomicUsize::new(0);
    let flops_done = AtomicUsize::new(0);
    let collected: Mutex<Vec<TurnSample>> = Mutex::new(Vec::with_capacity(num_samples));
    let t0 = Instant::now();

    // Compact L3-friendly Flop menus matching production HU Flop geometry (`33/75/125` + `45%` XR
    // = 7-11 Turn leaves) plus 15% 3-bet-enabled Flops (`33/75` + `60%` raise/3-bet = 11 leaves).
    let flop_menu = StreetMenu {
        bet_pcts: vec![33.0, 75.0, 125.0],
        raise_pcts: vec![45.0],
        bet_allin: false,
        raise_allin: true,
        max_raises: 2,
    };
    let flop_menu_3b = StreetMenu {
        bet_pcts: vec![33.0, 75.0],
        raise_pcts: vec![55.0],
        bet_allin: false,
        raise_allin: true,
        max_raises: 3,
    };
    let turn_menu_deep = StreetMenu {
        bet_pcts: vec![50.0, 125.0],
        raise_pcts: vec![60.0],
        bet_allin: false,
        raise_allin: true,
        max_raises: 2,
    };
    let turn_menu_shallow = StreetMenu {
        bet_pcts: vec![33.0, 75.0],
        raise_pcts: vec![60.0],
        bet_allin: true,
        raise_allin: true,
        max_raises: 2,
    };

    std::thread::scope(|s| {
        for tid in 0..nt {
            let done = &done;
            let xr_done = &xr_done;
            let flops_done = &flops_done;
            let collected = &collected;
            let flop_menu = &flop_menu;
            let flop_menu_3b = &flop_menu_3b;
            let turn_menu_deep = &turn_menu_deep;
            let turn_menu_shallow = &turn_menu_shallow;
            s.spawn(move || {
                let mut rng = Rng::seed_from_u64(
                    seed ^ ((tid as u64 + 1).wrapping_mul(0x517cc1b727220a95)),
                );
                let mut local_buf = Vec::with_capacity(16);

                loop {
                    if done.load(Ordering::Relaxed) >= num_samples {
                        break;
                    }
                    let b3 = sample_stratified_flop3(&mut rng);
                    let b3_mask: u64 = (1u64 << b3[0]) | (1u64 << b3[1]) | (1u64 << b3[2]);
                    let (oop_cls, ip_cls, flop_pot, flop_eff, rake_pct, rake_cap_bb) =
                        sample_preflop_scenario(&mut rng);

                    let mut flop_r0 = Vec::new();
                    let mut flop_r1 = Vec::new();
                    for cidx in 0..NUM_COMBOS {
                        let (c1, c2) = combo_cards(cidx);
                        if ((b3_mask >> c1) & 1 != 0) || ((b3_mask >> c2) & 1 != 0) {
                            continue;
                        }
                        let cls = preflop_class_169(c1, c2);
                        if oop_cls[cls] > 1e-4 {
                            flop_r0.push((cidx as u16, oop_cls[cls]));
                        }
                        if ip_cls[cls] > 1e-4 {
                            flop_r1.push((cidx as u16, ip_cls[cls]));
                        }
                    }
                    if flop_r0.len() < 12 || flop_r1.len() < 12 {
                        continue;
                    }

                    // Match preflop-aggressor donk discipline (3-bet & iso pots allow OOP c-bet,
                    // plus 18% random donk exploration for robustness!).
                    let allow_oop_donk = (flop_pot >= 7.0 && flop_pot <= 28.0) || rng.next_f32() < 0.18;
                    let pot_chips0 = (flop_pot * CHIPS_PER_BB as f64).round().max(100.0) as i32;
                    let eff_chips0 = (flop_eff * CHIPS_PER_BB as f64).round().max(100.0) as i32;
                    let rake_cap_chips = (rake_cap_bb * CHIPS_PER_BB as f64).round().max(0.0) as i32;

                    // 15% of flops unlock Flop 3-bet depth (`x-b-r-3b-c`) so polarized 3-bet leaves get trained!
                    let fmenu = if rng.next_f32() < 0.15 {
                        flop_menu_3b.clone()
                    } else {
                        flop_menu.clone()
                    };
                    let flop_req = SearchRequest {
                        board: b3.to_vec(),
                        starting_pot_chips: pot_chips0,
                        stacks_chips: vec![eff_chips0, eff_chips0],
                        ranges: vec![flop_r0.clone(), flop_r1.clone()],
                        preflop_key: None,
                        menu: fmenu,
                        actions_so_far: Vec::new(),
                        rake_pct,
                        rake_cap_chips,
                        bubble_factors: vec![1.0, 1.0],
                        allin_frac: 0.67,
                        time_budget_ms: 8_000,
                        max_iterations: 60,
                        target_exploit_pct: None,
                        safe_resolve: false,
                        num_threads: 1,
                        seed: rng.next_u64(),
                        k_continuations: 4,
                        allow_oop_donk,
                        carry_only: false,
                        hero_player: None,
                        hero_combo: None,
                    };

                    // Sample both converged equilibrium (80%) and intermediate CFR iterates (20%)
                    // per ReBeL so `TurnValueNet` is accurate throughout Flop DCFR+ search!
                    let is_mid = rng.next_f32() < 0.20;
                    let fl_iters = if is_mid {
                        14 + (rng.gen_range_usize(16) as u64)
                    } else {
                        36 + (rng.gen_range_usize(24) as u64)
                    };
                    let use_avg = !is_mid || rng.next_f32() < 0.5;
                    let mut leaves = crate::flop_dl::extract_rebel_turn_leaves(
                        &flop_req, net, fl_iters, use_avg,
                    );
                    flops_done.fetch_add(1, Ordering::Relaxed);
                    if leaves.is_empty() {
                        continue;
                    }

                    // Shuffle leaves, then pick up to 4 diverse leaves HEAVILY prioritizing Flop
                    // check-raise / raise / 3-bet leaves (`was_raised`: up to 3 per flop -> ~55% XR share)!
                    for i in (1..leaves.len()).rev() {
                        let j = rng.gen_range_usize(i + 1);
                        leaves.swap(i, j);
                    }
                    let mut chosen_idx = Vec::with_capacity(4);
                    // Priority 1: up to 3 Flop check-raise / raise / 3-bet leaves (`x-b-r-c`, `x-b-r-3b-c`, `b-r-c`).
                    for (i, lf) in leaves.iter().enumerate() {
                        if lf.was_raised && chosen_idx.len() < 3 {
                            chosen_idx.push(i);
                        }
                    }
                    // Priority 2: fill remaining aggressive leaves (`x-b75-c`, `x-b125-c`) up to 3 total.
                    for (i, lf) in leaves.iter().enumerate() {
                        if lf.is_aggressive && chosen_idx.len() < 3 && !chosen_idx.contains(&i) {
                            chosen_idx.push(i);
                        }
                    }
                    // Priority 3: 1 additional diverse leaf (`x-x`, `x-b33-c`, etc.) up to 4 total.
                    for (i, _) in leaves.iter().enumerate() {
                        if chosen_idx.len() >= 4 {
                            break;
                        }
                        if !chosen_idx.contains(&i) {
                            chosen_idx.push(i);
                        }
                    }

                    // Build list of 49 live Turn cards.
                    let mut live_turns = [0u8; 49];
                    let mut nl = 0usize;
                    for c in 0..52u8 {
                        if (b3_mask >> c) & 1 == 0 {
                            live_turns[nl] = c;
                            nl += 1;
                        }
                    }

                    for &l_i in &chosen_idx {
                        if done.load(Ordering::Relaxed) >= num_samples {
                            break;
                        }
                        let lf = &leaves[l_i];
                        let tc = live_turns[rng.gen_range_usize(nl)];
                        let board4 = [b3[0], b3[1], b3[2], tc];

                        // Filter Turn-card collisions + occasional 0.4% counterfactual prior retention
                        // so zero-reach counterfactual monster combos get exact supervision!
                        let add_cf_floor = rng.next_f32() < 0.25;
                        let mut tr = [Vec::new(), Vec::new()];
                        for p in 0..2 {
                            if add_cf_floor {
                                let mut wmap = [0.0f32; NUM_COMBOS];
                                let base = if p == 0 { &flop_r0 } else { &flop_r1 };
                                for &(cidx, w) in base {
                                    wmap[cidx as usize] = 0.004 * w;
                                }
                                for &(cidx, w) in &lf.ranges[p] {
                                    wmap[cidx as usize] = wmap[cidx as usize].max(w);
                                }
                                for &(cidx, _) in base {
                                    let (c1, c2) = combo_cards(cidx as usize);
                                    if c1 == tc || c2 == tc {
                                        continue;
                                    }
                                    let w = wmap[cidx as usize];
                                    if w > 1e-5 {
                                        tr[p].push((cidx, w));
                                    }
                                }
                            } else {
                                for &(cidx, w) in &lf.ranges[p] {
                                    let (c1, c2) = combo_cards(cidx as usize);
                                    if c1 == tc || c2 == tc {
                                        continue;
                                    }
                                    tr[p].push((cidx, w));
                                }
                            }
                        }
                        if tr[0].len() < 8 || tr[1].len() < 8 {
                            continue;
                        }

                        let spr = lf.eff_chips as f64 / (lf.pot_chips.max(1) as f64);
                        let menu = if spr <= 2.5 {
                            turn_menu_shallow.clone()
                        } else {
                            turn_menu_deep.clone()
                        };
                        let turn_req = SearchRequest {
                            board: board4.to_vec(),
                            starting_pot_chips: lf.pot_chips,
                            stacks_chips: vec![lf.eff_chips, lf.eff_chips],
                            ranges: vec![tr[0].clone(), tr[1].clone()],
                            preflop_key: None,
                            menu,
                            actions_so_far: Vec::new(),
                            rake_pct,
                            rake_cap_chips,
                            bubble_factors: vec![1.0, 1.0],
                            allin_frac: 0.67,
                            time_budget_ms: 15_000,
                            max_iterations: max_iters,
                            target_exploit_pct: Some(target_exploit_pct),
                            safe_resolve: false,
                            num_threads: 1,
                            seed: rng.next_u64(),
                            k_continuations: 4,
                            allow_oop_donk: true,
                            carry_only: false,
                            hero_player: None,
                            hero_combo: None,
                        };
                        let Some(res) = solve_exact_hu_turn_cfvs(&turn_req) else {
                            continue;
                        };

                        let mut bkts = [
                            Vec::with_capacity(res.cards[0].len()),
                            Vec::with_capacity(res.cards[1].len()),
                        ];
                        for p in 0..2 {
                            for (i, &(c1, c2)) in res.cards[p].iter().enumerate() {
                                let hc = turn_hand_class_4([c1, c2], board4);
                                bkts[p].push(live_turn_bucket(res.eq_checkdown[p][i], hc, num_eq_bins));
                            }
                        }
                        let b_tex = board4_texture_scalars(board4);
                        let pot_f = lf.pot_chips as f64;
                        let eff_f = lf.eff_chips as f64;
                        let rcap_f = rake_cap_chips as f64;
                        let mut x = vec![0.0f32; feat_dim];
                        let ok = extract_turn_features(
                            num_buckets,
                            &b_tex,
                            pot_f,
                            eff_f,
                            rake_pct,
                            rcap_f,
                            &[&bkts[0], &bkts[1]],
                            &[&res.init_weights[0], &res.init_weights[1]],
                            &[&res.denom[0], &res.denom[1]],
                            &[&res.eq_checkdown[0], &res.eq_checkdown[1]],
                            &mut x,
                        );
                        if !ok {
                            continue;
                        }
                        let rake_at_pot = if rake_pct > 0.0 {
                            (pot_f * rake_pct).min(rcap_f)
                        } else {
                            0.0
                        };
                        let pot_net = pot_f - rake_at_pot;
                        let mut tgt = vec![0.0f32; 2 * num_buckets];
                        let mut b_wsum = vec![0.0f64; 2 * num_buckets];
                        let mut b_vsum = vec![0.0f64; 2 * num_buckets];
                        for p in 0..2 {
                            for i in 0..res.cards[p].len() {
                                let pw = (res.init_weights[p][i] as f64) * res.denom[p][i];
                                if pw <= 0.0 {
                                    continue;
                                }
                                let u_cd = res.eq_checkdown[p][i] * pot_net;
                                let dv = (res.ev_eq_chips[p][i] - u_cd) / pot_f;
                                let k = p * num_buckets + (bkts[p][i] as usize).min(num_buckets - 1);
                                b_wsum[k] += pw;
                                b_vsum[k] += pw * dv;
                            }
                        }
                        for k in 0..2 * num_buckets {
                            if b_wsum[k] > 1e-12 {
                                tgt[k] = (b_vsum[k] / b_wsum[k]) as f32;
                            }
                        }
                        let mut wb_err = 0.0f64;
                        let mut wb_tot = 0.0f64;
                        for p in 0..2 {
                            for i in 0..res.cards[p].len() {
                                let pw = (res.init_weights[p][i] as f64) * res.denom[p][i];
                                if pw <= 0.0 {
                                    continue;
                                }
                                let u_cd = res.eq_checkdown[p][i] * pot_net;
                                let dv = (res.ev_eq_chips[p][i] - u_cd) / pot_f;
                                let k = p * num_buckets + (bkts[p][i] as usize).min(num_buckets - 1);
                                wb_err += pw * (dv - tgt[k] as f64).abs();
                                wb_tot += pw;
                            }
                        }
                        let within_bkt_mae = if wb_tot > 1e-12 { (wb_err / wb_tot) as f32 } else { 0.0 };

                        local_buf.push(TurnSample {
                            board4,
                            pot_chips: lf.pot_chips,
                            eff_chips: lf.eff_chips,
                            rake_pct: rake_pct as f32,
                            rake_cap_chips,
                            exploit_pct: res.exploit_pct as f32,
                            within_bkt_mae,
                            x,
                            tgt,
                        });
                        if lf.was_raised {
                            xr_done.fetch_add(1, Ordering::Relaxed);
                        }
                        let prev = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if local_buf.len() >= 12 || prev >= num_samples {
                            let mut g = collected.lock().unwrap();
                            g.append(&mut local_buf);
                        }
                        if verbose && (prev % 250 == 0 || prev == num_samples) {
                            let dt = t0.elapsed().as_secs_f64();
                            let rate = prev as f64 / dt.max(1e-6);
                            let eta = (num_samples.saturating_sub(prev)) as f64 / rate.max(1e-6);
                            let fl = flops_done.load(Ordering::Relaxed);
                            let xr_pct = 100.0 * (xr_done.load(Ordering::Relaxed) as f64) / (prev.max(1) as f64);
                            eprintln!(
                                "[gen-rebel-turn-data] {}/{} ({} flops, xr={:.1}%, {:.1} samples/s, elapsed {:.1}s, ETA {:.1}s, last spr={:.1} expl={:.3}% wb_mae={:.2}%)",
                                prev.min(num_samples),
                                num_samples,
                                fl,
                                xr_pct,
                                rate,
                                dt,
                                eta,
                                spr,
                                res.exploit_pct,
                                within_bkt_mae * 100.0
                            );
                        }
                    }
                }
                if !local_buf.is_empty() {
                    let mut g = collected.lock().unwrap();
                    g.append(&mut local_buf);
                }
            });
        }
    });

    let mut samples = collected.into_inner().unwrap();
    samples.truncate(num_samples);
    Ok(TurnDataset {
        num_eq_bins,
        num_buckets,
        feat_dim,
        samples,
    })
}

// ============================================================================
// Parallel AdamW Trainer with Board-Disjoint Train / Val Split
// ============================================================================

pub struct TrainNetParams {
    pub hidden_dim: usize,
    pub num_blocks: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub val_frac: f64,
    pub seed: u64,
    pub num_threads: usize,
}

impl Default for TrainNetParams {
    fn default() -> Self {
        Self {
            hidden_dim: 384,
            num_blocks: 3,
            epochs: 80,
            batch_size: 256,
            lr: 1.5e-3,
            weight_decay: 1e-4,
            val_frac: 0.05,
            seed: 20261206,
            num_threads: std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8),
        }
    }
}

pub struct TrainNetReport {
    pub best_epoch: usize,
    pub best_val_ev_mae_pct: f64,
    pub best_val_ev_rmse_pct: f64,
    pub best_val_range_mae_pct: f64,
    pub train_samples: usize,
    pub val_samples: usize,
    pub elapsed_secs: f64,
}

fn canonical_board4_hash(board4: [u8; 4]) -> u64 {
    let mut b = board4;
    b.sort_unstable();
    // Hash sorted rank multiset + suit pattern so suit-isomorphic boards fall on the SAME split!
    let mut suit_map = [255u8; 4];
    let mut next_s = 0u8;
    let mut h = 0xcbf29ce484222325u64;
    for &c in &b {
        let r = card_rank(c) as u64;
        let s = card_suit(c) as usize;
        if suit_map[s] == 255 {
            suit_map[s] = next_s;
            next_s += 1;
        }
        let code = (r << 2) | (suit_map[s] as u64);
        h ^= code;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Evaluate validation metrics (`loss, ev_mae_pct, ev_rmse_pct, range_mae_pct`) in parallel.
fn eval_dataset_split(
    net: &TurnValueNet,
    ds: &TurnDataset,
    indices: &[usize],
    num_threads: usize,
) -> (f64, f64, f64, f64) {
    if indices.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let nt = num_threads.max(1).min(indices.len());
    let chunk = (indices.len() + nt - 1) / nt;
    let d_in = net.feat_dim();
    let b = net.num_buckets();

    let parts: Vec<(f64, f64, f64, f64)> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for ch in indices.chunks(chunk) {
            hs.push(s.spawn(move || {
                let n = ch.len();
                let mut xb = vec![0.0f32; n * d_in];
                let mut pred = vec![0.0f32; n * 2 * b];
                let mut rake = vec![0.0f32; n];
                for (i, &idx) in ch.iter().enumerate() {
                    xb[i * d_in..(i + 1) * d_in].copy_from_slice(&ds.samples[idx].x);
                }
                let mut ws = TurnNetWorkspace::new();
                net.forward_batch_with_ws(&xb, n, &mut pred, &mut rake, &mut ws);

                let mut s_loss = 0.0f64;
                let mut s_mae = 0.0f64;
                let mut s_mse = 0.0f64;
                let mut s_rmae = 0.0f64;
                let delta = 0.05f64;
                for (i, &idx) in ch.iter().enumerate() {
                    let smp = &ds.samples[idx];
                    let p0 = &smp.x[0..b];
                    let p1 = &smp.x[3 * b..4 * b];
                    let sq0 = &smp.x[b..2 * b];
                    let sq1 = &smp.x[4 * b..5 * b];
                    let sum_sq0: f64 = sq0.iter().map(|&v| v as f64).sum::<f64>().max(1e-12);
                    let sum_sq1: f64 = sq1.iter().map(|&v| v as f64).sum::<f64>().max(1e-12);
                    let pm = &pred[i * 2 * b..(i + 1) * 2 * b];
                    let mut rng_e = 0.0f64;
                    for p in 0..2 {
                        let ps = if p == 0 { p0 } else { p1 };
                        let sqs = if p == 0 { sq0 } else { sq1 };
                        let inv_sq = 1.0 / if p == 0 { sum_sq0 } else { sum_sq1 };
                        for bi in 0..b {
                            let k = p * b + bi;
                            let pb = ps[bi] as f64;
                            if pb <= 1e-12 {
                                continue;
                            }
                            let tgt_k = smp.tgt[k] as f64;
                            let err = (pm[k] as f64) - tgt_k;
                            let abs_e = err.abs();
                            let hi_mult = 1.0 + 1.5 * tgt_k.abs().min(1.5);
                            let wb = (0.5 * pb + 0.5 * (sqs[bi] as f64 * inv_sq)) * hi_mult;
                            s_loss += if abs_e <= delta {
                                wb * 0.5 * err * err / delta
                            } else {
                                wb * (abs_e - 0.5 * delta)
                            };
                            s_mae += 0.5 * pb * abs_e;
                            s_mse += 0.5 * pb * err * err;
                            if p == 0 {
                                rng_e += pb * err;
                            }
                        }
                    }
                    s_rmae += rng_e.abs();
                }
                (s_loss, s_mae, s_mse, s_rmae)
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let inv_n = 1.0 / indices.len() as f64;
    let mut sl = 0.0;
    let mut smae = 0.0;
    let mut smse = 0.0;
    let mut srmae = 0.0;
    for (a, b, c, d) in parts {
        sl += a;
        smae += b;
        smse += c;
        srmae += d;
    }
    (
        sl * inv_n,
        smae * inv_n * 100.0,
        (smse * inv_n).sqrt() * 100.0,
        srmae * inv_n * 100.0,
    )
}

/// Train a `TurnValueNet` on `ds` using parallel mini-batch AdamW with cosine LR decay and
/// board-disjoint train/val split. Returns the best-validation network and summary metrics.
pub fn train_turn_value_net(
    ds: &TurnDataset,
    params: &TrainNetParams,
    verbose: bool,
) -> Result<(TurnValueNet, TrainNetReport), String> {
    if ds.samples.len() < 20 {
        return Err(format!("need >= 20 samples to train, got {}", ds.samples.len()));
    }
    let t0 = Instant::now();
    let val_thresh = (params.val_frac.clamp(0.01, 0.30) * 10_000.0) as u64;
    let mut train_idx = Vec::new();
    let mut val_idx = Vec::new();
    for (i, smp) in ds.samples.iter().enumerate() {
        let h = canonical_board4_hash(smp.board4) % 10_000;
        if h < val_thresh {
            val_idx.push(i);
        } else {
            train_idx.push(i);
        }
    }
    if val_idx.is_empty() {
        val_idx.push(train_idx.pop().unwrap());
    }

    let mut net = TurnValueNet::new_random(
        ds.num_eq_bins,
        params.hidden_dim,
        params.num_blocks,
        params.seed,
    );
    let np = net.total_params();
    let d_in = net.feat_dim();
    let b = net.num_buckets();

    // Mark which parameters get AdamW weight decay (Linear weights only, NOT biases or LayerNorm).
    let mut decay_mask = vec![false; np];
    let l = &net.layout;
    decay_mask[l.in_w..l.in_w + l.hidden_dim * d_in].fill(true);
    for blk in &l.blocks {
        decay_mask[blk.w1..blk.w1 + l.hidden_dim * l.hidden_dim].fill(true);
        decay_mask[blk.w2..blk.w2 + l.hidden_dim * l.hidden_dim].fill(true);
    }
    decay_mask[l.out_w..l.out_w + l.out_dim * l.hidden_dim].fill(true);

    let mut m_opt = vec![0.0f32; np];
    let mut v_opt = vec![0.0f32; np];
    let beta1 = 0.9f64;
    let beta2 = 0.999f64;
    let eps = 1e-8f64;

    let nt = params.num_threads.max(1);
    let bs = params.batch_size.max(16).min(train_idx.len());
    let steps_per_epoch = (train_idx.len() + bs - 1) / bs;
    let total_steps = (params.epochs * steps_per_epoch).max(1);
    let warmup_steps = (total_steps / 20).max(10).min(total_steps);

    let mut rng = Rng::seed_from_u64(params.seed ^ 0xA5A5_5A5A);
    let mut step = 0usize;
    let mut best_params = net.params.clone();
    let mut best_val_loss = f64::INFINITY;
    let mut best_val_mae = f64::INFINITY;
    let mut best_val_rmse = f64::INFINITY;
    let mut best_val_rmae = f64::INFINITY;
    let mut best_epoch = 0usize;

    if verbose {
        let avg_wb: f64 = ds.samples.iter().map(|s| s.within_bkt_mae as f64).sum::<f64>()
            / ds.samples.len() as f64
            * 100.0;
        eprintln!(
            "[train-turn-net] B={} H={} L={} params={:.2}M | train={} val={} | within-bkt floor={:.2}% pot | epochs={} bs={} nt={}",
            b,
            params.hidden_dim,
            params.num_blocks,
            np as f64 / 1e6,
            train_idx.len(),
            val_idx.len(),
            avg_wb,
            params.epochs,
            bs,
            nt
        );
    }

    for epoch in 1..=params.epochs {
        // Fisher-Yates shuffle train indices
        for i in (1..train_idx.len()).rev() {
            let j = rng.gen_range_usize(i + 1);
            train_idx.swap(i, j);
        }

        let mut ep_loss = 0.0f64;
        let mut ep_mae = 0.0f64;
        let mut ep_cnt = 0usize;

        for batch_ids in train_idx.chunks(bs) {
            step += 1;
            let cur_bs = batch_ids.len();
            let sub_nt = nt.min((cur_bs + 15) / 16).max(1);
            let sub_chunk = (cur_bs + sub_nt - 1) / sub_nt;

            // Parallel micro-batch forward+backward across threads.
            let net_ref = &net;
            let results: Vec<(Vec<f32>, f64, f64)> = std::thread::scope(|s| {
                let mut hs = Vec::with_capacity(sub_nt);
                for ch in batch_ids.chunks(sub_chunk) {
                    hs.push(s.spawn(move || {
                        let n = ch.len();
                        let mut xb = vec![0.0f32; n * d_in];
                        let mut tb = vec![0.0f32; n * 2 * b];
                        for (i, &idx) in ch.iter().enumerate() {
                            xb[i * d_in..(i + 1) * d_in].copy_from_slice(&ds.samples[idx].x);
                            tb[i * 2 * b..(i + 1) * 2 * b].copy_from_slice(&ds.samples[idx].tgt);
                        }
                        let mut g = vec![0.0f32; np];
                        let (ls, mae, _, _) = net_ref.forward_backward_batch(&xb, &tb, n, &mut g);
                        (g, ls, mae)
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });

            let mut grad = vec![0.0f32; np];
            for (g, ls, mae) in results {
                ep_loss += ls;
                ep_mae += mae;
                for i in 0..np {
                    grad[i] += g[i];
                }
            }
            ep_cnt += cur_bs;

            // Scale gradient by 1/cur_bs + global L2 norm clip (5.0) for rock-solid stability.
            let inv_bs = 1.0f32 / cur_bs as f32;
            let mut g_sq = 0.0f64;
            for g in &mut grad {
                *g *= inv_bs;
                g_sq += (*g as f64) * (*g as f64);
            }
            let g_norm = g_sq.sqrt();
            let clip_scale = if g_norm > 5.0 { (5.0 / g_norm) as f32 } else { 1.0 };

            // Linear warmup + cosine LR decay.
            let lr_t = if step <= warmup_steps {
                params.lr * (step as f64 / warmup_steps as f64)
            } else {
                let prog = (step - warmup_steps) as f64 / (total_steps - warmup_steps).max(1) as f64;
                let cos_f = 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
                params.lr * (0.03 + 0.97 * cos_f)
            };

            let bc1 = 1.0 - beta1.powi(step as i32);
            let bc2 = 1.0 - beta2.powi(step as i32);
            let step_size = lr_t / bc1;
            let wd_step = lr_t * params.weight_decay;

            for i in 0..np {
                let g = (grad[i] * clip_scale) as f64;
                let m = beta1 * (m_opt[i] as f64) + (1.0 - beta1) * g;
                let v = beta2 * (v_opt[i] as f64) + (1.0 - beta2) * g * g;
                m_opt[i] = m as f32;
                v_opt[i] = v as f32;
                let v_hat = (v / bc2).sqrt() + eps;
                let mut p = net.params[i] as f64;
                if decay_mask[i] {
                    p -= wd_step * p;
                }
                p -= step_size * (m / v_hat);
                net.params[i] = p as f32;
            }
        }

        let (val_loss, val_mae, val_rmse, val_rmae) = eval_dataset_split(&net, ds, &val_idx, nt);
        if val_loss < best_val_loss {
            best_val_loss = val_loss;
            best_val_mae = val_mae;
            best_val_rmse = val_rmse;
            best_val_rmae = val_rmae;
            best_epoch = epoch;
            best_params.copy_from_slice(&net.params);
        }

        if verbose && (epoch == 1 || epoch % 5 == 0 || epoch == params.epochs) {
            eprintln!(
                "[train-turn-net] ep {:3}/{} | tr_loss={:.4} tr_mae={:.2}% | val_loss={:.4} val_mae={:.2}% val_rmse={:.2}% rng_mae={:.2}% | best={:.2}% (ep {}) | {:.1}s",
                epoch,
                params.epochs,
                ep_loss / ep_cnt as f64,
                ep_mae / ep_cnt as f64 * 100.0,
                val_loss,
                val_mae,
                val_rmse,
                val_rmae,
                best_val_mae,
                best_epoch,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    net.params = best_params;
    net.val_ev_mae_pct = best_val_mae as f32;
    net.train_samples = ds.samples.len() as u32;

    let report = TrainNetReport {
        best_epoch,
        best_val_ev_mae_pct: best_val_mae,
        best_val_ev_rmse_pct: best_val_rmse,
        best_val_range_mae_pct: best_val_rmae,
        train_samples: train_idx.len(),
        val_samples: val_idx.len(),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    };
    Ok((net, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_avx2_gemm_matches_scalar() {
        let mut rng = Rng::seed_from_u64(42);
        // Exercise both small odd sizes and large AVX-512 4x64 / 4x4 tile + tail shapes.
        for (m, n, k) in [(19usize, 37usize, 29usize), (23, 149, 67), (16, 128, 128)] {
            let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let b_nt: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mut c_fast = vec![0.0f32; m * n];
            let mut c_ref = vec![0.0f32; m * n];
            gemm_nt(m, n, k, &a, &b_nt, &mut c_fast);
            gemm_nt_scalar(m, n, k, &a, &b_nt, &mut c_ref);
            for i in 0..m * n {
                assert!(
                    (c_fast[i] - c_ref[i]).abs() < 2e-4,
                    "gemm_nt ({},{},{}) mismatch at {}: {} vs {}",
                    m, n, k, i, c_fast[i], c_ref[i]
                );
            }

            let b_nn: Vec<f32> = (0..k * n).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            gemm_nn(m, n, k, &a, &b_nn, &mut c_fast);
            gemm_nn_scalar(m, n, k, &a, &b_nn, &mut c_ref);
            for i in 0..m * n {
                assert!(
                    (c_fast[i] - c_ref[i]).abs() < 2e-4,
                    "gemm_nn ({},{},{}) mismatch at {}: {} vs {}",
                    m, n, k, i, c_fast[i], c_ref[i]
                );
            }

            let a_tn: Vec<f32> = (0..k * m).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mut c_tn_fast: Vec<f32> = (0..m * n).map(|_| rng.next_f32()).collect();
            let mut c_tn_ref = c_tn_fast.clone();
            gemm_tn_add(m, n, k, &a_tn, &b_nn, &mut c_tn_fast);
            gemm_tn_add_scalar(m, n, k, &a_tn, &b_nn, &mut c_tn_ref);
            for i in 0..m * n {
                assert!(
                    (c_tn_fast[i] - c_tn_ref[i]).abs() < 2e-4,
                    "gemm_tn_add ({},{},{}) mismatch at {}: {} vs {}",
                    m, n, k, i, c_tn_fast[i], c_tn_ref[i]
                );
            }
        }
    }

    #[test]
    fn test_turn_net_zero_sum_spr0_and_finite_diff_gradient() {
        let num_eq_bins = 2usize;
        let b = num_eq_bins * NUM_HAND_CLASSES;
        let mut net = TurnValueNet::new_random(num_eq_bins, 16, 2, 12345);
        let d_in = net.feat_dim();

        // Build 3 test samples: (0) unraked SPR=5, (1) raked SPR=3, (2) SPR=0 exact checkdown!
        let mut rng = Rng::seed_from_u64(999);
        let mut x = vec![0.0f32; 3 * d_in];
        let mut tgt = vec![0.0f32; 3 * 2 * b];
        for m in 0..3 {
            let xm = &mut x[m * d_in..(m + 1) * d_in];
            for p in 0..2 {
                let mut sum = 0.0f32;
                let off = p * 3 * b;
                for bi in 0..b {
                    let v = 0.05 + rng.next_f32();
                    xm[off + bi] = v;
                    sum += v;
                }
                for bi in 0..b {
                    xm[off + bi] /= sum;
                    xm[off + b + bi] = xm[off + bi].sqrt();
                    xm[off + 2 * b + bi] = rng.next_f32() - 0.5;
                }
            }
            let spr = match m { 0 => 5.0f32, 1 => 3.0f32, _ => 0.0f32 };
            xm[6 * b + 0] = (1.0 + spr).ln() / 4.0;
            xm[6 * b + 1] = 1.0 / (1.0 + spr);
            xm[6 * b + 2] = 1.0 - (-spr).exp();
            xm[6 * b + 3] = (spr / 20.0).min(1.0);
            xm[6 * b + 7] = if m == 1 { 0.04 } else { 0.0 };
            for k in 0..2 * b {
                tgt[m * 2 * b + k] = (rng.next_f32() - 0.5) * 0.2;
            }
        }

        // 1. Verify exact SPR == 0 identity and exact zero-sum / rake conservation!
        let mut pred = vec![0.0f32; 3 * 2 * b];
        let mut rake = vec![0.0f32; 3];
        let mut ws = TurnNetWorkspace::new();
        net.forward_batch_with_ws(&x, 3, &mut pred, &mut rake, &mut ws);

        // Sample 2 (SPR == 0): ALL residuals & extra_rake must be identically 0.0!
        assert_eq!(rake[2], 0.0);
        for k in 0..2 * b {
            assert!(pred[2 * 2 * b + k].abs() < 1e-7, "SPR=0 must give 0 residual");
        }
        // Sample 0 (unraked): exact zero-sum to 1e-6!
        assert_eq!(rake[0], 0.0);
        let mut s0 = 0.0f64;
        for bi in 0..b {
            s0 += (x[bi] as f64) * (pred[bi] as f64) + (x[3 * b + bi] as f64) * (pred[b + bi] as f64);
        }
        assert!(s0.abs() < 1e-5, "unraked zero-sum violated: {}", s0);
        // Sample 1 (raked): exact conservation sum == -rake[1]!
        let mut s1 = 0.0f64;
        for bi in 0..b {
            s1 += (x[d_in + bi] as f64) * (pred[2 * b + bi] as f64)
                + (x[d_in + 3 * b + bi] as f64) * (pred[2 * b + b + bi] as f64);
        }
        assert!(
            (s1 + rake[1] as f64).abs() < 1e-5,
            "raked conservation violated: s1={} rake={}",
            s1, rake[1]
        );

        // 2. Finite-difference gradient check on 25 random parameters across ALL layers!
        let mut grad = vec![0.0f32; net.total_params()];
        let _ = net.forward_backward_batch(&x, &tgt, 3, &mut grad);
        let eps = 1e-3f32;
        let mut dummy_g = vec![0.0f32; net.total_params()];
        for _ in 0..25 {
            let pidx = rng.gen_range_usize(net.total_params());
            let orig = net.params[pidx];
            net.params[pidx] = orig + eps;
            let (lp, _, _, _) = net.forward_backward_batch(&x, &tgt, 3, &mut dummy_g);
            net.params[pidx] = orig - eps;
            let (lm, _, _, _) = net.forward_backward_batch(&x, &tgt, 3, &mut dummy_g);
            net.params[pidx] = orig;
            let num_g = (lp - lm) / (2.0 * eps as f64);
            let ana_g = grad[pidx] as f64;
            let denom = num_g.abs().max(ana_g.abs()).max(1e-3);
            let rel = (num_g - ana_g).abs() / denom;
            assert!(
                rel < 2e-2,
                "grad mismatch at param {}: analytic={} numeric={} rel={}",
                pidx, ana_g, num_g, rel
            );
        }
    }

    #[test]
    fn test_turn_net_save_load_roundtrip() {
        let mut net = TurnValueNet::new_random(4, 16, 1, 777);
        net.val_ev_mae_pct = 1.23;
        net.train_samples = 420;
        let tmp = std::env::temp_dir().join("sv2_test_turn_net.tvn");
        net.save(&tmp).unwrap();
        let loaded = TurnValueNet::load(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.num_eq_bins(), 4);
        assert_eq!(loaded.num_buckets(), 16);
        assert_eq!(loaded.hidden_dim(), 16);
        assert_eq!(loaded.num_blocks(), 1);
        assert_eq!(loaded.train_samples, 420);
        assert!((loaded.val_ev_mae_pct - 1.23).abs() < 1e-5);
        assert_eq!(loaded.params, net.params);
    }

    #[test]
    fn test_gpu_turn_net_matches_cpu_avx2() {
        if !crate::cuda_gpu::cuda_available() {
            return;
        }
        let mut net = TurnValueNet::new_random(20, 384, 3, 20261207);
        assert!(net.enable_gpu(), "expected CUDA TurnValueNet init to succeed");
        let b = net.num_buckets();
        let d_in = net.feat_dim();
        let mut rng = Rng::seed_from_u64(9991);
        for &batch in &[1usize, 7, 37, 131, 420] {
            let mut x = vec![0.0f32; batch * d_in];
            for m in 0..batch {
                let row = &mut x[m * d_in..(m + 1) * d_in];
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                for bi in 0..b {
                    row[bi] = rng.next_f32() + 0.01;
                    row[3 * b + bi] = rng.next_f32() + 0.01;
                    s0 += row[bi];
                    s1 += row[3 * b + bi];
                }
                for bi in 0..b {
                    row[bi] /= s0;
                    row[b + bi] = row[bi].sqrt();
                    row[2 * b + bi] = rng.next_f32() - 0.5;
                    row[3 * b + bi] /= s1;
                    row[4 * b + bi] = row[3 * b + bi].sqrt();
                    row[5 * b + bi] = rng.next_f32() - 0.5;
                }
                row[6 * b + 2] = if m % 5 == 0 { 0.0 } else { 0.85 }; // spr_scale
                row[6 * b + 7] = if m % 3 == 0 { 0.05 } else { 0.0 }; // max_extra_rake
            }
            let mut dv_cpu = vec![0.0f32; batch * 2 * b];
            let mut rk_cpu = vec![0.0f32; batch];
            let mut dv_gpu = vec![0.0f32; batch * 2 * b];
            let mut rk_gpu = vec![0.0f32; batch];
            let mut ws = TurnNetWorkspace::new();
            net.forward_batch_cpu(&x, batch, &mut dv_cpu, &mut rk_cpu, &mut ws);
            assert!(net.forward_batch_gpu(&x, batch, &mut dv_gpu, &mut rk_gpu));
            let mut max_dv = 0.0f32;
            for i in 0..dv_cpu.len() {
                max_dv = max_dv.max((dv_cpu[i] - dv_gpu[i]).abs());
            }
            let mut max_rk = 0.0f32;
            for i in 0..batch {
                max_rk = max_rk.max((rk_cpu[i] - rk_gpu[i]).abs());
            }
            assert!(
                max_dv < 5e-4 && max_rk < 5e-5,
                "GPU vs CPU mismatch at batch={}: max_dv={} max_rk={}",
                batch, max_dv, max_rk
            );
        }
    }
}
