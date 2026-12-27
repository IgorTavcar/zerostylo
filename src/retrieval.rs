use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

fn l2_normalize_rows(mat: &[f32], n_rows: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_rows * dim];
    out.par_chunks_mut(dim)
        .enumerate()
        .for_each(|(r, dst)| {
            let src = &mat[r * dim..(r + 1) * dim];
            let mut sq = 0.0f32;
            for &v in src {
                sq += v * v;
            }
            let inv = if sq > 0.0 { 1.0 / sq.sqrt() } else { 1.0 };
            for j in 0..dim {
                dst[j] = src[j] * inv;
            }
        });
    out
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let n = a.len();
    let mut i = 0usize;
    while i + 4 <= n {
        acc0 += a[i] * b[i];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (acc0 + acc1) + (acc2 + acc3);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[inline]
fn topk_from_row(scores: &[f32], k: usize, skip_idx: Option<usize>) -> Vec<(usize, f32)> {
    let mut heap: Vec<(usize, f32)> = Vec::with_capacity(k.min(scores.len()) + 1);
    for (j, &sc) in scores.iter().enumerate() {
        if skip_idx == Some(j) || !sc.is_finite() {
            continue;
        }
        if heap.len() < k {
            heap.push((j, sc));
            if heap.len() == k {
                heap.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            }
        } else if sc > heap[k - 1].1 {
            heap[k - 1] = (j, sc);
            let mut pos = k - 1;
            while pos > 0 && heap[pos].1 > heap[pos - 1].1 {
                heap.swap(pos, pos - 1);
                pos -= 1;
            }
        }
    }
    if heap.len() < k {
        heap.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    }
    heap
}

/// Streaming `rayon`-parallel Symmetric-Z Top-K retrieval (`O(N_p)` thread-local RAM).
///
/// Expects C-contiguous `float32` 2D arrays `q [N_q, D]` and `p [N_p, D]`.
/// Returns `(indices: int64[N_q, k], scores: float32[N_q, k])`.
#[pyfunction]
#[pyo3(signature = (q, p, k=200, exclude_self=false))]
pub fn symz_topk<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, f32>,
    p: PyReadonlyArray2<'py, f32>,
    k: usize,
    exclude_self: bool,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let q_arr = q.as_array();
    let p_arr = p.as_array();
    let nq = q_arr.nrows();
    let np_rows = p_arr.nrows();
    let dim = q_arr.ncols();
    if p_arr.ncols() != dim {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Q and P must have same embedding dimension",
        ));
    }
    let q_slice: Vec<f32> = q_arr.iter().copied().collect();
    let p_slice: Vec<f32> = p_arr.iter().copied().collect();
    let k_eff = k.min(if exclude_self { np_rows.saturating_sub(1) } else { np_rows });

    let (flat_idx, flat_sc) = py.allow_threads(|| {
        let qn = l2_normalize_rows(&q_slice, nq, dim);
        let pn = l2_normalize_rows(&p_slice, np_rows, dim);

        // Pass 1: compute row stats (row_mean, row_std) & accumulate col sums / sumsq
        let row_stats: Vec<(f32, f32, Vec<f64>, Vec<f64>)> = (0..nq)
            .into_par_iter()
            .map(|i| {
                let qi = &qn[i * dim..(i + 1) * dim];
                let mut sum_r = 0.0f64;
                let mut sumsq_r = 0.0f64;
                let mut cnt_r = 0usize;
                let mut c_sum = vec![0.0f64; np_rows];
                let mut c_sumsq = vec![0.0f64; np_rows];
                for j in 0..np_rows {
                    if exclude_self && i == j {
                        continue;
                    }
                    let pj = &pn[j * dim..(j + 1) * dim];
                    let s = dot(qi, pj) as f64;
                    sum_r += s;
                    sumsq_r += s * s;
                    cnt_r += 1;
                    c_sum[j] += s;
                    c_sumsq[j] += s * s;
                }
                let m = if cnt_r > 0 { sum_r / cnt_r as f64 } else { 0.0 };
                let var = if cnt_r > 0 {
                    (sumsq_r / cnt_r as f64 - m * m).max(0.0)
                } else {
                    1.0
                };
                let sd = var.sqrt().max(1e-8) as f32;
                (m as f32, sd, c_sum, c_sumsq)
            })
            .collect();

        let mut col_sum = vec![0.0f64; np_rows];
        let mut col_sumsq = vec![0.0f64; np_rows];
        let mut r_mean = vec![0.0f32; nq];
        let mut r_std = vec![1.0f32; nq];
        for (i, (rm, rs, cs, css)) in row_stats.into_iter().enumerate() {
            r_mean[i] = rm;
            r_std[i] = rs;
            for j in 0..np_rows {
                col_sum[j] += cs[j];
                col_sumsq[j] += css[j];
            }
        }
        let mut c_mean = vec![0.0f32; np_rows];
        let mut c_std = vec![1.0f32; np_rows];
        for j in 0..np_rows {
            let cnt = if exclude_self && j < nq {
                nq.saturating_sub(1)
            } else {
                nq
            };
            if cnt > 0 {
                let m = col_sum[j] / cnt as f64;
                let var = (col_sumsq[j] / cnt as f64 - m * m).max(0.0);
                c_mean[j] = m as f32;
                c_std[j] = var.sqrt().max(1e-8) as f32;
            }
        }

        // Pass 2: stream row SymZ and extract Top-K
        let rows_topk: Vec<Vec<(usize, f32)>> = (0..nq)
            .into_par_iter()
            .map(|i| {
                let qi = &qn[i * dim..(i + 1) * dim];
                let rm = r_mean[i];
                let rs = r_std[i];
                let mut z_row = vec![0.0f32; np_rows];
                for j in 0..np_rows {
                    if exclude_self && i == j {
                        z_row[j] = f32::NEG_INFINITY;
                        continue;
                    }
                    let pj = &pn[j * dim..(j + 1) * dim];
                    let s = dot(qi, pj);
                    z_row[j] = 0.5 * ((s - rm) / rs + (s - c_mean[j]) / c_std[j]);
                }
                topk_from_row(&z_row, k_eff, if exclude_self { Some(i) } else { None })
            })
            .collect();

        let mut out_idx = Vec::with_capacity(nq * k_eff);
        let mut out_sc = Vec::with_capacity(nq * k_eff);
        for row in rows_topk {
            for (idx, sc) in row {
                out_idx.push(idx as i32);
                out_sc.push(sc);
            }
        }
        (out_idx, out_sc)
    });

    Ok((
        PyArray1::from_vec(py, flat_idx)
            .reshape([nq, k_eff])
            .unwrap(),
        PyArray1::from_vec(py, flat_sc)
            .reshape([nq, k_eff])
            .unwrap(),
    ))
}

/// Streaming `rayon`-parallel CSLS (Cross-domain Similarity Local Scaling) Top-K retrieval.
///
/// Expects C-contiguous `float32` 2D arrays `q [N_q, D]` and `p [N_p, D]`.
/// Returns `(indices: int64[N_q, k_top], scores: float32[N_q, k_top])`.
#[pyfunction]
#[pyo3(signature = (q, p, k_top=200, k_csls=10, exclude_self=false))]
pub fn csls_topk<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, f32>,
    p: PyReadonlyArray2<'py, f32>,
    k_top: usize,
    k_csls: usize,
    exclude_self: bool,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
    let q_arr = q.as_array();
    let p_arr = p.as_array();
    let nq = q_arr.nrows();
    let np_rows = p_arr.nrows();
    let dim = q_arr.ncols();
    if p_arr.ncols() != dim {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Q and P must have same embedding dimension",
        ));
    }
    let q_slice: Vec<f32> = q_arr.iter().copied().collect();
    let p_slice: Vec<f32> = p_arr.iter().copied().collect();
    let k_eff = k_top.min(if exclude_self { np_rows.saturating_sub(1) } else { np_rows });

    let (flat_idx, flat_sc) = py.allow_threads(|| {
        let qn = l2_normalize_rows(&q_slice, nq, dim);
        let pn = l2_normalize_rows(&p_slice, np_rows, dim);

        // Compute mean top-k_csls neighbor sim for each Q row and each P col
        let r_q: Vec<f32> = (0..nq)
            .into_par_iter()
            .map(|i| {
                let qi = &qn[i * dim..(i + 1) * dim];
                let mut sims = vec![0.0f32; np_rows];
                for j in 0..np_rows {
                    sims[j] = if exclude_self && i == j {
                        f32::NEG_INFINITY
                    } else {
                        dot(qi, &pn[j * dim..(j + 1) * dim])
                    };
                }
                let tk = topk_from_row(&sims, k_csls, if exclude_self { Some(i) } else { None });
                if tk.is_empty() {
                    0.0
                } else {
                    tk.iter().map(|x| x.1).sum::<f32>() / tk.len() as f32
                }
            })
            .collect();

        let r_p: Vec<f32> = (0..np_rows)
            .into_par_iter()
            .map(|j| {
                let pj = &pn[j * dim..(j + 1) * dim];
                let mut sims = vec![0.0f32; nq];
                for i in 0..nq {
                    sims[i] = if exclude_self && i == j {
                        f32::NEG_INFINITY
                    } else {
                        dot(&qn[i * dim..(i + 1) * dim], pj)
                    };
                }
                let tk = topk_from_row(&sims, k_csls, if exclude_self { Some(j) } else { None });
                if tk.is_empty() {
                    0.0
                } else {
                    tk.iter().map(|x| x.1).sum::<f32>() / tk.len() as f32
                }
            })
            .collect();

        let rows_topk: Vec<Vec<(usize, f32)>> = (0..nq)
            .into_par_iter()
            .map(|i| {
                let qi = &qn[i * dim..(i + 1) * dim];
                let rq = r_q[i];
                let mut c_row = vec![0.0f32; np_rows];
                for j in 0..np_rows {
                    if exclude_self && i == j {
                        c_row[j] = f32::NEG_INFINITY;
                        continue;
                    }
                    let s = dot(qi, &pn[j * dim..(j + 1) * dim]);
                    c_row[j] = 2.0 * s - rq - r_p[j];
                }
                topk_from_row(&c_row, k_eff, if exclude_self { Some(i) } else { None })
            })
            .collect();

        let mut out_idx = Vec::with_capacity(nq * k_eff);
        let mut out_sc = Vec::with_capacity(nq * k_eff);
        for row in rows_topk {
            for (idx, sc) in row {
                out_idx.push(idx as i32);
                out_sc.push(sc);
            }
        }
        (out_idx, out_sc)
    });

    Ok((
        PyArray1::from_vec(py, flat_idx)
            .reshape([nq, k_eff])
            .unwrap(),
        PyArray1::from_vec(py, flat_sc)
            .reshape([nq, k_eff])
            .unwrap(),
    ))
}
