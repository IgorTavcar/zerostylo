use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Acklam's rational approximation for inverse standard normal CDF (|err| < 1.15e-9).
#[inline]
fn inv_norm_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let p = p.clamp(1e-7, 1.0 - 1e-7);
    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Column-wise corpus Z-score normalization clipped to `[-clip, clip]` (`float32[N, D]`).
#[pyfunction]
#[pyo3(signature = (x, clip=6.0))]
pub fn zscore_by_corpus<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    clip: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let view = x.as_array();
    let (n, d) = (view.nrows(), view.ncols());
    let flat = view
        .as_slice()
        .map(|s| s.to_vec())
        .unwrap_or_else(|| view.iter().copied().collect());

    let out_cols: Vec<Vec<f32>> = py.allow_threads(|| {
        (0..d)
            .into_par_iter()
            .map(|j| {
                let mut sum = 0.0f64;
                for i in 0..n {
                    sum += flat[i * d + j] as f64;
                }
                let mean = sum / (n.max(1) as f64);
                let mut var = 0.0f64;
                for i in 0..n {
                    let diff = (flat[i * d + j] as f64) - mean;
                    var += diff * diff;
                }
                let std = (var / (n.max(1) as f64)).sqrt().max(1e-6);
                let inv_std = 1.0 / std;
                let mut col = Vec::with_capacity(n);
                for i in 0..n {
                    let mut z = (((flat[i * d + j] as f64) - mean) * inv_std) as f32;
                    if clip > 0.0 {
                        z = z.clamp(-clip, clip);
                    }
                    col.push(z);
                }
                col
            })
            .collect()
    });

    let mut out = vec![0.0f32; n * d];
    for (j, col) in out_cols.into_iter().enumerate() {
        for i in 0..n {
            out[i * d + j] = col[i];
        }
    }
    let arr = PyArray2::from_vec2(py, &out.chunks_exact(d).map(|c| c.to_vec()).collect::<Vec<_>>())
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e}")))?;
    Ok(arr)
}

#[pyfunction]
pub fn rank_probit_transform<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let view = x.as_array();
    let (n, d) = (view.nrows(), view.ncols());
    let flat = view
        .as_slice()
        .map(|s| s.to_vec())
        .unwrap_or_else(|| view.iter().copied().collect());

    let out_cols: Vec<Vec<f32>> = py.allow_threads(|| {
        (0..d)
            .into_par_iter()
            .map(|j| {
                let mut idx_val: Vec<(usize, f32)> = (0..n).map(|i| (i, flat[i * d + j])).collect();
                idx_val.sort_by(|a, b| a.1.total_cmp(&b.1));
                let mut col = vec![0.0f32; n];
                let nf = n.max(1) as f64;
                let mut start = 0usize;
                while start < n {
                    let val = idx_val[start].1;
                    let mut end = start + 1;
                    while end < n && idx_val[end].1 == val {
                        end += 1;
                    }
                    // Mid-rank in 0-indexed [start, end - 1] => (start + end - 1) / 2.0
                    let mid_rank = 0.5 * ((start + end - 1) as f64);
                    let u = (mid_rank + 0.5) / nf;
                    let z = inv_norm_cdf(u) as f32;
                    for k in start..end {
                        col[idx_val[k].0] = z;
                    }
                    start = end;
                }
                col
            })
            .collect()
    });

    let mut out = vec![0.0f32; n * d];
    for (j, col) in out_cols.into_iter().enumerate() {
        for i in 0..n {
            out[i * d + j] = col[i];
        }
    }
    let arr = PyArray2::from_vec2(py, &out.chunks_exact(d).map(|c| c.to_vec()).collect::<Vec<_>>())
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e}")))?;
    Ok(arr)
}

#[inline]
fn sim_pair_subset(
    q_row: &[f32],
    p_row: &[f32],
    cols: Option<&[usize]>,
    weights: Option<&[f32]>,
    metric_code: u8,
) -> f32 {
    match metric_code {
        // 0: burrows_l1 = -mean(w * |q - p|)
        0 => {
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            match cols {
                Some(idxs) => {
                    for &j in idxs {
                        let w = weights.map_or(1.0, |ws| ws[j]);
                        sum += w * (q_row[j] - p_row[j]).abs();
                        wsum += w;
                    }
                }
                None => {
                    for j in 0..q_row.len() {
                        let w = weights.map_or(1.0, |ws| ws[j]);
                        sum += w * (q_row[j] - p_row[j]).abs();
                        wsum += w;
                    }
                }
            }
            -(sum / wsum.max(1e-8))
        }
        // 1: wurzburg_cos = dot(w*q, w*p) / (||w*q|| * ||w*p||)
        1 => {
            let mut dot = 0.0f32;
            let mut nq = 0.0f32;
            let mut np = 0.0f32;
            match cols {
                Some(idxs) => {
                    for &j in idxs {
                        let w = weights.map_or(1.0, |ws| ws[j]);
                        let qv = q_row[j] * w;
                        let pv = p_row[j] * w;
                        dot += qv * pv;
                        nq += qv * qv;
                        np += pv * pv;
                    }
                }
                None => {
                    for j in 0..q_row.len() {
                        let w = weights.map_or(1.0, |ws| ws[j]);
                        let qv = q_row[j] * w;
                        let pv = p_row[j] * w;
                        dot += qv * pv;
                        nq += qv * qv;
                        np += pv * pv;
                    }
                }
            }
            let denom = (nq * np).sqrt();
            if denom > 1e-12 { dot / denom } else { 0.0 }
        }
        // 2: canberra = -mean(|q - p| / (|q| + |p| + 1e-6))
        2 => {
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            match cols {
                Some(idxs) => {
                    for &j in idxs {
                        let qv = q_row[j];
                        let pv = p_row[j];
                        sum += (qv - pv).abs() / (qv.abs() + pv.abs() + 1e-6);
                        cnt += 1;
                    }
                }
                None => {
                    for j in 0..q_row.len() {
                        let qv = q_row[j];
                        let pv = p_row[j];
                        sum += (qv - pv).abs() / (qv.abs() + pv.abs() + 1e-6);
                        cnt += 1;
                    }
                }
            }
            -(sum / (cnt.max(1) as f32))
        }
        // 3: ruzicka = sum(min(q, p)) / (sum(max(q, p)) + 1e-8)
        3 => {
            let mut smin = 0.0f32;
            let mut smax = 0.0f32;
            match cols {
                Some(idxs) => {
                    for &j in idxs {
                        let qv = q_row[j];
                        let pv = p_row[j];
                        smin += qv.min(pv);
                        smax += qv.max(pv);
                    }
                }
                None => {
                    for j in 0..q_row.len() {
                        let qv = q_row[j];
                        let pv = p_row[j];
                        smin += qv.min(pv);
                        smax += qv.max(pv);
                    }
                }
            }
            smin / (smax + 1e-8)
        }
        // 4: quadratic_l2 = -sqrt(mean(w * (q - p)^2))
        _ => {
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            match cols {
                Some(idxs) => {
                    for &j in idxs {
                        let w = weights.map_or(1.0, |ws| ws[j]);
                        let d = q_row[j] - p_row[j];
                        sum += w * d * d;
                        wsum += w;
                    }
                }
                None => {
                    for j in 0..q_row.len() {
                        let w = weights.map_or(1.0, |ws| ws[j]);
                        let d = q_row[j] - p_row[j];
                        sum += w * d * d;
                        wsum += w;
                    }
                }
            }
            -(sum / wsum.max(1e-8)).sqrt()
        }
    }
}

fn parse_metric(metric: &str) -> PyResult<u8> {
    match metric {
        "burrows_l1" => Ok(0),
        "wurzburg_cos" => Ok(1),
        "canberra" => Ok(2),
        "ruzicka" => Ok(3),
        "quadratic_l2" => Ok(4),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Unknown classical metric: {metric}"
        ))),
    }
}

/// Compute classical pairwise similarity matrix (`metric`: `"burrows_l1"`, `"wurzburg_cos"`, `"canberra"`, `"ruzicka"`, or `"quadratic_l2"`).
#[pyfunction]
#[pyo3(signature = (q, p, metric="wurzburg_cos", weights=None))]
pub fn classical_similarity_matrix<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, f32>,
    p: PyReadonlyArray2<'py, f32>,
    metric: &str,
    weights: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let metric_code = parse_metric(metric)?;
    let q_view = q.as_array();
    let p_view = p.as_array();
    let (nq, dq) = (q_view.nrows(), q_view.ncols());
    let (np, dp) = (p_view.nrows(), p_view.ncols());
    if dq != dp {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Q and P must have the same number of columns",
        ));
    }
    let w_vec: Option<Vec<f32>> = match weights {
        Some(w) => {
            let wv = w.as_array();
            if wv.len() != dq {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "weights length must match feature dimension",
                ));
            }
            Some(wv.iter().copied().collect())
        }
        None => None,
    };

    let q_flat = q_view
        .as_slice()
        .map(|s| s.to_vec())
        .unwrap_or_else(|| q_view.iter().copied().collect());
    let p_flat = p_view
        .as_slice()
        .map(|s| s.to_vec())
        .unwrap_or_else(|| p_view.iter().copied().collect());

    let rows: Vec<Vec<f32>> = py.allow_threads(|| {
        let w_ref = w_vec.as_deref();
        (0..nq)
            .into_par_iter()
            .map(|i| {
                let q_row = &q_flat[i * dq..(i + 1) * dq];
                let mut row = Vec::with_capacity(np);
                for j in 0..np {
                    let p_row = &p_flat[j * dp..(j + 1) * dp];
                    row.push(sim_pair_subset(q_row, p_row, None, w_ref, metric_code));
                }
                row
            })
            .collect()
    });

    PyArray2::from_vec2(py, &rows)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e}")))
}

/// Compute General Impostors (GI) verification score matrix (`float32[N_q, N_p]`).
#[pyfunction]
#[pyo3(signature = (q, p, n_iter=100, feat_frac=0.5, n_impostors=50, metric="wurzburg_cos", seed=42))]
pub fn general_impostors_matrix<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, f32>,
    p: PyReadonlyArray2<'py, f32>,
    n_iter: usize,
    feat_frac: f32,
    n_impostors: usize,
    metric: &str,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let metric_code = parse_metric(metric)?;
    let q_view = q.as_array();
    let p_view = p.as_array();
    let (nq, dq) = (q_view.nrows(), q_view.ncols());
    let (np, dp) = (p_view.nrows(), p_view.ncols());
    if dq != dp {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Q and P must have the same number of columns",
        ));
    }

    let q_flat = q_view
        .as_slice()
        .map(|s| s.to_vec())
        .unwrap_or_else(|| q_view.iter().copied().collect());
    let p_flat = p_view
        .as_slice()
        .map(|s| s.to_vec())
        .unwrap_or_else(|| p_view.iter().copied().collect());

    let k_feat = ((dq as f32) * feat_frac).ceil().max(1.0).min(dq as f32) as usize;
    let n_imp = n_impostors.min(np).max(1);

    // Precompute deterministic feature subsets and impostor pools per iteration
    let mut rng = seed;
    let mut iter_feats: Vec<Vec<usize>> = Vec::with_capacity(n_iter);
    let mut iter_imps: Vec<Vec<usize>> = Vec::with_capacity(n_iter);
    let mut all_f: Vec<usize> = (0..dq).collect();
    let mut all_p: Vec<usize> = (0..np).collect();

    for _ in 0..n_iter {
        for idx in 0..k_feat {
            let swap = idx + ((splitmix64(&mut rng) as usize) % (dq - idx));
            all_f.swap(idx, swap);
        }
        iter_feats.push(all_f[..k_feat].to_vec());

        for idx in 0..n_imp {
            let swap = idx + ((splitmix64(&mut rng) as usize) % (np - idx));
            all_p.swap(idx, swap);
        }
        iter_imps.push(all_p[..n_imp].to_vec());
    }

    let rows: Vec<Vec<f32>> = py.allow_threads(|| {
        let inv_n_iter = 1.0f32 / (n_iter.max(1) as f32);
        let inv_n_imp = 1.0f32 / (n_imp as f32);
        (0..nq)
            .into_par_iter()
            .map(|i| {
                let q_row = &q_flat[i * dq..(i + 1) * dq];
                let mut scores = vec![0.0f32; np];
                let mut imp_sims = vec![0.0f32; n_imp];

                for it in 0..n_iter {
                    let fcols = &iter_feats[it];
                    let imps = &iter_imps[it];
                    for (k, &imp_idx) in imps.iter().enumerate() {
                        let imp_row = &p_flat[imp_idx * dp..(imp_idx + 1) * dp];
                        imp_sims[k] = sim_pair_subset(q_row, imp_row, Some(fcols), None, metric_code);
                    }
                    for j in 0..np {
                        let p_row = &p_flat[j * dp..(j + 1) * dp];
                        let s = sim_pair_subset(q_row, p_row, Some(fcols), None, metric_code);
                        let beaten = imp_sims.iter().filter(|&&is| s > is).count();
                        scores[j] += (beaten as f32) * inv_n_imp * inv_n_iter;
                    }
                }
                scores
            })
            .collect()
    });

    PyArray2::from_vec2(py, &rows)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e}")))
}

/// Symmetric-Z normalization of a full similarity matrix `S` (`float32[N_q, N_p]`).
#[pyfunction]
pub fn symz_matrix<'py>(
    py: Python<'py>,
    s: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let view = s.as_array();
    let (nq, np) = (view.nrows(), view.ncols());
    let flat = view
        .as_slice()
        .map(|sl| sl.to_vec())
        .unwrap_or_else(|| view.iter().copied().collect());

    let (row_z, col_stats): (Vec<f32>, Vec<(f64, f64)>) = py.allow_threads(|| {
        let rz: Vec<Vec<f32>> = (0..nq)
            .into_par_iter()
            .map(|i| {
                let row = &flat[i * np..(i + 1) * np];
                let mean = row.iter().map(|&v| v as f64).sum::<f64>() / (np.max(1) as f64);
                let var = row
                    .iter()
                    .map(|&v| {
                        let d = (v as f64) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / (np.max(1) as f64);
                let inv_std = 1.0 / var.sqrt().max(1e-6);
                row.iter().map(|&v| (((v as f64) - mean) * inv_std) as f32).collect()
            })
            .collect();
        let mut rz_flat = vec![0.0f32; nq * np];
        for (i, r) in rz.into_iter().enumerate() {
            rz_flat[i * np..(i + 1) * np].copy_from_slice(&r);
        }

        let cs: Vec<(f64, f64)> = (0..np)
            .into_par_iter()
            .map(|j| {
                let mut sum = 0.0f64;
                for i in 0..nq {
                    sum += flat[i * np + j] as f64;
                }
                let mean = sum / (nq.max(1) as f64);
                let mut var = 0.0f64;
                for i in 0..nq {
                    let d = (flat[i * np + j] as f64) - mean;
                    var += d * d;
                }
                let inv_std = 1.0 / (var / (nq.max(1) as f64)).sqrt().max(1e-6);
                (mean, inv_std)
            })
            .collect();

        (rz_flat, cs)
    });

    let mut out = vec![0.0f32; nq * np];
    for i in 0..nq {
        for j in 0..np {
            let (cm, cinv) = col_stats[j];
            let cz = (((flat[i * np + j] as f64) - cm) * cinv) as f32;
            out[i * np + j] = 0.5 * (row_z[i * np + j] + cz);
        }
    }
    PyArray2::from_vec2(py, &out.chunks_exact(np).map(|c| c.to_vec()).collect::<Vec<_>>())
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e}")))
}
