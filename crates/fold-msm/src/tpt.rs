// Copyright (C) 2026 CRV Science Network (https://crvscience.com)
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://gnu.org>.

//! Transition Path Theory (TPT) reactive flux, Mean First Passage Times (MFPTs),
//! and widest-bottleneck dominant folding pathway decomposition for reversible MSMs.

use crate::clustering::MsmError;
use crate::transition::{gaussian_solve, ReversibleMsmModel};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Single reactive folding pathway decomposed from the net TPT flux network.
#[derive(Debug, Clone)]
pub struct TptPathway {
    pub rank: usize,
    pub microstate_path: Vec<usize>,
    pub macrostate_path: Vec<usize>,
    pub bottleneck_flux: f64,
    pub flux_fraction: f64,
}

/// Complete Transition Path Theory (TPT) kinetic flux & MFPT summary for a reversible MSM.
#[derive(Debug, Clone)]
pub struct TptFluxAnalysis {
    pub source_microstate: usize,
    pub sink_microstate: usize,
    pub lag_time_ps: f64,
    pub total_reactive_flux: f64,
    pub folding_rate_per_ps: f64,
    pub unfolding_rate_per_ps: f64,
    pub mfpt_unfolded_to_folded_ps: f64,
    pub mfpt_folded_to_unfolded_ps: f64,
    pub max_intermediate_flux_residual: f64,
    pub reactive_net_flux: Vec<Vec<f64>>,
    pub dominant_pathways: Vec<TptPathway>,
    pub explained_flux_fraction: f64,
}

/// Solves Mean First Passage Times `m_i -> target` from `(I - T_{S^c, S^c}) m = tau * 1`.
fn solve_mfpt_to_target(t_mat: &[Vec<f64>], lag_ps: f64, start: usize, target: usize) -> f64 {
    let k = t_mat.len();
    if k < 2 || start >= k || target >= k || start == target || !lag_ps.is_finite() || lag_ps <= 0.0
    {
        return 0.0;
    }
    let non_target: Vec<usize> = (0..k).filter(|&i| i != target).collect();
    let m = non_target.len();
    let mut mat = vec![vec![0.0_f64; m]; m];
    let rhs = vec![lag_ps; m];

    for (r, &st_i) in non_target.iter().enumerate() {
        for (c, &st_j) in non_target.iter().enumerate() {
            mat[r][c] = (if r == c { 1.0 } else { 0.0 }) - t_mat[st_i][st_j];
        }
    }

    if let Some(sol) = gaussian_solve(mat, rhs) {
        if let Some(pos) = non_target.iter().position(|&st| st == start) {
            let val = sol[pos];
            if val.is_finite() && val >= 0.0 {
                return val;
            }
        }
    }
    0.0
}

/// Finds the widest-bottleneck simple path from `source` to `sink` in `flux`.
fn find_widest_path(flux: &[Vec<f64>], source: usize, sink: usize) -> Option<(Vec<usize>, f64)> {
    let k = flux.len();
    if source >= k || sink >= k || source == sink {
        return None;
    }
    let mut best_cap = vec![0.0_f64; k];
    let mut prev: Vec<Option<usize>> = vec![None; k];
    let mut visited = vec![false; k];
    best_cap[source] = f64::INFINITY;

    for _ in 0..k {
        let mut u_opt = None;
        let mut u_cap = 0.0_f64;
        for i in 0..k {
            if !visited[i] && best_cap[i] > u_cap {
                u_cap = best_cap[i];
                u_opt = Some(i);
            }
        }
        let Some(u) = u_opt else {
            break;
        };
        if u == sink {
            break;
        }
        visited[u] = true;
        for v in 0..k {
            if visited[v] {
                continue;
            }
            let edge_cap = flux[u][v];
            if edge_cap <= 1.0e-15 {
                continue;
            }
            let cand = best_cap[u].min(edge_cap);
            if cand > best_cap[v] {
                best_cap[v] = cand;
                prev[v] = Some(u);
            }
        }
    }

    let cap = best_cap[sink];
    if !cap.is_finite() || cap <= 1.0e-15 {
        return None;
    }

    let mut rev_path = vec![sink];
    let mut cur = sink;
    while cur != source {
        let Some(p) = prev[cur] else {
            return None;
        };
        rev_path.push(p);
        cur = p;
    }
    rev_path.reverse();
    Some((rev_path, cap))
}

/// Computes exact Transition Path Theory (`TPT`) net reactive flux, MFPTs, folding/unfolding rates,
/// and bottleneck-greedy dominant folding pathways for a [`ReversibleMsmModel`].
pub fn compute_tpt_flux_analysis(msm: &ReversibleMsmModel, max_pathways: usize) -> TptFluxAnalysis {
    let k = msm.num_microstates;
    let src = msm.unfolded_source_microstate.min(k.saturating_sub(1));
    let snk = msm.folded_sink_microstate.min(k.saturating_sub(1));
    let lag_ps = msm.lag_time_ps.max(1.0e-9);

    let mut net_flux = vec![vec![0.0_f64; k]; k];
    if k < 2 || src == snk {
        return TptFluxAnalysis {
            source_microstate: src,
            sink_microstate: snk,
            lag_time_ps: lag_ps,
            total_reactive_flux: 0.0,
            folding_rate_per_ps: 0.0,
            unfolding_rate_per_ps: 0.0,
            mfpt_unfolded_to_folded_ps: 0.0,
            mfpt_folded_to_unfolded_ps: 0.0,
            max_intermediate_flux_residual: 0.0,
            reactive_net_flux: net_flux,
            dominant_pathways: Vec::new(),
            explained_flux_fraction: 0.0,
        };
    }

    // Gross reactive flux f_{ij} = pi_i * (1 - q^+_i) * T_ij * q^+_j for reversible MSMs
    let mut gross = vec![vec![0.0_f64; k]; k];
    for i in 0..k {
        let qi_minus = (1.0 - msm.folding_committor[i]).clamp(0.0, 1.0);
        let pi_i = msm.stationary_pi[i].max(0.0);
        for j in 0..k {
            if i == j {
                continue;
            }
            let qj_plus = msm.folding_committor[j].clamp(0.0, 1.0);
            gross[i][j] = pi_i * qi_minus * msm.transition_matrix[i][j] * qj_plus;
        }
    }

    for i in 0..k {
        for j in 0..k {
            if i == j {
                continue;
            }
            let diff = gross[i][j] - gross[j][i];
            if diff > 0.0 {
                net_flux[i][j] = diff;
            }
        }
    }

    // Total reactive flux leaving unfolded source A
    let total_reactive_flux: f64 = (0..k)
        .filter(|&j| j != src)
        .map(|j| net_flux[src][j])
        .sum();

    // Verify Kirchhoff flux conservation on all intermediate states I = V \ {A, B}
    let mut max_intermediate_flux_residual = 0.0_f64;
    for i in 0..k {
        if i == src || i == snk {
            continue;
        }
        let out_i: f64 = (0..k).map(|j| net_flux[i][j]).sum();
        let in_i: f64 = (0..k).map(|j| net_flux[j][i]).sum();
        max_intermediate_flux_residual = max_intermediate_flux_residual.max((out_i - in_i).abs());
    }

    let pop_a_norm: f64 = (0..k)
        .map(|i| msm.stationary_pi[i] * (1.0 - msm.folding_committor[i]).clamp(0.0, 1.0))
        .sum();
    let pop_b_norm: f64 = (0..k)
        .map(|i| msm.stationary_pi[i] * msm.folding_committor[i].clamp(0.0, 1.0))
        .sum();

    let folding_rate_per_ps = if pop_a_norm > 1.0e-18 {
        total_reactive_flux / (lag_ps * pop_a_norm)
    } else {
        0.0
    };
    let unfolding_rate_per_ps = if pop_b_norm > 1.0e-18 {
        total_reactive_flux / (lag_ps * pop_b_norm)
    } else {
        0.0
    };

    let mfpt_unfolded_to_folded_ps =
        solve_mfpt_to_target(&msm.transition_matrix, lag_ps, src, snk);
    let mfpt_folded_to_unfolded_ps =
        solve_mfpt_to_target(&msm.transition_matrix, lag_ps, snk, src);

    // Greedy widest-bottleneck pathway decomposition
    let mut residual = net_flux.clone();
    let mut dominant_pathways = Vec::new();
    let mut explained = 0.0_f64;
    let limit = max_pathways.max(1);

    for rank in 1..=limit {
        let Some((micro_path, cap)) = find_widest_path(&residual, src, snk) else {
            break;
        };
        for pair in micro_path.windows(2) {
            residual[pair[0]][pair[1]] = (residual[pair[0]][pair[1]] - cap).max(0.0);
        }
        let macro_path: Vec<usize> = micro_path
            .iter()
            .map(|&s| msm.microstate_to_macrostate.get(s).copied().unwrap_or(0))
            .collect();
        let frac = if total_reactive_flux > 1.0e-18 {
            (cap / total_reactive_flux).clamp(0.0, 1.0)
        } else {
            0.0
        };
        explained += frac;
        dominant_pathways.push(TptPathway {
            rank,
            microstate_path: micro_path,
            macrostate_path: macro_path,
            bottleneck_flux: cap,
            flux_fraction: frac,
        });
    }

    TptFluxAnalysis {
        source_microstate: src,
        sink_microstate: snk,
        lag_time_ps: lag_ps,
        total_reactive_flux,
        folding_rate_per_ps,
        unfolding_rate_per_ps,
        mfpt_unfolded_to_folded_ps,
        mfpt_folded_to_unfolded_ps,
        max_intermediate_flux_residual,
        reactive_net_flux: net_flux,
        dominant_pathways,
        explained_flux_fraction: explained.clamp(0.0, 1.0),
    }
}

/// Formats [`TptFluxAnalysis`] as deterministic pretty-printed JSON.
pub fn format_tpt_flux_json(tpt: &TptFluxAnalysis) -> String {
    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"schema_version\": \"beofold-tpt-flux/v1\",");
    let _ = writeln!(out, "  \"source_microstate\": {},", tpt.source_microstate);
    let _ = writeln!(out, "  \"sink_microstate\": {},", tpt.sink_microstate);
    let _ = writeln!(out, "  \"lag_time_ps\": {:.6},", tpt.lag_time_ps);
    let _ = writeln!(
        out,
        "  \"total_reactive_flux\": {:.8e},",
        tpt.total_reactive_flux
    );
    let _ = writeln!(
        out,
        "  \"folding_rate_per_ps\": {:.8e},",
        tpt.folding_rate_per_ps
    );
    let _ = writeln!(
        out,
        "  \"unfolding_rate_per_ps\": {:.8e},",
        tpt.unfolding_rate_per_ps
    );
    let _ = writeln!(
        out,
        "  \"mfpt_unfolded_to_folded_ps\": {:.6},",
        tpt.mfpt_unfolded_to_folded_ps
    );
    let _ = writeln!(
        out,
        "  \"mfpt_folded_to_unfolded_ps\": {:.6},",
        tpt.mfpt_folded_to_unfolded_ps
    );
    let _ = writeln!(
        out,
        "  \"max_intermediate_flux_residual\": {:.6e},",
        tpt.max_intermediate_flux_residual
    );
    let _ = writeln!(
        out,
        "  \"explained_flux_fraction\": {:.6},",
        tpt.explained_flux_fraction
    );
    let _ = writeln!(out, "  \"dominant_pathways\": [");
    let n = tpt.dominant_pathways.len();
    for (idx, p) in tpt.dominant_pathways.iter().enumerate() {
        let comma = if idx + 1 < n { "," } else { "" };
        let micro_str: Vec<String> = p.microstate_path.iter().map(|s| s.to_string()).collect();
        let macro_str: Vec<String> = p.macrostate_path.iter().map(|m| m.to_string()).collect();
        let _ = writeln!(
            out,
            "    {{\"rank\": {}, \"microstate_path\": [{}], \"macrostate_path\": [{}], \"bottleneck_flux\": {:.8e}, \"flux_fraction\": {:.6}}}{}",
            p.rank,
            micro_str.join(", "),
            macro_str.join(", "),
            p.bottleneck_flux,
            p.flux_fraction,
            comma
        );
    }
    let _ = writeln!(out, "  ]");
    let _ = writeln!(out, "}}");
    out
}

/// Formats dominant folding pathways as RFC 4180 CSV.
pub fn format_tpt_pathways_csv(tpt: &TptFluxAnalysis) -> String {
    let mut out = String::from(
        "rank,microstate_path,macrostate_path,bottleneck_flux,flux_fraction,mfpt_u_to_f_ps,mfpt_f_to_u_ps\n",
    );
    for p in &tpt.dominant_pathways {
        let micro_chain: Vec<String> = p.microstate_path.iter().map(|s| format!("S{s}")).collect();
        let macro_chain: Vec<String> = p.macrostate_path.iter().map(|m| format!("M{m}")).collect();
        let _ = writeln!(
            out,
            "{},{},{},{:.8e},{:.6},{:.6},{:.6}",
            p.rank,
            micro_chain.join("->"),
            macro_chain.join("->"),
            p.bottleneck_flux,
            p.flux_fraction,
            tpt.mfpt_unfolded_to_folded_ps,
            tpt.mfpt_folded_to_unfolded_ps
        );
    }
    out
}

/// Exports `tpt_flux.json` and `tpt_pathways.csv` into `out_dir`.
pub fn export_tpt_flux_report(
    out_dir: &Path,
    msm: &ReversibleMsmModel,
    max_pathways: usize,
) -> Result<(PathBuf, PathBuf, TptFluxAnalysis), MsmError> {
    fs::create_dir_all(out_dir)?;
    let tpt = compute_tpt_flux_analysis(msm, max_pathways);

    let json_path = out_dir.join("tpt_flux.json");
    let mut jw = BufWriter::new(File::create(&json_path)?);
    jw.write_all(format_tpt_flux_json(&tpt).as_bytes())?;
    jw.flush()?;

    let csv_path = out_dir.join("tpt_pathways.csv");
    let mut cw = BufWriter::new(File::create(&csv_path)?);
    cw.write_all(format_tpt_pathways_csv(&tpt).as_bytes())?;
    cw.flush()?;

    Ok((json_path, csv_path, tpt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clustering::{cluster_conformations_kmedoids, compute_pairwise_rmsd_matrix, ConformationalFrame};
    use crate::transition::estimate_reversible_msm;
    use fold_physics::ProteinTopology;
    use fold_proto::WorkUnitId;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn tpt_flux_conserves_intermediate_flow_and_computes_exact_mfpt_bounds() {
        let (topo, base) = ProteinTopology::build_polypeptide_from_sequence("WKDG", "WKDG");
        let mut frames = Vec::new();
        for run in 0..3u32 {
            for step in 0..16u32 {
                let mut pos = base.clone();
                let shift = ((step as f32) - 7.5).abs() * 0.6 + (run as f32) * 0.25;
                for (ai, p) in pos.iter_mut().enumerate() {
                    p[0] += (ai as f32) * 0.14 * shift;
                }
                frames.push(ConformationalFrame {
                    frame_idx: frames.len(),
                    wu_id: WorkUnitId::new(1, run, 0, step),
                    chain_step: step,
                    checkpoint_blake3: [0u8; 32],
                    temperature_kelvin: 300.0,
                    potential_energy_kcal: -55.0 + (shift as f64) * 3.5,
                    rg_angstrom: 5.2 + (shift as f64) * 0.75,
                    sasa_angstrom2: 580.0,
                    rmsd_to_seed_ang: shift as f64,
                    rmsd_to_lowest_energy_ang: shift as f64,
                    positions_angstrom: pos,
                });
            }
        }

        let rmsd_mat = compute_pairwise_rmsd_matrix(&topo, &frames);
        let clustering = cluster_conformations_kmedoids(&frames, &rmsd_mat, 5, None);
        let msm = estimate_reversible_msm(&frames, &clustering, 1, 0.5, 300.0, 2)
            .expect("estimate reversible MSM");

        let tpt = compute_tpt_flux_analysis(&msm, 6);
        assert!(tpt.total_reactive_flux > 0.0, "expected positive TPT flux");
        assert!(
            tpt.max_intermediate_flux_residual < 1.0e-12,
            "Kirchhoff conservation violated: {}",
            tpt.max_intermediate_flux_residual
        );
        assert!(tpt.mfpt_unfolded_to_folded_ps > 0.0);
        assert!(tpt.mfpt_folded_to_unfolded_ps > 0.0);
        assert!(tpt.folding_rate_per_ps > 0.0);
        assert!(!tpt.dominant_pathways.is_empty());
        assert!(tpt.explained_flux_fraction > 0.99);

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("beofold_tpt_{}_{}", std::process::id(), nanos));
        let (json_path, csv_path, _) =
            export_tpt_flux_report(&tmp, &msm, 6).expect("export TPT flux report");
        let json_txt = fs::read_to_string(&json_path).expect("read tpt_flux.json");
        assert!(json_txt.contains("\"schema_version\": \"beofold-tpt-flux/v1\""));
        assert!(json_txt.contains("\"mfpt_unfolded_to_folded_ps\""));
        let csv_txt = fs::read_to_string(&csv_path).expect("read tpt_pathways.csv");
        assert!(csv_txt.starts_with("rank,microstate_path,macrostate_path,"));
        assert!(csv_txt.lines().count() >= 2);
        let _ = fs::remove_dir_all(&tmp);
    }
}
