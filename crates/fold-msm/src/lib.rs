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

#![forbid(unsafe_code)]

pub mod clustering;
pub mod contacts;
pub mod diagnostics;
pub mod landscape;
pub mod pca;
pub mod rmsf;
pub mod structural;
pub mod tpt;
pub mod transition;

pub use clustering::{
    cluster_conformations_kmedoids, compute_pairwise_rmsd_matrix, extract_project_frames,
    ConformationalFrame, MicrostateClustering, MsmError,
};
pub use contacts::{
    compute_contact_coupling_audit, export_contact_coupling_audit, format_contact_coupling_csv,
    format_contact_coupling_json, MsmContactCouplingAudit, ResidueCouplingNode,
    ResidueCouplingPair,
};
pub use diagnostics::{
    compute_msm_diagnostics, compute_vamp2_and_spectral_gap, export_msm_diagnostics,
    format_msm_diagnostics_csv, format_msm_diagnostics_json, ChapmanKolmogorovEntry,
    ImpliedTimescalePoint, MsmDiagnosticDigest,
};
pub use landscape::{
    compute_2d_pmf_grid, export_msm_bundle, extract_pmf_iso_contours, ExportedMsmArtifacts,
    PmfContourLevel, PmfGrid2D,
};
pub use pca::{
    compute_essential_dynamics_audit, compute_hess_cosine_content, compute_mode_collectivity,
    compute_schlitter_entropy_j_mol_k, export_essential_dynamics_audit,
    format_essential_dynamics_csv, format_essential_dynamics_json, MacrostatePcProjection,
    MsmEssentialDynamicsAudit, PrincipalModeSummary,
};
pub use rmsf::{
    compute_per_residue_rmsf_audit, export_per_residue_rmsf_audit, format_rmsf_audit_csv,
    format_rmsf_audit_json, horn_align_coords, rmsf_to_b_factor, MsmRmsfAudit,
    ResidueFlexibilityProfile,
};
pub use structural::{
    classify_backbone_ss_fractions, compute_macrostate_structural_audit,
    export_macrostate_structural_audit, format_structural_audit_csv,
    format_structural_audit_json, BackboneSsClass, MacrostateStructuralMetrics,
    MsmStructuralAudit,
};
pub use tpt::{
    compute_tpt_flux_analysis, export_tpt_flux_report, format_tpt_flux_json,
    format_tpt_pathways_csv, TptFluxAnalysis, TptPathway,
};
pub use transition::{
    cyclic_jacobi_symmetric_eigen, estimate_reversible_msm, estimate_reversible_msm_with_max_temp,
    MetastableMacrostate, ReversibleMsmModel,
};
