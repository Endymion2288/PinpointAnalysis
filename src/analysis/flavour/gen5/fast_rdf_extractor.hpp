#pragma once
// High-Throughput C++17/20 ROOT RDataFrame Extractor for Pinpoint-Gen5 (MC 10085-10088)
//
// Strictly synced to:
//   - src/analysis/flavour/gen5/seal_and_splits.py
//   - src/analysis/flavour/gen5/geometry_p0.py
//   - src/analysis/flavour/gen5/observables_frontend.py
//   - src/analysis/flavour/gen5/observable_router.py
//   - src/analysis/flavour/gen5/truth_kinematics.py

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <regex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <ROOT/RDataFrame.hxx>
#include <ROOT/RVec.hxx>
#include <TFile.h>
#include <TROOT.h>
#include <TTree.h>

namespace gen5 {

static constexpr int N_MAX_CLUSTERS = 4096;
static constexpr int N_PLANES = 15;
static constexpr int N_TARGET_PLANES = 12;
static constexpr int N_PANELS = 96;
static constexpr int N_STATIONS = 54;
static constexpr int N_BARS = 40;
static constexpr double PITCH_X_MM = 0.020800;
static constexpr double PITCH_Y_MM = 0.022800;
static constexpr float SPEC_DEDUP_RADIUS_MM = 0.1f;

// Exact IEEE-754 float32 -> float16 converter for 14 B/cl R3 master & 4 B/subpix sidecar
inline uint16_t float32_to_fp16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    uint32_t frac = bits & 0x007FFFFFU;
    if (((bits >> 23) & 0xFFU) == 0xFFU) {
        if (frac == 0) return static_cast<uint16_t>(sign | 0x7C00U); // Inf
        return static_cast<uint16_t>(sign | 0x7E00U);                // NaN
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        frac |= 0x00800000U;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t mant = frac >> shift;
        return static_cast<uint16_t>(sign | mant);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFU); // clamp finite max 65504
    }
    uint32_t round_bit = (frac >> 12) & 1U;
    uint32_t mant = (frac >> 13) + round_bit;
    if (mant >= 0x0400U) {
        mant = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFU);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant & 0x03FFU));
}

#pragma pack(push, 1)
// Exact 14 B/cl R3 lossless dual-table master cluster record (Gen6 07 §1.1 & 08 §5)
struct R3Cluster14B {
    uint8_t plane;          // 1 B [0..14]
    uint16_t peak_col;      // 2 B [0..12787 @ exact 0.020800 mm]
    uint16_t peak_row;      // 2 B [0..8595  @ exact 0.022800 mm]
    uint8_t dc_box;         // 1 B [1..255]
    uint8_t dr_box;         // 1 B [1..255]
    uint8_t emax_q;         // 1 B round(clamp(e_max / e_sum, 0, 1) * 255)
    uint8_t sig_c_q;        // 1 B round(clamp(sig_c / 8.0, 0, 1) * 255)
    uint8_t sig_r_q;        // 1 B round(clamp(sig_r / 8.0, 0, 1) * 255)
    uint8_t sig_cr_q;       // 1 B round(clamp((rho_cr + 1.0) * 0.5, 0, 1) * 255)
    uint8_t n_pix_peaks;    // 1 B low 5 bits: min(n_pix, 31); high 3 bits: min(n_peaks, 7)
    uint16_t edep_mip_f16;  // 2 B IEEE-754 float16
};

struct R3SubPix4B {
    int8_t dcol;            // 1 B col - peak_col clamped to [-127, 127]
    int8_t drow;            // 1 B row - peak_row clamped to [-127, 127]
    uint16_t q_mip_f16;     // 2 B IEEE-754 float16
};
#pragma pack(pop)
static_assert(sizeof(R3Cluster14B) == 14, "R3Cluster14B must be exactly 14 bytes/cluster");
static_assert(sizeof(R3SubPix4B) == 4, "R3SubPix4B must be exactly 4 bytes/subpixel");

static constexpr double PIXEL_THR_MEV = 0.000360;       // 0.360 keV
static constexpr double PIXEL_ENC_MEV = 0.000036;       // 0.036 keV (10 e-)
static constexpr double PIXEL_MIP_MEDIAN_KEV = 3.08;
static constexpr double PIXEL_DOUBLE_MIP_THR = 1.65;

static constexpr double SIPM_NPIX = 14400.0;
static constexpr double SIPM_SAT_FLAG_PE = 13800.0;
static constexpr double SIPM_TIME_THR_PE = 3.0;
static constexpr double BC408_TAU_SCINT_NS = 2.1;
static constexpr double SIPM_EFF_PE_PER_MEV = 378.5;

static constexpr double MAGNET_BORE_X_MM = 0.0;
static constexpr double MAGNET_BORE_Y_MM = -10.0;
static constexpr double IN_BORE_R_MAX_MM = 95.0;
static constexpr double NON_BORE_R_MIN_MM = 100.0;
static constexpr double SAGITTA_CONST_GEV_MM = 100.82;

// Exact locked thresholds from observable_router.py (Stage 331 finalized E5-B)
static constexpr double SCINT_STATION_ACTIVE_PE = 50.0;
static constexpr double FRONT30_SCINT_MIN_PE = 100.0;
static constexpr double FRONT30_CONE_MM_PER_BLOCK = 1.5;
static constexpr double FRONT30_MIN_EDEP_MIP = 0.45;
static constexpr int FRONT30_COINC_MIN_PLANES = 2;
static constexpr int FRONT30_COINC_MIN_PAIRS = 5;
static constexpr int FRONT30_COINC_MIN_UNIQUE_HITS = 5;
static constexpr double FRONT30_SCINT_X_MATCH_MM = 45.0;
static constexpr double FRONT30_SCINT_X_MAX_MM = 128.0;
static constexpr double FRONT30_SI_Y_MARGIN_MM = 6.0;
static constexpr int INTERM_SCINT_MAX_DELTA_ST = 1;
static constexpr int INTERM_SI_MIN_CLUSTERS = 2;
static constexpr int S_INTER_STATIONS[6] = {12, 19, 26, 33, 40, 47};

struct Gen5GeomC {
    int32_t nx;
    int32_t ny;
    int32_t n_planes;
    int32_t n_target_planes;
    double dx_mm;
    double dy_mm;
    double px_min;
    double px_max;
    double py_min;
    double py_max;
    double pixel_z_mm[N_PLANES];
    int32_t panel_to_station[N_PANELS];
    int32_t panel_to_view[N_PANELS];
    double scint_panel_z_mm[N_PANELS];
    double station_z_mm[N_STATIONS];
    int32_t station_has_y[N_STATIONS];
    double bar_x_centers_mm[N_BARS];
    double bar_y_centers_mm[N_BARS];
    double x_scint_center;
    double y_scint_center;
    double front30_z_lo;
    double front30_z_hi;
    double interm_z_lo[6];
    double interm_z_hi[6];
};

struct Gen5EventRow {
    // Pure-observable identifiers & summaries
    int32_t run_id;
    int32_t chunk_id;
    int32_t evt_id;
    int8_t r_mod20;
    int8_t is_empty;
    int8_t regime_obs_id;          // 0=Front30_obs, 1=Interm150_obs, 2=ScintOnly_obs, 3=InBore-Muon_obs
    int8_t legacy_obs_domain_id;   // 1=D1_obs, 2=D2_obs, 3=D3_obs
    int8_t has_front30_obs;
    int8_t has_interm150_obs;
    int8_t has_scintonly_obs;
    int8_t has_inbore_muon_obs;
    int16_t first_scint_station;   // 0..53 or 54 if none >= 15 PE
    int16_t first_si_plane;        // 0..11 or 15 if none >= 0.45 MIP
    int16_t n_coinc_front_si_planes;
    int16_t n_coinc_front_pairs;
    int32_t n_raw_clusters;
    int32_t n_kept_clusters;
    int32_t n_active_bars;
    int32_t n_sat_bars;
    int16_t n_inbore_hits;
    int16_t n_nonbore_hits;
    int16_t n_inbore_tracks;
    int16_t has_os_dimuon;
    float scint_pe_sum;
    float scint_front_pe_sum;
    float scint_tobit_mev_sum;
    float cal_start_x_mm;
    float cal_start_y_mm;
    float cal_start_z_mm;
    float pix_double_mip_frac;
    float lead_inbore_p_gev;
    float lead_inbore_qp;
    float dimuon_p_sum_gev;
    // Exact 8-dim o_route(x) matching observable_router.py
    float o_route_0;
    float o_route_1;
    float o_route_2;
    float o_route_3;
    float o_route_4;
    float o_route_5;
    float o_route_6;
    float o_route_7;

    // Training-only truth columns (ZEROED & NEVER READ when extract_truth == 0, e.g. r == 14!)
    int8_t label_4;
    int8_t label_7;
    int8_t bg_proc_id;             // 0=eCC_light,1=eCC_charm,2=muCC_light,3=muCC_charm,4=NC,-1=tau
    int8_t tau_branch;             // -1=non-tau, 0=tau_e, 1=tau_mu, 2=tau_had
    int8_t tau_branch_valid;
    int8_t charm_flag;
    int8_t is_w184;
    int8_t region_true_id;         // 0=Front30, 1=Interm150, 2=Fortune, 3=OuterW
    int8_t has_true_sv;
    int8_t has_semilep_charm_nu;
    int16_t tgt_z;
    int16_t true_n_pi0;
    int16_t pad1;
    float init_e_gev;
    float init_x_mm;
    float init_y_mm;
    float init_z_mm;
    float init_px_gev;
    float init_py_gev;
    float init_pz_gev;
    float true_sv_x_mm;
    float true_sv_y_mm;
    float true_sv_z_mm;
    float tau_decay_L3d_mm;
    float tau_decay_dz_mm;
    float charm_decay_L3d_mm;
    float true_p_vis_x_gev;
    float true_p_vis_y_gev;
    float true_p_vis_z_gev;
    float true_e_vis_gev;
    float true_pt_vis_gev;
    float true_pt_miss_gev;
    float true_e_had_gev;
    float true_e_lep_gev;
    float true_nomad_cos_philH;
    float charm_nu_pt_gev;
    float charm_nu_e_gev;
    float true_bar_edep_mev_sum;
};

struct Gen5ChunkResult {
    int32_t status = 0;
    std::string error_msg;

    std::vector<Gen5EventRow> events;

    // CSR pixel clusters (exact 5.2x5.7 um precision in 8 bytes/cluster)
    std::vector<uint32_t> pix_indptr;
    std::vector<uint8_t> pix_plane;
    std::vector<uint16_t> pix_row_q;      // round(row_mean * 4)
    std::vector<uint16_t> pix_col_q;      // round(col_mean * 4)
    std::vector<uint8_t> pix_n_pix;
    std::vector<float> pix_edep_mip;
    std::vector<uint8_t> pix_origin;      // optional truth sidecar
    std::vector<int32_t> pix_dom_tid;     // optional truth sidecar

    // CSR scintillator bars (causal 54-station + DAMPE flanks)
    std::vector<uint32_t> bar_indptr;
    std::vector<uint8_t> bar_station;
    std::vector<uint8_t> bar_view_idx;    // (view << 6) | bar_idx
    std::vector<uint16_t> bar_pe_sat;
    std::vector<float> bar_time_ns;
    std::vector<uint16_t> bar_flank_near_pe;
    std::vector<uint16_t> bar_flank_far_pe;
    std::vector<uint16_t> bar_flank_long_pe;
    std::vector<float> bar_true_edep_mev; // optional truth sidecar

    // CSR spectrometer hits (hard radial zone split)
    std::vector<uint32_t> spec_indptr;
    std::vector<uint8_t> spec_station;
    std::vector<int8_t> spec_zone;
    std::vector<float> spec_x_mm;
    std::vector<float> spec_y_mm;

    // Gen6 Priority-#1 Lossless R3 Dual-Table (populated when export_r3_uncapped == true)
    // Exact 14 B/cl master table + 4 B/subpix n_pix>=2 sidecar + event-level ev_raw_ptr ONLY
    // (ZERO cl_raw_ptr on disk; derived per-batch via cumsum(where(n_pix>=2, n_pix, 0)))
    std::vector<int64_t> r3_ev_cl_ptr;
    std::vector<R3Cluster14B> r3_clusters;
    std::vector<R3SubPix4B> r3_raw_subpix;
    std::vector<int64_t> r3_ev_raw_ptr;

    // Gen6 truth & provenance extensions (truth vectors strictly empty when r_mod20 == 14 or !extract_truth)
    std::vector<int32_t> pix_parent_tid;
    std::vector<int32_t> pix_dom_pdg;     // full int32 PDG of dominant track (preserves nuclear ions 1000ZZZAAA0)
    std::vector<uint8_t> sig44_label;
    std::vector<float> ev_sim_diffusion_um;
    std::vector<uint8_t> ev_mc_provenance_id;
};

// ---------------------------------------------------------------------------
// Blinding guard in C++ (mirrors seal_and_splits.py & Gen6SealAuditGuard)
// ---------------------------------------------------------------------------
inline bool _check_single_root_path_string(
    const std::string& path,
    bool allow_holdout,
    bool gen6_mode,
    int32_t& out_run_id,
    int32_t& out_chunk_id,
    std::string& err
) {
    std::string low = path;
    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return std::tolower(c); });
    static const char* kForbidden[] = {
        "10081", "10082", "10083", "10084",
        "v6_clean_v3", "l2_ssl_300k", "l1_cluster_sidecar",
        "sealed_truth_meta", "cal-a", "cal_a", "cut-b", "cut_b",
        "confirm", "shards/10", "shards/11", "shards/12", "shards/13", "shards/14"
    };
    for (const char* tok : kForbidden) {
        if (low.find(tok) != std::string::npos) {
            err = std::string("SealViolation: forbidden path token '") + tok + "' in " + path;
            return false;
        }
    }
    static const std::regex kChunkRe(R"((?:^|[^0-9])(1008[5-8])(?:[_/\\-]+|(?:[/\\][^/\\]+)*[/\\](?:1008[5-8][_-])?)0*(\d+)\.root$)");
    std::smatch m;
    if (!std::regex_search(path, m, kChunkRe)) {
        err = "SealViolation: path is not an official MC 10085-10088 .root chunk: " + path;
        return false;
    }
    out_run_id = std::stoi(m[1].str());
    out_chunk_id = std::stoi(m[2].str());
    int r = out_chunk_id % 20;
    if (r >= 16) {
        err = "SealViolation: sealed chunk r=" + std::to_string(r) + " blocked: " + path;
        return false;
    }
    if (gen6_mode) {
        if (r == 15) {
            err = "SealViolation: retired Gen5 dev_holdout (r==15) permanently blocked in Gen6: " + path;
            return false;
        }
        if (r == 13) {
            err = "SealViolation: Gen6-Reserve-Holdout (r==13) locked: " + path;
            return false;
        }
        if (r == 12 && !allow_holdout) {
            err = "SealViolation: Gen6-Holdout-Int (r==12) locked without explicit authorization: " + path;
            return false;
        }
    } else if (r == 15 && !allow_holdout) {
        err = "SealViolation: untouched dev_holdout (r==15) locked: " + path;
        return false;
    }
    return true;
}

inline bool check_unsealed_root_path(
    const std::string& path,
    bool allow_holdout,
    int32_t& out_run_id,
    int32_t& out_chunk_id,
    std::string& err,
    bool gen6_mode = false
) {
    // Check raw path first
    if (!_check_single_root_path_string(path, allow_holdout, gen6_mode, out_run_id, out_chunk_id, err)) {
        return false;
    }
    // Resolve symlinks via POSIX realpath() so symlinks cannot bypass blinding!
    char resolved_buf[PATH_MAX];
    if (::realpath(path.c_str(), resolved_buf) != nullptr) {
        std::string resolved(resolved_buf);
        if (resolved != path) {
            int32_t r_id = 0, c_id = 0;
            if (!_check_single_root_path_string(resolved, allow_holdout, gen6_mode, r_id, c_id, err)) {
                return false;
            }
            out_run_id = r_id;
            out_chunk_id = c_id;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Fast deterministic SplitMix64 + Box-Muller RNG
// ---------------------------------------------------------------------------
struct FastRng {
    uint64_t s;
    bool has_spare = false;
    double spare = 0.0;

    explicit FastRng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}

    inline uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    inline double uniform01() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    inline double normal(double sigma) {
        if (has_spare) {
            has_spare = false;
            return spare * sigma;
        }
        double u1 = std::max(1e-15, uniform01());
        double u2 = uniform01();
        double r = std::sqrt(-2.0 * std::log(u1));
        double theta = 6.28318530717958647692 * u2;
        spare = r * std::sin(theta);
        has_spare = true;
        return r * std::cos(theta) * sigma;
    }
};

// ---------------------------------------------------------------------------
// Fast Exact 8-Connected Pixel Clustering (O(N log N) per plane)
// ---------------------------------------------------------------------------
struct RawPixHit {
    uint8_t layer;
    uint16_t row;
    uint16_t col;
    float edep_mev;
    uint8_t origin;
    int32_t tid;
    int32_t parent_tid;
    int32_t pdg;
};

struct PixCluster {
    uint8_t plane;
    uint16_t row_q;
    uint16_t col_q;
    uint8_t n_pix;
    float x_mm;
    float y_mm;
    float z_mm;
    float edep_mip;
    uint8_t origin;
    int32_t dom_tid;
    int32_t parent_tid;
    int32_t dom_pdg;
    // Gen6 R3 14 B/cl morphology fields
    uint16_t peak_col;
    uint16_t peak_row;
    uint8_t dc_box;
    uint8_t dr_box;
    uint8_t emax_q;
    uint8_t sig_c_q;
    uint8_t sig_r_q;
    uint8_t sig_cr_q;
    uint8_t n_pix_peaks;
    uint32_t subpix_offset;
    uint8_t subpix_count;
};

inline void cluster_pixels_8conn(
    std::vector<RawPixHit>& hits,
    const Gen5GeomC& g,
    std::vector<PixCluster>& out_clusters,
    std::vector<R3SubPix4B>* out_r3_subpix = nullptr,
    bool compute_r3_morph = false
) {
    out_clusters.clear();
    if (out_r3_subpix != nullptr) out_r3_subpix->clear();
    const size_t n = hits.size();
    if (n == 0) return;

    std::sort(hits.begin(), hits.end(), [](const RawPixHit& a, const RawPixHit& b) {
        if (a.layer != b.layer) return a.layer < b.layer;
        if (a.row != b.row) return a.row < b.row;
        return a.col < b.col;
    });

    // Deduplicate identical (layer, row, col) pixels (sum edep, keep dominant truth)
    size_t m = 0;
    for (size_t k = 0; k < n; ++k) {
        if (m > 0 && hits[m - 1].layer == hits[k].layer &&
            hits[m - 1].row == hits[k].row && hits[m - 1].col == hits[k].col) {
            if (hits[k].edep_mev > hits[m - 1].edep_mev) {
                hits[m - 1].origin = hits[k].origin;
                hits[m - 1].tid = hits[k].tid;
                hits[m - 1].parent_tid = hits[k].parent_tid;
                hits[m - 1].pdg = hits[k].pdg;
            }
            hits[m - 1].edep_mev += hits[k].edep_mev;
        } else {
            hits[m++] = hits[k];
        }
    }
    hits.resize(m);

    std::vector<uint32_t> parent(m);
    for (uint32_t i = 0; i < m; ++i) parent[i] = i;

    auto find_root = [&](uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](uint32_t a, uint32_t b) {
        a = find_root(a);
        b = find_root(b);
        if (a != b) parent[b] = a;
    };

    size_t i = 0;
    while (i < m) {
        const uint8_t lay = hits[i].layer;
        size_t j = i;
        while (j < m && hits[j].layer == lay) ++j;

        size_t prev_row_start = i, prev_row_end = i;
        size_t cur = i;
        while (cur < j) {
            const uint16_t r = hits[cur].row;
            size_t row_end = cur + 1;
            while (row_end < j && hits[row_end].row == r) ++row_end;

            for (size_t k = cur + 1; k < row_end; ++k) {
                if (hits[k].col <= hits[k - 1].col + 1) {
                    unite(static_cast<uint32_t>(k - 1), static_cast<uint32_t>(k));
                }
            }
            if (prev_row_end > prev_row_start && hits[prev_row_start].row + 1 == r) {
                size_t p = prev_row_start;
                for (size_t k = cur; k < row_end; ++k) {
                    const int c = static_cast<int>(hits[k].col);
                    while (p < prev_row_end && static_cast<int>(hits[p].col) < c - 1) ++p;
                    for (size_t q = p; q < prev_row_end && static_cast<int>(hits[q].col) <= c + 1; ++q) {
                        unite(static_cast<uint32_t>(q), static_cast<uint32_t>(k));
                    }
                }
            }
            prev_row_start = cur;
            prev_row_end = row_end;
            cur = row_end;
        }
        i = j;
    }

    struct Accum {
        uint8_t plane = 0;
        double sum_w = 0.0;
        double sum_row = 0.0;
        double sum_col = 0.0;
        double sum_edep = 0.0;
        float max_edep = -1.0f;
        uint16_t peak_col = 0;
        uint16_t peak_row = 0;
        uint16_t min_col = 65535;
        uint16_t max_col = 0;
        uint16_t min_row = 65535;
        uint16_t max_row = 0;
        uint32_t count = 0;
        uint8_t best_origin = 4;
        int32_t best_tid = 0;
        int32_t best_parent_tid = -1;
        int32_t best_pdg = 0;
        int32_t head_member = -1;
    };
    std::vector<int32_t> root_to_cid(m, -1);
    std::vector<int32_t> next_member;
    if (compute_r3_morph) next_member.assign(m, -1);
    std::vector<Accum> accs;
    accs.reserve(m);

    for (uint32_t k = 0; k < m; ++k) {
        uint32_t rt = find_root(k);
        int32_t cid = root_to_cid[rt];
        if (cid < 0) {
            cid = static_cast<int32_t>(accs.size());
            root_to_cid[rt] = cid;
            Accum a;
            a.plane = hits[k].layer;
            accs.push_back(a);
        }
        Accum& a = accs[cid];
        const double w = std::max(1e-9, static_cast<double>(hits[k].edep_mev));
        a.sum_w += w;
        a.sum_row += w * static_cast<double>(hits[k].row);
        a.sum_col += w * static_cast<double>(hits[k].col);
        a.sum_edep += static_cast<double>(hits[k].edep_mev);
        a.count += 1;
        if (hits[k].col < a.min_col) a.min_col = hits[k].col;
        if (hits[k].col > a.max_col) a.max_col = hits[k].col;
        if (hits[k].row < a.min_row) a.min_row = hits[k].row;
        if (hits[k].row > a.max_row) a.max_row = hits[k].row;
        if (hits[k].edep_mev > a.max_edep) {
            a.max_edep = hits[k].edep_mev;
            a.peak_col = hits[k].col;
            a.peak_row = hits[k].row;
            a.best_origin = hits[k].origin;
            a.best_tid = hits[k].tid;
            a.best_parent_tid = hits[k].parent_tid;
            a.best_pdg = hits[k].pdg;
        }
        if (compute_r3_morph) {
            next_member[k] = a.head_member;
            a.head_member = static_cast<int32_t>(k);
        }
    }

    out_clusters.reserve(accs.size());
    std::vector<uint32_t> members;
    for (const auto& a : accs) {
        double r_m = a.sum_row / a.sum_w;
        double c_m = a.sum_col / a.sum_w;
        PixCluster cl{};
        cl.plane = a.plane;
        cl.row_q = static_cast<uint16_t>(std::clamp(std::llround(r_m * 4.0), 0LL, 65535LL));
        cl.col_q = static_cast<uint16_t>(std::clamp(std::llround(c_m * 4.0), 0LL, 65535LL));
        cl.n_pix = static_cast<uint8_t>(std::min<uint32_t>(a.count, 255U));
        cl.x_mm = static_cast<float>(g.px_min + (c_m + 0.5) * g.dx_mm);
        cl.y_mm = static_cast<float>(g.py_min + (r_m + 0.5) * g.dy_mm);
        cl.z_mm = static_cast<float>(g.pixel_z_mm[a.plane]);
        cl.edep_mip = static_cast<float>((a.sum_edep * 1000.0) / PIXEL_MIP_MEDIAN_KEV);
        cl.origin = a.best_origin;
        cl.dom_tid = a.best_tid;
        cl.parent_tid = a.best_parent_tid;
        cl.dom_pdg = a.best_pdg;
        cl.peak_col = a.peak_col;
        cl.peak_row = a.peak_row;

        if (compute_r3_morph) {
            const uint32_t dc_b = static_cast<uint32_t>(a.max_col - a.min_col) + 1U;
            const uint32_t dr_b = static_cast<uint32_t>(a.max_row - a.min_row) + 1U;
            cl.dc_box = static_cast<uint8_t>(std::min<uint32_t>(dc_b, 255U));
            cl.dr_box = static_cast<uint8_t>(std::min<uint32_t>(dr_b, 255U));
            const double emax_frac = (a.sum_edep > 1e-12)
                ? std::clamp(static_cast<double>(a.max_edep) / a.sum_edep, 0.0, 1.0)
                : 1.0;
            cl.emax_q = static_cast<uint8_t>(std::llround(emax_frac * 255.0));

            uint32_t n_peaks = 1U;
            double sig_c = 0.0, sig_r = 0.0, rho_cr = 0.0;
            const uint8_t npix_5b = static_cast<uint8_t>(std::min<uint32_t>(a.count, 31U));

            if (a.count >= 2) {
                members.clear();
                for (int32_t idx = a.head_member; idx >= 0; idx = next_member[static_cast<size_t>(idx)]) {
                    members.push_back(static_cast<uint32_t>(idx));
                }
                double var_c = 0.0, var_r = 0.0, cov_cr = 0.0;
                for (uint32_t idx : members) {
                    const double w = std::max(1e-9, static_cast<double>(hits[idx].edep_mev));
                    const double dc = static_cast<double>(hits[idx].col) - c_m;
                    const double dr = static_cast<double>(hits[idx].row) - r_m;
                    var_c += w * dc * dc;
                    var_r += w * dr * dr;
                    cov_cr += w * dc * dr;
                }
                var_c /= a.sum_w;
                var_r /= a.sum_w;
                cov_cr /= a.sum_w;
                sig_c = std::sqrt(std::max(0.0, var_c));
                sig_r = std::sqrt(std::max(0.0, var_r));
                if (sig_c > 1e-6 && sig_r > 1e-6) {
                    rho_cr = std::clamp(cov_cr / (sig_c * sig_r), -1.0, 1.0);
                }

                // Exact 8-neighbor local peak count within cluster (deterministic tie-break)
                n_peaks = 0U;
                const size_t nm = members.size();
                if (nm <= 64) {
                    for (size_t u = 0; u < nm; ++u) {
                        const auto& hu = hits[members[u]];
                        bool is_pk = true;
                        for (size_t v = 0; v < nm; ++v) {
                            if (u == v) continue;
                            const auto& hv = hits[members[v]];
                            const int dcv = std::abs(static_cast<int>(hv.col) - static_cast<int>(hu.col));
                            const int drv = std::abs(static_cast<int>(hv.row) - static_cast<int>(hu.row));
                            if (dcv <= 1 && drv <= 1) {
                                if (hv.edep_mev > hu.edep_mev ||
                                    (hv.edep_mev == hu.edep_mev &&
                                     (hv.row < hu.row || (hv.row == hu.row && hv.col < hu.col)))) {
                                    is_pk = false;
                                    break;
                                }
                            }
                        }
                        if (is_pk) ++n_peaks;
                    }
                } else {
                    n_peaks = 7U;
                }
                if (n_peaks == 0U) n_peaks = 1U;

                // Emit exactly min(count, 31) highest-edep subpixels matching 5-bit n_pix field so
                // batch-local cumsum(where(n_pix>=2, n_pix, 0)) equals ev_raw_ptr with 0 desync.
                // Note: for rare >31-px showers, sum(subpix q_mip) <= cl.edep_mip (full cluster sum).
                if (out_r3_subpix != nullptr) {
                    if (members.size() > 31) {
                        std::nth_element(
                            members.begin(),
                            members.begin() + 31,
                            members.end(),
                            [&](uint32_t u, uint32_t v) { return hits[u].edep_mev > hits[v].edep_mev; }
                        );
                        members.resize(31);
                    }
                    cl.subpix_offset = static_cast<uint32_t>(out_r3_subpix->size());
                    cl.subpix_count = static_cast<uint8_t>(members.size());
                    for (uint32_t idx : members) {
                        const int dcol_i = static_cast<int>(hits[idx].col) - static_cast<int>(a.peak_col);
                        const int drow_i = static_cast<int>(hits[idx].row) - static_cast<int>(a.peak_row);
                        const float q_mip = static_cast<float>((static_cast<double>(hits[idx].edep_mev) * 1000.0) / PIXEL_MIP_MEDIAN_KEV);
                        out_r3_subpix->push_back({
                            static_cast<int8_t>(std::clamp(dcol_i, -127, 127)),
                            static_cast<int8_t>(std::clamp(drow_i, -127, 127)),
                            float32_to_fp16(std::max(0.0f, q_mip))
                        });
                    }
                }
            }
            cl.sig_c_q = static_cast<uint8_t>(std::llround(std::clamp(sig_c / 8.0, 0.0, 1.0) * 255.0));
            cl.sig_r_q = static_cast<uint8_t>(std::llround(std::clamp(sig_r / 8.0, 0.0, 1.0) * 255.0));
            // Exact zero-centered quantization: rho_cr=0.0 -> 127, [-1,+1] -> [0,254] => (q-127)/127 == 0.0 exact!
            cl.sig_cr_q = static_cast<uint8_t>(std::clamp<long long>(std::llround(std::clamp(rho_cr, -1.0, 1.0) * 127.0 + 127.0), 0LL, 254LL));
            const uint8_t npeaks_3b = static_cast<uint8_t>(std::min<uint32_t>(n_peaks, 7U));
            cl.n_pix_peaks = static_cast<uint8_t>((npix_5b & 0x1FU) | ((npeaks_3b & 0x07U) << 5));
        }
        out_clusters.push_back(cl);
    }
}

// ---------------------------------------------------------------------------
// Exact Causal Front30 Silicon Coincidence (synced 100% with observable_router.py)
// ---------------------------------------------------------------------------
inline void count_causal_front_si_coincidences_c(
    const std::vector<PixCluster>& clusters,
    bool use_x_match,
    double x_match_center_mm,
    int16_t& out_n_coinc_planes,
    int16_t& out_n_coinc_pairs,
    int16_t& out_n_unique_coinc_hits,
    int16_t& out_first_coinc_plane,
    double& out_coinc_med_y,
    int16_t& out_first_si_plane,
    std::array<int, N_TARGET_PLANES>& out_sig_counts_per_plane,
    int8_t& out_legacy_domain_id
) {
    out_sig_counts_per_plane.fill(0);
    std::array<std::vector<std::pair<float, float>>, 6> front_pts;
    int16_t first_sig_pl = 15;
    int tgt_total = 0;
    int tgt_plane_mask = 0;

    for (const auto& cl : clusters) {
        if (cl.plane < N_TARGET_PLANES) {
            ++tgt_total;
            tgt_plane_mask |= (1 << cl.plane);
            if (cl.edep_mip >= static_cast<float>(FRONT30_MIN_EDEP_MIP)) {
                out_sig_counts_per_plane[cl.plane] += 1;
                if (cl.plane < first_sig_pl) first_sig_pl = static_cast<int16_t>(cl.plane);
                if (cl.plane <= 5) {
                    if (!use_x_match || std::abs(static_cast<double>(cl.x_mm) - x_match_center_mm) <= FRONT30_SCINT_X_MATCH_MM) {
                        front_pts[cl.plane].emplace_back(cl.x_mm, cl.y_mm);
                    }
                }
            }
        }
    }
    out_first_si_plane = first_sig_pl;

    // Legacy D1/D2/D3 domain ID for E5-A comparison
    if (tgt_total == 0) {
        out_legacy_domain_id = 3;
    } else {
        int n_pl_u = 0;
        for (int p = 0; p < N_TARGET_PLANES; ++p) {
            if (tgt_plane_mask & (1 << p)) ++n_pl_u;
        }
        out_legacy_domain_id = (n_pl_u >= 4 && tgt_total >= 10) ? 1 : 2;
    }

    auto exact_median = [](std::vector<float>& v) -> float {
        const size_t n = v.size();
        const size_t mid = n / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        float hi = v[mid];
        if (n % 2 == 1) return hi;
        float lo = *std::max_element(v.begin(), v.begin() + mid);
        return 0.5f * (lo + hi);
    };

    // Cap per-plane points to 256 closest to median (exact match to observable_router.py)
    int n_active_front = 0;
    for (int p = 0; p < 6; ++p) {
        auto& pts = front_pts[p];
        if (!pts.empty()) ++n_active_front;
        if (pts.size() > 256) {
            std::vector<float> xs(pts.size()), ys(pts.size());
            for (size_t k = 0; k < pts.size(); ++k) { xs[k] = pts[k].first; ys[k] = pts[k].second; }
            float mx = exact_median(xs), my = exact_median(ys);
            std::nth_element(
                pts.begin(), pts.begin() + 256, pts.end(),
                [mx, my](const std::pair<float, float>& a, const std::pair<float, float>& b) {
                    float da = (a.first - mx) * (a.first - mx) + (a.second - my) * (a.second - my);
                    float db = (b.first - mx) * (b.first - mx) + (b.second - my) * (b.second - my);
                    return da < db;
                }
            );
            pts.resize(256);
        }
    }

    if (n_active_front < 2) {
        out_n_coinc_planes = 0;
        out_n_coinc_pairs = 0;
        out_n_unique_coinc_hits = 0;
        out_first_coinc_plane = -1;
        out_coinc_med_y = std::numeric_limits<double>::quiet_NaN();
        return;
    }

    int coinc_mask = 0;
    int32_t n_pairs = 0;
    std::array<std::vector<uint8_t>, 6> hit_seen;
    for (int p = 0; p < 6; ++p) hit_seen[p].assign(front_pts[p].size(), 0);
    std::vector<float> coinc_ys;

    for (int p1 = 0; p1 < 5; ++p1) {
        const auto& pts1 = front_pts[p1];
        if (pts1.empty()) continue;
        for (int dp = 1; dp <= 2; ++dp) {
            int p2 = p1 + dp;
            if (p2 > 5) continue;
            const auto& pts2 = front_pts[p2];
            if (pts2.empty()) continue;
            const float r2_max = static_cast<float>((FRONT30_CONE_MM_PER_BLOCK * dp) * (FRONT30_CONE_MM_PER_BLOCK * dp));
            int matches = 0;
            for (size_t i1 = 0; i1 < pts1.size(); ++i1) {
                for (size_t i2 = 0; i2 < pts2.size(); ++i2) {
                    float dx = pts1[i1].first - pts2[i2].first;
                    float dy = pts1[i1].second - pts2[i2].second;
                    if (dx * dx + dy * dy <= r2_max) {
                        ++matches;
                        if (!hit_seen[p1][i1]) {
                            hit_seen[p1][i1] = 1;
                            coinc_ys.push_back(pts1[i1].second);
                        }
                        if (!hit_seen[p2][i2]) {
                            hit_seen[p2][i2] = 1;
                            coinc_ys.push_back(pts2[i2].second);
                        }
                    }
                }
            }
            if (matches > 0) {
                coinc_mask |= (1 << p1);
                coinc_mask |= (1 << p2);
                n_pairs += matches;
            }
        }
    }

    int16_t n_pl = 0, first_c = -1;
    for (int p = 0; p < 6; ++p) {
        if (coinc_mask & (1 << p)) {
            if (first_c < 0) first_c = static_cast<int16_t>(p);
            ++n_pl;
        }
    }
    out_n_coinc_planes = n_pl;
    out_n_coinc_pairs = static_cast<int16_t>(std::min<int32_t>(n_pairs, 32767));
    out_n_unique_coinc_hits = static_cast<int16_t>(std::min<size_t>(coinc_ys.size(), 32767U));
    out_first_coinc_plane = first_c;
    if (!coinc_ys.empty()) {
        out_coinc_med_y = static_cast<double>(exact_median(coinc_ys));
    } else {
        out_coinc_med_y = std::numeric_limits<double>::quiet_NaN();
    }
}

// ---------------------------------------------------------------------------
// Truth Kinematics Helpers (synced with truth_kinematics.py)
// ---------------------------------------------------------------------------
struct PrimParticle {
    int32_t pdg;
    double px, py, pz, e;
};
struct DecayParticle {
    int32_t pdg;
    int32_t parent_pdg;
    double prod_x, prod_y, prod_z;
    double decay_x, decay_y, decay_z;
    double px, py, pz;
};

inline bool is_neutrino_pdg(int32_t pdg) {
    int a = std::abs(pdg);
    return a == 12 || a == 14 || a == 16;
}

inline bool is_charm_hadron_pdg(int32_t pdg) {
    int a = std::abs(pdg);
    switch (a) {
        case 411: case 421: case 431:
        case 4122: case 4132: case 4232: case 4332:
        case 441: case 443:
            return true;
        default:
            return false;
    }
}

inline int8_t true_geometric_region(const Gen5GeomC& g, double x, double y, double z) {
    bool in_si = (x >= g.px_min && x <= g.px_max && y >= g.py_min && y <= g.py_max);
    if (!in_si) return 3; // OuterW_NoSiXY
    if (z >= g.front30_z_lo && z <= g.front30_z_hi) return 0; // Front30
    for (int k = 0; k < 6; ++k) {
        if (z >= g.interm_z_lo[k] && z <= g.interm_z_hi[k]) return 1; // Interm150_PPBlk
    }
    return 2; // Fortune_ScintOnly
}

inline uint8_t compute_sig44_label(const Gen5EventRow& row, int32_t fsl_pdg) {
    // 44 fine-grained neutrino-interaction & heavy-flavour decay topology classes (0..43)
    const int l4 = static_cast<int>(row.label_4);
    const bool has_ch = (row.charm_flag != 0);
    const bool has_sl = (row.has_semilep_charm_nu != 0);
    const int n_pi0 = static_cast<int>(row.true_n_pi0);
    const float e_nu = std::max(row.init_e_gev, 1e-3f);
    const float y_bj = std::clamp(row.true_e_had_gev / e_nu, 0.0f, 1.0f);
    if (l4 == 0) {
        // nue_CC: 0..9
        if (has_ch) {
            if (has_sl) return 9;
            return (row.charm_decay_L3d_mm >= 1.5f) ? 8 : 7;
        }
        if (n_pi0 == 0) return (y_bj < 0.35f) ? 0 : 1;
        if (n_pi0 == 1) return (y_bj < 0.35f) ? 2 : 3;
        return (y_bj < 0.35f) ? 4 : ((e_nu > 400.0f) ? 6 : 5);
    }
    if (l4 == 1) {
        // numu_CC: 10..21 (split mu- vs mu+, charm, y, n_pi0)
        const bool is_mup = (fsl_pdg == -13);
        if (has_ch) {
            if (has_sl) return is_mup ? 21 : 20;
            return is_mup ? 19 : 18;
        }
        const int base = is_mup ? 14 : 10;
        if (n_pi0 == 0) return static_cast<uint8_t>(base + ((y_bj < 0.35f) ? 0 : 1));
        return static_cast<uint8_t>(base + ((y_bj < 0.35f) ? 2 : 3));
    }
    if (l4 == 2) {
        // nutau_CC: 22..35 (split tau_e, tau_mu, tau_had x L3d x pi0 x charm)
        if (has_ch) return 35;
        const int tb = static_cast<int>(row.tau_branch);
        const float l3d = row.tau_decay_L3d_mm;
        const int lbin = (l3d < 1.0f) ? 0 : ((l3d < 5.0f) ? 1 : 2);
        if (tb == 0) return static_cast<uint8_t>(22 + lbin); // 22..24 tau->e
        if (tb == 1) return static_cast<uint8_t>(25 + lbin); // 25..27 tau->mu
        // tau->had: 28..34
        if (n_pi0 == 0) return static_cast<uint8_t>(28 + lbin); // 28..30
        if (n_pi0 == 1) return static_cast<uint8_t>(31 + std::min(lbin, 1)); // 31..32
        return (lbin >= 1) ? 34 : 33;
    }
    // NC: 36..43 (class 43 strictly reserved for NC + charm; non-W184 n_pi0>=1 folded into 42)
    if (has_ch) return 43;
    if (row.is_w184 != 0) {
        if (n_pi0 == 0) return (e_nu > 300.0f) ? 37 : 36;
        return (n_pi0 >= 2) ? 39 : 38;
    }
    if (n_pi0 == 0) return (e_nu > 300.0f) ? 41 : 40;
    return 42;
}

// ---------------------------------------------------------------------------
// Core Single-Chunk RDataFrame Extractor
// ---------------------------------------------------------------------------
inline std::unique_ptr<Gen5ChunkResult> extract_single_chunk_rdf(
    const std::string& root_path,
    const Gen5GeomC& geom,
    bool extract_truth,
    bool store_csr,
    bool store_csr_truth,
    bool allow_holdout,
    const std::vector<int32_t>* selected_evt_ids,
    bool input_already_saturated = false,
    bool input_already_has_enc = false,
    float sim_diffusion_um = 0.0f,
    bool export_r3_uncapped = false,
    bool apply_spec_dedup_0p1mm = false,
    bool r3_dark_safe_filter = false,
    bool gen6_mode = false
) {
    auto res = std::make_unique<Gen5ChunkResult>();
    int32_t run_id = 0, chunk_id = 0;
    if (!check_unsealed_root_path(root_path, allow_holdout, run_id, chunk_id, res->error_msg, gen6_mode)) {
        res->status = -999;
        return res;
    }
    const int8_t r_mod20 = static_cast<int8_t>(chunk_id % 20);
    // Physical double-lock: r == 14 (pure_ssl) NEVER reads truth branches!
    if (r_mod20 == 14) {
        extract_truth = false;
        store_csr_truth = false;
    }

    std::vector<uint8_t> keep_evt_mask;
    int32_t max_sel_evt = -1;
    if (selected_evt_ids != nullptr && !selected_evt_ids->empty()) {
        for (int32_t e : *selected_evt_ids) {
            if (e > max_sel_evt) max_sel_evt = e;
        }
        keep_evt_mask.assign(static_cast<size_t>(max_sel_evt + 1), 0);
        for (int32_t e : *selected_evt_ids) {
            if (e >= 0) keep_evt_mask[static_cast<size_t>(e)] = 1;
        }
    }

    try {
        // Verify file opens cleanly before constructing RDataFrames
        {
            std::unique_ptr<TFile> tf(TFile::Open(root_path.c_str(), "READ"));
            if (!tf || tf->IsZombie()) {
                res->status = -3;
                res->error_msg = "Failed to open ROOT file: " + root_path;
                return res;
            }
        }

        // 1. PixelHits via thread-safe RDataFrame::Take (indexed by event_id for MT order safety!)
        ROOT::RDataFrame df_pix("Hits/pixelHits", root_path);
        auto t_pix_eid = df_pix.Take<uint32_t>("event_id");
        auto t_pix_row = df_pix.Take<ROOT::VecOps::RVec<uint32_t>>("rowID");
        auto t_pix_col = df_pix.Take<ROOT::VecOps::RVec<uint32_t>>("colID");
        auto t_pix_lay = df_pix.Take<ROOT::VecOps::RVec<uint32_t>>("layerID");
        auto t_pix_edep = df_pix.Take<ROOT::VecOps::RVec<float>>("edep");

        const bool want_pix_truth = (extract_truth && (store_csr || export_r3_uncapped) && store_csr_truth);
        ROOT::RDF::RResultPtr<std::vector<ROOT::VecOps::RVec<uint32_t>>> t_pix_tid;
        ROOT::RDF::RResultPtr<std::vector<ROOT::VecOps::RVec<uint32_t>>> t_pix_ptid;
        ROOT::RDF::RResultPtr<std::vector<ROOT::VecOps::RVec<int32_t>>> t_pix_pdg;
        ROOT::RDF::RResultPtr<std::vector<ROOT::VecOps::RVec<bool>>> t_pix_ft, t_pix_fc, t_pix_fe;
        if (want_pix_truth) {
            t_pix_tid = df_pix.Take<ROOT::VecOps::RVec<uint32_t>>("trackID");
            t_pix_ptid = df_pix.Take<ROOT::VecOps::RVec<uint32_t>>("parentID");
            t_pix_pdg = df_pix.Take<ROOT::VecOps::RVec<int32_t>>("pdg");
            t_pix_ft = df_pix.Take<ROOT::VecOps::RVec<bool>>("fromTau");
            t_pix_fc = df_pix.Take<ROOT::VecOps::RVec<bool>>("fromCharmedHadron");
            t_pix_fe = df_pix.Take<ROOT::VecOps::RVec<bool>>("fromPrimaryEMShower");
        }
        const auto& v_pix_eid = *t_pix_eid;
        const auto& v_pix_row = *t_pix_row;
        const auto& v_pix_col = *t_pix_col;
        const auto& v_pix_lay = *t_pix_lay;
        const auto& v_pix_edep = *t_pix_edep;

        const size_t n_ev = v_pix_eid.size();
        if (n_ev == 0) {
            res->status = 0;
            res->pix_indptr.push_back(0);
            res->bar_indptr.push_back(0);
            res->spec_indptr.push_back(0);
            if (export_r3_uncapped) {
                res->r3_ev_cl_ptr.push_back(0);
                res->r3_ev_raw_ptr.push_back(0);
            }
            return res;
        }

        // Build deterministic sorted ROOT event_id list & O(1) lookup maps (handles arbitrary MT slot order & large chunk offsets!)
        std::vector<uint32_t> sorted_eids = v_pix_eid;
        std::sort(sorted_eids.begin(), sorted_eids.end());
        std::unordered_map<uint32_t, int32_t> eid_to_pix;
        eid_to_pix.reserve(n_ev * 2);
        for (size_t i = 0; i < n_ev; ++i) {
            eid_to_pix[v_pix_eid[i]] = static_cast<int32_t>(i);
        }

        // 2. ScintHits via thread-safe RDataFrame::Take (NEVER reads `edep` unless extract_truth!)
        ROOT::RDataFrame df_sc("Hits/scintHits", root_path);
        auto t_sc_eid = df_sc.Take<uint32_t>("event_id");
        auto t_sc_pan = df_sc.Take<ROOT::VecOps::RVec<int32_t>>("panelID");
        auto t_sc_ish = df_sc.Take<ROOT::VecOps::RVec<int32_t>>("isHorizontal");
        auto t_sc_row = df_sc.Take<ROOT::VecOps::RVec<int32_t>>("rowID");
        auto t_sc_col = df_sc.Take<ROOT::VecOps::RVec<int32_t>>("colID");
        auto t_sc_npe = df_sc.Take<ROOT::VecOps::RVec<int32_t>>("nPE");
        auto t_sc_ht = df_sc.Take<ROOT::VecOps::RVec<float>>("hitTime");
        ROOT::RDF::RResultPtr<std::vector<ROOT::VecOps::RVec<float>>> t_sc_edep;
        if (extract_truth) {
            t_sc_edep = df_sc.Take<ROOT::VecOps::RVec<float>>("edep");
        }
        const auto& v_sc_eid = *t_sc_eid;
        const auto& v_sc_pan = *t_sc_pan;
        const auto& v_sc_ish = *t_sc_ish;
        const auto& v_sc_row = *t_sc_row;
        const auto& v_sc_col = *t_sc_col;
        const auto& v_sc_npe = *t_sc_npe;
        const auto& v_sc_ht = *t_sc_ht;
        std::unordered_map<uint32_t, int32_t> eid_to_sc;
        eid_to_sc.reserve(v_sc_eid.size() * 2);
        for (size_t i = 0; i < v_sc_eid.size(); ++i) {
            eid_to_sc[v_sc_eid[i]] = static_cast<int32_t>(i);
        }

        // 3. FaserHits via thread-safe RDataFrame::Take (STRICTLY event_id, trackerID, x, y, z ONLY!)
        ROOT::RDataFrame df_fh("Hits/faserHits", root_path);
        auto t_fh_eid = df_fh.Take<uint32_t>("event_id");
        auto t_fh_tid = df_fh.Take<ROOT::VecOps::RVec<int32_t>>("trackerID");
        auto t_fh_x = df_fh.Take<ROOT::VecOps::RVec<float>>("x");
        auto t_fh_y = df_fh.Take<ROOT::VecOps::RVec<float>>("y");
        auto t_fh_z = df_fh.Take<ROOT::VecOps::RVec<float>>("z");
        const auto& v_fh_eid = *t_fh_eid;
        const auto& v_fh_tid = *t_fh_tid;
        const auto& v_fh_x = *t_fh_x;
        const auto& v_fh_y = *t_fh_y;
        const auto& v_fh_z = *t_fh_z;
        std::unordered_map<uint32_t, int32_t> eid_to_fh;
        eid_to_fh.reserve(v_fh_eid.size() * 2);
        for (size_t i = 0; i < v_fh_eid.size(); ++i) {
            eid_to_fh[v_fh_eid[i]] = static_cast<int32_t>(i);
        }

        // 4. Optional Truth Trees via thread-safe RDataFrame::Take (NEVER read when extract_truth == false!)
        struct EvTruthRaw {
            int32_t evtID = 0;
            int32_t fslPDG = 0;
            int32_t tgtZ = 74;
            double initE = 0, initX = 0, initY = 0, initZ = 0, initPx = 0, initPy = 0, initPz = 0;
        };
        std::vector<EvTruthRaw> ev_truth;
        std::unordered_map<uint32_t, int32_t> eid_to_ev;
        std::unordered_map<int32_t, std::vector<PrimParticle>> prim_map;
        std::unordered_map<int32_t, std::vector<DecayParticle>> tau_map;
        std::unordered_map<int32_t, std::vector<DecayParticle>> charm_map;

        if (extract_truth) {
            {
                ROOT::RDataFrame df_ev("event", root_path);
                auto te_eid = df_ev.Take<int32_t>("evtID");
                auto te_fsl = df_ev.Take<int32_t>("fslPDG");
                auto te_tz = df_ev.Take<int32_t>("tgtZ");
                auto te_e = df_ev.Take<double>("initE");
                auto te_x = df_ev.Take<double>("initX");
                auto te_y = df_ev.Take<double>("initY");
                auto te_z = df_ev.Take<double>("initZ");
                auto te_px = df_ev.Take<double>("initPx");
                auto te_py = df_ev.Take<double>("initPy");
                auto te_pz = df_ev.Take<double>("initPz");
                const size_t ne = te_eid->size();
                ev_truth.resize(ne);
                eid_to_ev.reserve(ne * 2);
                for (size_t i = 0; i < ne; ++i) {
                    ev_truth[i] = {
                        (*te_eid)[i], (*te_fsl)[i], (*te_tz)[i],
                        (*te_e)[i], (*te_x)[i], (*te_y)[i], (*te_z)[i],
                        (*te_px)[i], (*te_py)[i], (*te_pz)[i]
                    };
                    if ((*te_eid)[i] >= 0) {
                        eid_to_ev[static_cast<uint32_t>((*te_eid)[i])] = static_cast<int32_t>(i);
                    }
                }
            }
            {
                ROOT::RDataFrame df_pr("primaries", root_path);
                auto tp_eid = df_pr.Take<int32_t>("evtID");
                auto tp_pdg = df_pr.Take<int32_t>("PDG");
                auto tp_px = df_pr.Take<float>("Px");
                auto tp_py = df_pr.Take<float>("Py");
                auto tp_pz = df_pr.Take<float>("Pz");
                auto tp_e = df_pr.Take<float>("E");
                const size_t np = tp_eid->size();
                prim_map.reserve(n_ev);
                for (size_t i = 0; i < np; ++i) {
                    prim_map[(*tp_eid)[i]].push_back(
                        {(*tp_pdg)[i], (*tp_px)[i] * 1e-3, (*tp_py)[i] * 1e-3, (*tp_pz)[i] * 1e-3, (*tp_e)[i] * 1e-3}
                    );
                }
            }
            {
                std::unique_ptr<TFile> tf(TFile::Open(root_path.c_str(), "READ"));
                if (tf && !tf->IsZombie()) {
                    TTree* tt = dynamic_cast<TTree*>(tf->Get("tau"));
                    if (tt && tt->GetEntries() > 0) {
                        ROOT::RDataFrame df_tau(*tt);
                        auto t_eid = df_tau.Take<uint32_t>("evtID");
                        auto t_pdg = df_tau.Take<int32_t>("PDG");
                        auto t_ppdg = df_tau.Take<int32_t>("ParentPDG");
                        auto t_prx = df_tau.Take<double>("ProdX");
                        auto t_pry = df_tau.Take<double>("ProdY");
                        auto t_prz = df_tau.Take<double>("ProdZ");
                        auto t_dcx = df_tau.Take<double>("DecayX");
                        auto t_dcy = df_tau.Take<double>("DecayY");
                        auto t_dcz = df_tau.Take<double>("DecayZ");
                        auto t_px = df_tau.Take<double>("Px");
                        auto t_py = df_tau.Take<double>("Py");
                        auto t_pz = df_tau.Take<double>("Pz");
                        for (size_t i = 0; i < t_eid->size(); ++i) {
                            tau_map[static_cast<int32_t>((*t_eid)[i])].push_back(
                                {(*t_pdg)[i], (*t_ppdg)[i],
                                 (*t_prx)[i], (*t_pry)[i], (*t_prz)[i],
                                 (*t_dcx)[i], (*t_dcy)[i], (*t_dcz)[i],
                                 (*t_px)[i] * 1e-3, (*t_py)[i] * 1e-3, (*t_pz)[i] * 1e-3}
                            );
                        }
                    }
                    TTree* tc = dynamic_cast<TTree*>(tf->Get("charm"));
                    if (tc && tc->GetEntries() > 0) {
                        ROOT::RDataFrame df_ch(*tc);
                        auto c_eid = df_ch.Take<uint32_t>("evtID");
                        auto c_pdg = df_ch.Take<int32_t>("PDG");
                        auto c_ppdg = df_ch.Take<int32_t>("ParentPDG");
                        auto c_prx = df_ch.Take<double>("ProdX");
                        auto c_pry = df_ch.Take<double>("ProdY");
                        auto c_prz = df_ch.Take<double>("ProdZ");
                        auto c_dcx = df_ch.Take<double>("DecayX");
                        auto c_dcy = df_ch.Take<double>("DecayY");
                        auto c_dcz = df_ch.Take<double>("DecayZ");
                        auto c_px = df_ch.Take<double>("Px");
                        auto c_py = df_ch.Take<double>("Py");
                        auto c_pz = df_ch.Take<double>("Pz");
                        for (size_t i = 0; i < c_eid->size(); ++i) {
                            charm_map[static_cast<int32_t>((*c_eid)[i])].push_back(
                                {(*c_pdg)[i], (*c_ppdg)[i],
                                 (*c_prx)[i], (*c_pry)[i], (*c_prz)[i],
                                 (*c_dcx)[i], (*c_dcy)[i], (*c_dcz)[i],
                                 (*c_px)[i] * 1e-3, (*c_py)[i] * 1e-3, (*c_pz)[i] * 1e-3}
                            );
                        }
                    }
                }
            }
        }

        const size_t est_ev = (selected_evt_ids != nullptr) ? selected_evt_ids->size() : n_ev;
        res->events.reserve(est_ev);
        res->pix_indptr.reserve(est_ev + 1);
        res->bar_indptr.reserve(est_ev + 1);
        res->spec_indptr.reserve(est_ev + 1);
        res->pix_indptr.push_back(0);
        res->bar_indptr.push_back(0);
        res->spec_indptr.push_back(0);
        res->ev_sim_diffusion_um.reserve(est_ev);
        res->ev_mc_provenance_id.reserve(est_ev);
        if (extract_truth) {
            res->sig44_label.reserve(est_ev);
        }
        if (export_r3_uncapped) {
            res->r3_ev_cl_ptr.reserve(est_ev + 1);
            res->r3_ev_raw_ptr.reserve(est_ev + 1);
            res->r3_ev_cl_ptr.push_back(0);
            res->r3_ev_raw_ptr.push_back(0);
        }
        const uint8_t prov_id = (input_already_saturated || input_already_has_enc || sim_diffusion_um > 0.0f) ? 1 : 0;

        const int8_t label_4_run = (run_id == 10085) ? 0 : (run_id == 10086) ? 1 : (run_id == 10087) ? 2 : 3;

        std::vector<RawPixHit> raw_pix;
        std::vector<PixCluster> clusters;
        std::vector<R3SubPix4B> ev_r3_subpix;
        std::array<double, N_STATIONS * 2 * N_BARS> bar_npe_raw;
        std::array<double, N_STATIONS * 2 * N_BARS> bar_tmin;
        std::array<double, N_STATIONS * 2 * N_BARS> bar_edep_sum;
        std::array<uint16_t, N_STATIONS * 2 * N_BARS> bar_pe_grid;
        std::vector<int32_t> active_bar_keys;

        auto lookup_idx = [](const std::unordered_map<uint32_t, int32_t>& mp, uint32_t key) -> int32_t {
            auto it = mp.find(key);
            return (it == mp.end()) ? -1 : it->second;
        };

        for (size_t ord = 0; ord < n_ev; ++ord) {
            const uint32_t u_eid = sorted_eids[ord];
            const int32_t local_eid = static_cast<int32_t>(ord);
            if (!keep_evt_mask.empty()) {
                if (local_eid > max_sel_evt || keep_evt_mask[static_cast<size_t>(local_eid)] == 0) continue;
            }
            const int32_t p_idx = lookup_idx(eid_to_pix, u_eid);
            const int32_t s_idx = lookup_idx(eid_to_sc, u_eid);
            const int32_t f_idx = lookup_idx(eid_to_fh, u_eid);
            const int32_t e_idx = extract_truth ? lookup_idx(eid_to_ev, u_eid) : -1;

            Gen5EventRow row;
            std::memset(&row, 0, sizeof(row));
            row.run_id = run_id;
            row.chunk_id = chunk_id;
            row.evt_id = local_eid;
            row.r_mod20 = r_mod20;
            row.first_scint_station = 54;
            row.first_si_plane = 15;
            row.cal_start_x_mm = static_cast<float>(geom.x_scint_center);
            row.cal_start_y_mm = static_cast<float>(geom.y_scint_center);
            row.cal_start_z_mm = static_cast<float>(geom.station_z_mm[0]);
            row.bg_proc_id = -1;
            row.tau_branch = -1;
            row.tau_decay_L3d_mm = -1.0f;
            row.tau_decay_dz_mm = -1.0f;
            row.charm_decay_L3d_mm = -1.0f;

            const uint64_t ev_seed = static_cast<uint64_t>(run_id) * 10000000ULL +
                                     static_cast<uint64_t>(chunk_id) * 2000ULL +
                                     static_cast<uint64_t>(local_eid);
            FastRng rng(ev_seed);

            // ---------------------------------------------------------------
            // A. Scintillator Digitization (causal 54-station, 14,400 PE sat)
            // ---------------------------------------------------------------
            active_bar_keys.clear();
            bar_pe_grid.fill(0);
            if (s_idx >= 0) {
                const auto& sc_pan = v_sc_pan[s_idx];
                const auto& sc_ish = v_sc_ish[s_idx];
                const auto& sc_row = v_sc_row[s_idx];
                const auto& sc_col = v_sc_col[s_idx];
                const auto& sc_npe = v_sc_npe[s_idx];
                const auto& sc_ht = v_sc_ht[s_idx];
                const size_t n_sc_raw = sc_pan.size();
                for (size_t k = 0; k < n_sc_raw; ++k) {
                    double npe_v = static_cast<double>(sc_npe[k]);
                    if (npe_v <= 0.0) continue;
                    int pan = sc_pan[k];
                    if (pan < 0 || pan >= N_PANELS) continue;
                    int ish = sc_ish[k];
                    int b_idx = (ish == 1) ? sc_row[k] : sc_col[k];
                    if (b_idx < 0 || b_idx >= N_BARS) continue;
                    int st = geom.panel_to_station[pan];
                    int view = geom.panel_to_view[pan];
                    if (st < 0 || st >= N_STATIONS) continue;
                    int key = (st * 2 + view) * N_BARS + b_idx;
                    if (bar_pe_grid[key] == 0) {
                        bar_pe_grid[key] = 1;
                        bar_npe_raw[key] = 0.0;
                        bar_tmin[key] = 1e18;
                        bar_edep_sum[key] = 0.0;
                        active_bar_keys.push_back(key);
                    }
                    bar_npe_raw[key] += npe_v;
                    if (std::isfinite(sc_ht[k]) && sc_ht[k] > -0.5) {
                        if (static_cast<double>(sc_ht[k]) < bar_tmin[key]) {
                            bar_tmin[key] = static_cast<double>(sc_ht[k]);
                        }
                    }
                    if (extract_truth) {
                        const auto& sc_edep = (*t_sc_edep)[s_idx];
                        if (k < sc_edep.size()) {
                            bar_edep_sum[key] += std::max(0.0, static_cast<double>(sc_edep[k]));
                        }
                    }
                }
            }

            std::sort(active_bar_keys.begin(), active_bar_keys.end());
            bar_pe_grid.fill(0);
            struct BarOut {
                uint8_t station;
                uint8_t view;
                uint8_t b_idx;
                uint16_t pe_sat;
                float t_corr;
                float e_tobit;
                float true_edep;
            };
            std::vector<BarOut> bars_out;
            bars_out.reserve(active_bar_keys.size());

            double pe_sum = 0.0, front_pe_sum = 0.0, tobit_sum = 0.0, true_edep_sum = 0.0;
            double wx_sum = 0.0, w_x = 0.0, wy_sum = 0.0, w_y = 0.0;
            double front_wx_sum = 0.0, front_w_x = 0.0;
            double st_pe[N_STATIONS] = {0.0};
            int n_sat = 0;

            for (int key : active_bar_keys) {
                // Provenance single-saturation guard (G1): skip 2nd SiPM saturation on 48a9e3d inputs!
                double npe_obs = input_already_saturated
                    ? std::rint(bar_npe_raw[key])
                    : std::rint(SIPM_NPIX * (1.0 - std::exp(-bar_npe_raw[key] / SIPM_NPIX)));
                if (npe_obs < 1.0) continue;
                uint16_t pe_u16 = static_cast<uint16_t>(std::clamp(npe_obs, 1.0, SIPM_NPIX));
                bar_pe_grid[key] = pe_u16;

                int st = key / (2 * N_BARS);
                int rem = key % (2 * N_BARS);
                int view = rem / N_BARS;
                int b_idx = rem % N_BARS;

                double frac = std::min(static_cast<double>(pe_u16) / SIPM_NPIX, 0.995);
                double pe_tobit = -SIPM_NPIX * std::log(1.0 - frac);
                double e_tobit = pe_tobit / SIPM_EFF_PE_PER_MEV;

                float t_corr = export_r3_uncapped ? -10.0f : -1.0f;
                if (pe_u16 >= 3 && bar_tmin[key] < 1e17) {
                    if (input_already_saturated) {
                        // 48a9e3d:ScintSD.cc:353-382 already applied Renyi 3rd-PE time + 0.15 ns TTS
                        t_corr = static_cast<float>(bar_tmin[key]);
                    } else {
                        t_corr = static_cast<float>(bar_tmin[key] - BC408_TAU_SCINT_NS / std::max<double>(pe_u16, SIPM_TIME_THR_PE));
                    }
                }

                if (pe_u16 >= static_cast<uint16_t>(SIPM_SAT_FLAG_PE)) ++n_sat;
                pe_sum += static_cast<double>(pe_u16);
                if (st <= 5) front_pe_sum += static_cast<double>(pe_u16);
                tobit_sum += e_tobit;
                st_pe[st] += static_cast<double>(pe_u16);
                if (extract_truth) true_edep_sum += bar_edep_sum[key];

                if (view == 0) {
                    wx_sum += static_cast<double>(pe_u16) * geom.bar_x_centers_mm[b_idx];
                    w_x += static_cast<double>(pe_u16);
                    if (st <= 5) {
                        front_wx_sum += static_cast<double>(pe_u16) * geom.bar_x_centers_mm[b_idx];
                        front_w_x += static_cast<double>(pe_u16);
                    }
                } else {
                    wy_sum += static_cast<double>(pe_u16) * geom.bar_y_centers_mm[b_idx];
                    w_y += static_cast<double>(pe_u16);
                }
                bars_out.push_back({
                    static_cast<uint8_t>(st),
                    static_cast<uint8_t>(view),
                    static_cast<uint8_t>(b_idx),
                    pe_u16,
                    t_corr,
                    static_cast<float>(e_tobit),
                    static_cast<float>(extract_truth ? bar_edep_sum[key] : 0.0)
                });
            }

            // Exact match to observable_router.py: first station with st_pe >= 15.0 PE (else 54)
            int16_t first_scint_st = 54;
            for (int s = 0; s < N_STATIONS; ++s) {
                if (st_pe[s] >= SCINT_STATION_ACTIVE_PE) {
                    first_scint_st = static_cast<int16_t>(s);
                    break;
                }
            }

            const bool have_scint_axis = (w_x > 10.0 && w_y > 10.0);
            const double axis_x_mm = have_scint_axis ? (wx_sum / w_x) : geom.x_scint_center;
            const double axis_y_mm = have_scint_axis ? (wy_sum / w_y) : geom.y_scint_center;

            row.first_scint_station = first_scint_st;
            row.n_active_bars = static_cast<int32_t>(bars_out.size());
            row.n_sat_bars = n_sat;
            row.scint_pe_sum = static_cast<float>(pe_sum);
            row.scint_front_pe_sum = static_cast<float>(front_pe_sum);
            row.scint_tobit_mev_sum = static_cast<float>(tobit_sum);
            row.cal_start_x_mm = static_cast<float>(axis_x_mm);
            row.cal_start_y_mm = static_cast<float>(axis_y_mm);
            if (first_scint_st < N_STATIONS) {
                row.cal_start_z_mm = static_cast<float>(geom.station_z_mm[first_scint_st]);
            }
            if (extract_truth) {
                row.true_bar_edep_mev_sum = static_cast<float>(true_edep_sum);
            }

            if (store_csr || export_r3_uncapped) {
                for (const auto& b : bars_out) {
                    res->bar_station.push_back(b.station);
                    // Canonical Gen6 linear40 encoding (0..39 X, 40..79 Y) in R3 mode;
                    // preserve legacy bit6 ((view << 6) | b_idx) for Gen5 backward compatibility.
                    res->bar_view_idx.push_back(
                        export_r3_uncapped
                            ? static_cast<uint8_t>(b.view * N_BARS + b.b_idx)
                            : static_cast<uint8_t>((b.view << 6) | b.b_idx)
                    );
                    res->bar_pe_sat.push_back(b.pe_sat);
                    res->bar_time_ns.push_back(b.t_corr);
                    if (store_csr) {
                        // Exact 3-channel DAMPE flanks matching observables_frontend.py (Gen5 CSR only)
                        uint32_t f_near = 0, f_far = 0, f_long = 0;
                        const int base_key = (static_cast<int>(b.station) * 2 + static_cast<int>(b.view)) * N_BARS;
                        for (int db : {-2, -1, 1, 2}) {
                            int nb = static_cast<int>(b.b_idx) + db;
                            if (nb >= 0 && nb < N_BARS) f_near += bar_pe_grid[base_key + nb];
                        }
                        for (int db : {-6, -5, -4, -3, 3, 4, 5, 6}) {
                            int nb = static_cast<int>(b.b_idx) + db;
                            if (nb >= 0 && nb < N_BARS) f_far += bar_pe_grid[base_key + nb];
                        }
                        for (int ds : {-1, 1}) {
                            int ns = static_cast<int>(b.station) + ds;
                            if (ns >= 0 && ns < N_STATIONS) {
                                int nbase = (ns * 2 + static_cast<int>(b.view)) * N_BARS;
                                for (int db = -2; db <= 2; ++db) {
                                    int nb = static_cast<int>(b.b_idx) + db;
                                    if (nb >= 0 && nb < N_BARS) f_long += bar_pe_grid[nbase + nb];
                                }
                            }
                        }
                        res->bar_flank_near_pe.push_back(static_cast<uint16_t>(std::min<uint32_t>(f_near, 65535U)));
                        res->bar_flank_far_pe.push_back(static_cast<uint16_t>(std::min<uint32_t>(f_far, 65535U)));
                        res->bar_flank_long_pe.push_back(static_cast<uint16_t>(std::min<uint32_t>(f_long, 65535U)));
                    }
                    if (extract_truth && store_csr_truth) {
                        res->bar_true_edep_mev.push_back(b.true_edep);
                    }
                }
            }

            // ---------------------------------------------------------------
            // B. Silicon Pixel Digitization + 8-Connected Clustering + Uncapped R3 / Gen5 4,096 Cap
            // ---------------------------------------------------------------
            raw_pix.clear();
            if (p_idx >= 0) {
                const auto& px_row = v_pix_row[p_idx];
                const auto& px_col = v_pix_col[p_idx];
                const auto& px_lay = v_pix_lay[p_idx];
                const auto& px_edep = v_pix_edep[p_idx];
                const size_t n_px_raw = px_row.size();
                raw_pix.reserve(n_px_raw);
                const bool have_pix_truth = want_pix_truth && ((*t_pix_ft)[p_idx].size() == n_px_raw);
                const bool have_pix_ptid = have_pix_truth && ((*t_pix_ptid)[p_idx].size() == n_px_raw);
                const bool have_pix_pdg = have_pix_truth && ((*t_pix_pdg)[p_idx].size() == n_px_raw);
                for (size_t k = 0; k < n_px_raw; ++k) {
                    uint32_t lay = px_lay[k];
                    uint32_t r = px_row[k];
                    uint32_t c = px_col[k];
                    if (lay >= static_cast<uint32_t>(geom.n_planes) ||
                        r >= static_cast<uint32_t>(geom.ny) ||
                        c >= static_cast<uint32_t>(geom.nx)) {
                        continue;
                    }
                    // Provenance single-ENC guard (G1): on 48a9e3d (input_already_has_enc == true),
                    // PixelSD.cc:191-224 already applied 10 e- ENC ONLY for the >=100 e- threshold
                    // check while writing NOISELESS edep (so genuine diffused edge pixels can have
                    // 0 < edep < 0.000360 MeV) and all 16,489 noiseless 0.000360 MeV dark pixels.
                    double e_noisy = input_already_has_enc
                        ? static_cast<double>(px_edep[k])
                        : (static_cast<double>(px_edep[k]) + rng.normal(PIXEL_ENC_MEV));
                    if (input_already_has_enc) {
                        if (e_noisy <= 0.0) continue;
                    } else {
                        if (e_noisy < PIXEL_THR_MEV) continue;
                    }
                    uint8_t orig = 4;
                    int32_t tid_v = 0;
                    int32_t ptid_v = -1;
                    int32_t pdg_v = 0;
                    if (have_pix_truth) {
                        tid_v = static_cast<int32_t>((*t_pix_tid)[p_idx][k]);
                        if (have_pix_ptid) {
                            ptid_v = static_cast<int32_t>((*t_pix_ptid)[p_idx][k]);
                        }
                        if (have_pix_pdg) {
                            pdg_v = (*t_pix_pdg)[p_idx][k];
                        }
                        if ((*t_pix_ft)[p_idx][k]) orig = 1;
                        else if ((*t_pix_fc)[p_idx][k]) orig = 2;
                        else if ((*t_pix_fe)[p_idx][k]) orig = 3;
                        else if (tid_v > 0 && tid_v <= 40) orig = 0;
                        else orig = 4;
                    }
                    raw_pix.push_back({
                        static_cast<uint8_t>(lay),
                        static_cast<uint16_t>(r),
                        static_cast<uint16_t>(c),
                        static_cast<float>(e_noisy),
                        orig,
                        tid_v,
                        ptid_v,
                        pdg_v
                    });
                }
            }

            cluster_pixels_8conn(
                raw_pix,
                geom,
                clusters,
                export_r3_uncapped ? &ev_r3_subpix : nullptr,
                export_r3_uncapped
            );

            // Optional disk dark-safe pre-filter in R3 mode (off by default so EDmamba sees all 16,489 dark hits)
            if (export_r3_uncapped && r3_dark_safe_filter) {
                clusters.erase(
                    std::remove_if(clusters.begin(), clusters.end(), [](const PixCluster& cl) {
                        return (cl.n_pix < 2) && (cl.edep_mip <= 0.24f);
                    }),
                    clusters.end()
                );
            }

            const int32_t n_raw_cl = static_cast<int32_t>(clusters.size());
            row.n_raw_clusters = n_raw_cl;

            // Gen5 legacy mode: axis-prioritized 4,096 retention; Gen6 R3 mode: 0.00% truncation (uncapped)!
            if ((!export_r3_uncapped) && (n_raw_cl > N_MAX_CLUSTERS)) {
                double ax = axis_x_mm, ay = axis_y_mm;
                if (!have_scint_axis && !clusters.empty()) {
                    std::vector<float> xs(clusters.size()), ys(clusters.size());
                    for (size_t k = 0; k < clusters.size(); ++k) { xs[k] = clusters[k].x_mm; ys[k] = clusters[k].y_mm; }
                    std::nth_element(xs.begin(), xs.begin() + xs.size() / 2, xs.end());
                    std::nth_element(ys.begin(), ys.begin() + ys.size() / 2, ys.end());
                    ax = xs[xs.size() / 2];
                    ay = ys[ys.size() / 2];
                }
                auto priority_key = [ax, ay](const PixCluster& cl) -> double {
                    double r_axis = std::hypot(cl.x_mm - ax, cl.y_mm - ay);
                    double front_bonus = (cl.plane <= 5) ? -300.0 : 0.0;
                    return r_axis + front_bonus - 2.0 * std::min<double>(cl.edep_mip, 5.0);
                };
                std::nth_element(
                    clusters.begin(),
                    clusters.begin() + N_MAX_CLUSTERS,
                    clusters.end(),
                    [&](const PixCluster& a, const PixCluster& b) {
                        return priority_key(a) < priority_key(b);
                    }
                );
                clusters.resize(N_MAX_CLUSTERS);
                std::sort(clusters.begin(), clusters.end(), [ax, ay](const PixCluster& a, const PixCluster& b) {
                    if (a.plane != b.plane) return a.plane < b.plane;
                    double ra = std::hypot(a.x_mm - ax, a.y_mm - ay);
                    double rb = std::hypot(b.x_mm - ax, b.y_mm - ay);
                    return ra < rb;
                });
            }

            row.n_kept_clusters = static_cast<int32_t>(clusters.size());
            int n_double_mip = 0;
            for (const auto& cl : clusters) {
                if (cl.edep_mip >= static_cast<float>(PIXEL_DOUBLE_MIP_THR)) ++n_double_mip;
                if (store_csr) {
                    res->pix_plane.push_back(cl.plane);
                    res->pix_row_q.push_back(cl.row_q);
                    res->pix_col_q.push_back(cl.col_q);
                    res->pix_n_pix.push_back(cl.n_pix);
                    res->pix_edep_mip.push_back(cl.edep_mip);
                    if (extract_truth && store_csr_truth) {
                        res->pix_origin.push_back(cl.origin);
                        res->pix_dom_tid.push_back(cl.dom_tid);
                        res->pix_parent_tid.push_back(cl.parent_tid);
                        res->pix_dom_pdg.push_back(cl.dom_pdg);
                    }
                }
                if (export_r3_uncapped) {
                    R3Cluster14B r3c{
                        cl.plane,
                        cl.peak_col,
                        cl.peak_row,
                        cl.dc_box,
                        cl.dr_box,
                        cl.emax_q,
                        cl.sig_c_q,
                        cl.sig_r_q,
                        cl.sig_cr_q,
                        cl.n_pix_peaks,
                        float32_to_fp16(std::max(0.0f, cl.edep_mip))
                    };
                    res->r3_clusters.push_back(r3c);
                    if (cl.subpix_count >= 2) {
                        for (uint8_t s = 0; s < cl.subpix_count; ++s) {
                            res->r3_raw_subpix.push_back(ev_r3_subpix[cl.subpix_offset + s]);
                        }
                    }
                    if ((!store_csr) && extract_truth && store_csr_truth) {
                        res->pix_origin.push_back(cl.origin);
                        res->pix_dom_tid.push_back(cl.dom_tid);
                        res->pix_parent_tid.push_back(cl.parent_tid);
                        res->pix_dom_pdg.push_back(cl.dom_pdg);
                    }
                }
            }
            row.pix_double_mip_frac = clusters.empty() ? 0.0f : static_cast<float>(n_double_mip) / static_cast<float>(clusters.size());

            const double front_scint_x_mm = (front_w_x > 0.0)
                ? (front_wx_sum / front_w_x)
                : std::numeric_limits<double>::quiet_NaN();
            const bool front_x_in_si = std::isfinite(front_scint_x_mm) && (front_scint_x_mm <= FRONT30_SCINT_X_MAX_MM);

            int16_t first_coinc_front = -1;
            int16_t n_coinc_unique_hits = 0;
            double coinc_med_y = std::numeric_limits<double>::quiet_NaN();
            std::array<int, N_TARGET_PLANES> sig_counts_per_plane;
            count_causal_front_si_coincidences_c(
                clusters,
                front_x_in_si,
                front_scint_x_mm,
                row.n_coinc_front_si_planes,
                row.n_coinc_front_pairs,
                n_coinc_unique_hits,
                first_coinc_front,
                coinc_med_y,
                row.first_si_plane,
                sig_counts_per_plane,
                row.legacy_obs_domain_id
            );

            // ---------------------------------------------------------------
            // C. Spectrometer Extraction (exact match to extract_spectrometer_p0)
            // ---------------------------------------------------------------
            struct SpecHit {
                uint8_t st;
                int8_t zone;
                float x, y;
                float r_bore;
            };
            std::vector<SpecHit> spec_hits;
            std::array<std::vector<SpecHit>, 3> inbore_by_st;
            int16_t n_inbore = 0, n_nonbore = 0;
            const bool do_spec_dedup = apply_spec_dedup_0p1mm || export_r3_uncapped;
            if (f_idx >= 0) {
                const auto& fh_tid = v_fh_tid[f_idx];
                const auto& fh_x = v_fh_x[f_idx];
                const auto& fh_y = v_fh_y[f_idx];
                const auto& fh_z = v_fh_z[f_idx];
                if (do_spec_dedup) {
                    struct DedupAccum {
                        double sx, sy;
                        int cnt;
                    };
                    std::array<std::vector<DedupAccum>, 3> dedup_st;
                    constexpr double r2_dedup = static_cast<double>(SPEC_DEDUP_RADIUS_MM) * static_cast<double>(SPEC_DEDUP_RADIUS_MM);
                    for (size_t k = 0; k < fh_tid.size(); ++k) {
                        int st = fh_tid[k];
                        if (st < 0 || st > 2) continue;
                        float hx = fh_x[k], hy = fh_y[k], hz = fh_z[k];
                        if (!std::isfinite(hx) || !std::isfinite(hy) || !std::isfinite(hz)) continue;
                        bool merged = false;
                        for (auto& acc : dedup_st[st]) {
                            double mx = acc.sx / acc.cnt;
                            double my = acc.sy / acc.cnt;
                            double dx = static_cast<double>(hx) - mx;
                            double dy = static_cast<double>(hy) - my;
                            if (dx * dx + dy * dy < r2_dedup) {
                                acc.sx += static_cast<double>(hx);
                                acc.sy += static_cast<double>(hy);
                                acc.cnt += 1;
                                merged = true;
                                break;
                            }
                        }
                        if (!merged) {
                            dedup_st[st].push_back({static_cast<double>(hx), static_cast<double>(hy), 1});
                        }
                    }
                    for (int st = 0; st < 3; ++st) {
                        for (const auto& acc : dedup_st[st]) {
                            float hx = static_cast<float>(acc.sx / acc.cnt);
                            float hy = static_cast<float>(acc.sy / acc.cnt);
                            float r_b = std::hypot(hx - static_cast<float>(MAGNET_BORE_X_MM),
                                                   hy - static_cast<float>(MAGNET_BORE_Y_MM));
                            int8_t zone = (r_b < static_cast<float>(IN_BORE_R_MAX_MM)) ? 1 :
                                          (r_b > static_cast<float>(NON_BORE_R_MIN_MM)) ? -1 : 0;
                            SpecHit sh{static_cast<uint8_t>(st), zone, hx, hy, r_b};
                            spec_hits.push_back(sh);
                            if (zone == 1) {
                                ++n_inbore;
                                inbore_by_st[st].push_back(sh);
                            } else if (zone == -1) {
                                ++n_nonbore;
                            }
                        }
                    }
                } else {
                    for (size_t k = 0; k < fh_tid.size(); ++k) {
                        int st = fh_tid[k];
                        if (st < 0 || st > 2) continue;
                        float hx = fh_x[k], hy = fh_y[k], hz = fh_z[k];
                        if (!std::isfinite(hx) || !std::isfinite(hy) || !std::isfinite(hz)) continue;
                        float r_b = std::hypot(hx - static_cast<float>(MAGNET_BORE_X_MM),
                                               hy - static_cast<float>(MAGNET_BORE_Y_MM));
                        int8_t zone = (r_b < static_cast<float>(IN_BORE_R_MAX_MM)) ? 1 :
                                      (r_b > static_cast<float>(NON_BORE_R_MIN_MM)) ? -1 : 0;
                        SpecHit sh{static_cast<uint8_t>(st), zone, hx, hy, r_b};
                        spec_hits.push_back(sh);
                        if (zone == 1) {
                            ++n_inbore;
                            inbore_by_st[st].push_back(sh);
                        } else if (zone == -1) {
                            ++n_nonbore;
                        }
                    }
                }
            }
            if (store_csr || export_r3_uncapped) {
                for (const auto& sh : spec_hits) {
                    res->spec_station.push_back(sh.st);
                    res->spec_zone.push_back(sh.zone);
                    res->spec_x_mm.push_back(sh.x);
                    res->spec_y_mm.push_back(sh.y);
                }
            }

            // Cap to 16 closest-to-bore-center hits per station (exact match to observables_frontend.py)
            for (int st = 0; st < 3; ++st) {
                auto& v = inbore_by_st[st];
                if (v.size() > 16) {
                    std::nth_element(v.begin(), v.begin() + 16, v.end(),
                        [](const SpecHit& a, const SpecHit& b) { return a.r_bore < b.r_bore; });
                    v.resize(16);
                }
            }
            struct InBoreTrk {
                double dx_abs;
                int i0, i1, i2;
                double sy;
                double p_gev;
                double q_sign;
            };
            std::vector<InBoreTrk> cand_trks;
            if (!inbore_by_st[0].empty() && !inbore_by_st[1].empty() && !inbore_by_st[2].empty()) {
                constexpr double alpha = (1237.4 - 47.4) / (2427.4 - 47.4); // 0.5
                for (size_t i0 = 0; i0 < inbore_by_st[0].size(); ++i0) {
                    for (size_t i2 = 0; i2 < inbore_by_st[2].size(); ++i2) {
                        double x1_pred = inbore_by_st[0][i0].x + alpha * (inbore_by_st[2][i2].x - inbore_by_st[0][i0].x);
                        double y1_pred = inbore_by_st[0][i0].y + alpha * (inbore_by_st[2][i2].y - inbore_by_st[0][i0].y);
                        double best_dx = 1e9;
                        int best_i1 = -1;
                        double best_sy = 0.0;
                        for (size_t i1 = 0; i1 < inbore_by_st[1].size(); ++i1) {
                            double dx = std::abs(inbore_by_st[1][i1].x - x1_pred);
                            double sy = inbore_by_st[1][i1].y - y1_pred;
                            if (dx < 3.0 && std::abs(sy) < 25.0 && dx < best_dx) {
                                best_dx = dx;
                                best_i1 = static_cast<int>(i1);
                                best_sy = sy;
                            }
                        }
                        if (best_i1 >= 0) {
                            double p_g = std::min(SAGITTA_CONST_GEV_MM / std::max(std::abs(best_sy), 0.042), 2400.0);
                            double qs = (best_sy >= 0.0) ? 1.0 : -1.0;
                            cand_trks.push_back({best_dx, static_cast<int>(i0), best_i1, static_cast<int>(i2), best_sy, p_g, qs});
                        }
                    }
                }
            }
            std::sort(cand_trks.begin(), cand_trks.end(), [](const InBoreTrk& a, const InBoreTrk& b) {
                return a.dx_abs < b.dx_abs;
            });
            std::vector<uint8_t> u0(inbore_by_st[0].size(), 0);
            std::vector<uint8_t> u1(inbore_by_st[1].size(), 0);
            std::vector<uint8_t> u2(inbore_by_st[2].size(), 0);
            std::vector<InBoreTrk> clean_trks;
            for (const auto& t : cand_trks) {
                if (u0[t.i0] || u1[t.i1] || u2[t.i2]) continue;
                u0[t.i0] = u1[t.i1] = u2[t.i2] = 1;
                clean_trks.push_back(t);
            }
            std::sort(clean_trks.begin(), clean_trks.end(), [](const InBoreTrk& a, const InBoreTrk& b) {
                return a.p_gev > b.p_gev;
            });

            row.n_inbore_hits = n_inbore;
            row.n_nonbore_hits = n_nonbore;
            row.n_inbore_tracks = static_cast<int16_t>(clean_trks.size());
            if (!clean_trks.empty()) {
                row.lead_inbore_p_gev = static_cast<float>(clean_trks[0].p_gev);
                row.lead_inbore_qp = static_cast<float>(clean_trks[0].q_sign / std::max(clean_trks[0].p_gev, 4.0));
                double best_p_sum = 0.0;
                for (size_t a = 0; a < clean_trks.size(); ++a) {
                    for (size_t b = a + 1; b < clean_trks.size(); ++b) {
                        if (clean_trks[a].q_sign * clean_trks[b].q_sign < 0.0) {
                            row.has_os_dimuon = 1;
                            best_p_sum = std::max(best_p_sum, clean_trks[a].p_gev + clean_trks[b].p_gev);
                        }
                    }
                }
                row.dimuon_p_sum_gev = static_cast<float>(best_p_sum);
            }

            // ---------------------------------------------------------------
            // D. Deterministic Causal 4-Regime Router (exact match to observable_router.py E5-B)
            // ---------------------------------------------------------------
            const bool coinc_y_in_si = std::isfinite(coinc_med_y) &&
                (coinc_med_y >= geom.py_min + FRONT30_SI_Y_MARGIN_MM) &&
                (coinc_med_y <= geom.py_max - FRONT30_SI_Y_MARGIN_MM);
            const bool has_front30_obs = (
                first_scint_st <= 5 &&
                front_pe_sum >= FRONT30_SCINT_MIN_PE &&
                front_x_in_si &&
                coinc_y_in_si &&
                row.n_coinc_front_si_planes >= FRONT30_COINC_MIN_PLANES &&
                row.n_coinc_front_pairs >= FRONT30_COINC_MIN_PAIRS &&
                n_coinc_unique_hits >= FRONT30_COINC_MIN_UNIQUE_HITS &&
                first_coinc_front >= 0
            );
            bool has_interm150_obs = false;
            if (!has_front30_obs && first_scint_st >= 6 && first_scint_st <= 51) {
                for (int k_idx = 0; k_idx < 6; ++k_idx) {
                    int s_inter = S_INTER_STATIONS[k_idx];
                    int si_pl = 6 + k_idx;
                    if (first_scint_st >= s_inter - INTERM_SCINT_MAX_DELTA_ST &&
                        first_scint_st <= s_inter + 2) {
                        int n_loc = sig_counts_per_plane[si_pl];
                        int n_nxt = sig_counts_per_plane[std::min(si_pl + 1, 11)];
                        if (n_loc >= INTERM_SI_MIN_CLUSTERS || (n_loc >= 1 && n_nxt >= 3)) {
                            has_interm150_obs = true;
                            break;
                        }
                    }
                }
            }
            const bool has_inbore_muon_obs = (row.n_inbore_tracks >= 1);
            const bool has_scintonly_obs = (!has_front30_obs && !has_interm150_obs);

            row.has_front30_obs = has_front30_obs ? 1 : 0;
            row.has_interm150_obs = has_interm150_obs ? 1 : 0;
            row.has_scintonly_obs = has_scintonly_obs ? 1 : 0;
            row.has_inbore_muon_obs = has_inbore_muon_obs ? 1 : 0;

            if (has_front30_obs) row.regime_obs_id = 0;
            else if (has_inbore_muon_obs) row.regime_obs_id = 3;
            else if (has_interm150_obs) row.regime_obs_id = 1;
            else row.regime_obs_id = 2;

            row.o_route_0 = has_front30_obs ? 1.0f : 0.0f;
            row.o_route_1 = has_interm150_obs ? 1.0f : 0.0f;
            row.o_route_2 = has_scintonly_obs ? 1.0f : 0.0f;
            row.o_route_3 = has_inbore_muon_obs ? 1.0f : 0.0f;
            row.o_route_4 = static_cast<float>(first_scint_st) / 54.0f;
            row.o_route_5 = static_cast<float>(row.first_si_plane) / 15.0f;
            row.o_route_6 = static_cast<float>(row.n_coinc_front_si_planes) / 6.0f;
            row.o_route_7 = static_cast<float>(std::log1p(front_pe_sum) / 12.0);

            row.is_empty = (row.n_kept_clusters == 0 && row.n_active_bars == 0 && spec_hits.empty()) ? 1 : 0;

            // ---------------------------------------------------------------
            // E. Training-Only Neutrino-Subtracted Truth Kinematics
            // ---------------------------------------------------------------
            if (extract_truth && e_idx >= 0 && static_cast<size_t>(e_idx) < ev_truth.size()) {
                const auto& ev = ev_truth[static_cast<size_t>(e_idx)];
                row.label_4 = label_4_run;
                row.tgt_z = static_cast<int16_t>(ev.tgtZ);
                row.is_w184 = (ev.tgtZ == 74) ? 1 : 0;
                row.init_e_gev = static_cast<float>(ev.initE * 1e-3);
                row.init_x_mm = static_cast<float>(ev.initX);
                row.init_y_mm = static_cast<float>(ev.initY);
                row.init_z_mm = static_cast<float>(ev.initZ);
                row.init_px_gev = static_cast<float>(ev.initPx * 1e-3);
                row.init_py_gev = static_cast<float>(ev.initPy * 1e-3);
                row.init_pz_gev = static_cast<float>(ev.initPz * 1e-3);
                row.region_true_id = true_geometric_region(geom, ev.initX, ev.initY, ev.initZ);

                const auto pr_it = prim_map.find(ev.evtID);
                const auto ch_it = charm_map.find(ev.evtID);
                bool has_charm = (ch_it != charm_map.end() && !ch_it->second.empty());
                if (!has_charm && pr_it != prim_map.end()) {
                    for (const auto& p : pr_it->second) {
                        if (is_charm_hadron_pdg(p.pdg)) { has_charm = true; break; }
                    }
                }
                row.charm_flag = has_charm ? 1 : 0;

                if (label_4_run == 0) row.bg_proc_id = has_charm ? 1 : 0;
                else if (label_4_run == 1) row.bg_proc_id = has_charm ? 3 : 2;
                else if (label_4_run == 3) row.bg_proc_id = 4;
                else row.bg_proc_id = -1;

                // Tau decay mode & visible tau daughters (exact match to truth_kinematics.py)
                double lep_px = 0.0, lep_py = 0.0, lep_pz = 0.0, lep_e = 0.0;
                double had_px = 0.0, had_py = 0.0, had_pz = 0.0, had_e = 0.0;
                int n_pi0 = 0;

                const auto t_it = tau_map.find(ev.evtID);
                int tau_mode = -1;
                if (label_4_run == 2 && t_it != tau_map.end() && !t_it->second.empty()) {
                    const auto& td = t_it->second;
                    row.has_true_sv = 1;
                    row.true_sv_x_mm = static_cast<float>(td[0].prod_x);
                    row.true_sv_y_mm = static_cast<float>(td[0].prod_y);
                    row.true_sv_z_mm = static_cast<float>(td[0].prod_z);
                    row.tau_decay_dz_mm = static_cast<float>(td[0].prod_z - ev.initZ);
                    row.tau_decay_L3d_mm = static_cast<float>(std::sqrt(
                        std::pow(td[0].prod_x - ev.initX, 2) +
                        std::pow(td[0].prod_y - ev.initY, 2) +
                        std::pow(td[0].prod_z - ev.initZ, 2)
                    ));
                    bool has_e = false, has_mu = false;
                    for (const auto& d : td) {
                        int ap = std::abs(d.pdg);
                        if (ap == 11) has_e = true;
                        if (ap == 13) has_mu = true;
                        if (ap == 111) ++n_pi0;
                        if (!is_neutrino_pdg(d.pdg)) {
                            lep_px += d.px; lep_py += d.py; lep_pz += d.pz;
                        }
                    }
                    lep_e = std::sqrt(lep_px * lep_px + lep_py * lep_py + lep_pz * lep_pz);
                    tau_mode = has_e ? 0 : (has_mu ? 1 : 2);
                    row.tau_branch = static_cast<int8_t>(tau_mode);
                    row.tau_branch_valid = 1;
                }

                // Exact 7-class label matching truth_kinematics.py
                if (label_4_run == 0) row.label_7 = 0;
                else if (label_4_run == 1) row.label_7 = (ev.fslPDG == -13) ? 2 : 1;
                else if (label_4_run == 2) row.label_7 = (tau_mode == 0) ? 3 : (tau_mode == 1) ? 4 : 5;
                else row.label_7 = 6;

                // Primaries split into leading primary lepton vs hadronic recoil
                if (pr_it != prim_map.end()) {
                    const auto& pv = pr_it->second;
                    int lead_lep_idx = -1;
                    if (std::abs(ev.fslPDG) == 11 || std::abs(ev.fslPDG) == 13 || std::abs(ev.fslPDG) == 15) {
                        double max_e = -1.0;
                        for (size_t k = 0; k < pv.size(); ++k) {
                            if (pv[k].pdg == ev.fslPDG && pv[k].e > max_e) {
                                max_e = pv[k].e;
                                lead_lep_idx = static_cast<int>(k);
                            }
                        }
                    }
                    for (size_t k = 0; k < pv.size(); ++k) {
                        if (is_neutrino_pdg(pv[k].pdg)) continue;
                        if (static_cast<int>(k) == lead_lep_idx) {
                            if (std::abs(ev.fslPDG) != 15) {
                                lep_px = pv[k].px; lep_py = pv[k].py; lep_pz = pv[k].pz; lep_e = pv[k].e;
                            }
                        } else {
                            had_px += pv[k].px; had_py += pv[k].py; had_pz += pv[k].pz; had_e += pv[k].e;
                            if (label_4_run != 2 && std::abs(pv[k].pdg) == 111) ++n_pi0;
                        }
                    }
                }

                // Subtract semileptonic charm decay neutrinos!
                double cnu_px = 0.0, cnu_py = 0.0, cnu_pz = 0.0;
                if (ch_it != charm_map.end() && !ch_it->second.empty()) {
                    const auto& cd = ch_it->second;
                    bool got_c_sv = false;
                    for (const auto& d : cd) {
                        if (!got_c_sv && std::abs(d.prod_z) < 9000.0) {
                            got_c_sv = true;
                            row.charm_decay_L3d_mm = static_cast<float>(std::sqrt(
                                std::pow(d.prod_x - ev.initX, 2) +
                                std::pow(d.prod_y - ev.initY, 2) +
                                std::pow(d.prod_z - ev.initZ, 2)
                            ));
                            if (!row.has_true_sv) {
                                row.has_true_sv = 1;
                                row.true_sv_x_mm = static_cast<float>(d.prod_x);
                                row.true_sv_y_mm = static_cast<float>(d.prod_y);
                                row.true_sv_z_mm = static_cast<float>(d.prod_z);
                            }
                        }
                        if (is_neutrino_pdg(d.pdg)) {
                            cnu_px += d.px; cnu_py += d.py; cnu_pz += d.pz;
                            row.has_semilep_charm_nu = 1;
                        }
                    }
                    if (row.has_semilep_charm_nu) {
                        double cnu_p = std::sqrt(cnu_px * cnu_px + cnu_py * cnu_py + cnu_pz * cnu_pz);
                        had_px -= cnu_px;
                        had_py -= cnu_py;
                        had_pz -= cnu_pz;
                        had_e = std::max(0.0, had_e - cnu_p);
                        row.charm_nu_pt_gev = static_cast<float>(std::hypot(cnu_px, cnu_py));
                        row.charm_nu_e_gev = static_cast<float>(cnu_p);
                    }
                }

                const double vis_px = lep_px + had_px;
                const double vis_py = lep_py + had_py;
                const double vis_pz = lep_pz + had_pz;
                const double vis_pt = std::hypot(vis_px, vis_py);

                row.true_n_pi0 = static_cast<int16_t>(n_pi0);
                row.true_p_vis_x_gev = static_cast<float>(vis_px);
                row.true_p_vis_y_gev = static_cast<float>(vis_py);
                row.true_p_vis_z_gev = static_cast<float>(vis_pz);
                row.true_e_vis_gev = static_cast<float>(lep_e + had_e);
                row.true_pt_vis_gev = static_cast<float>(vis_pt);
                row.true_pt_miss_gev = static_cast<float>(vis_pt); // Beam along +z -> exact match to truth_kinematics.py
                row.true_e_had_gev = static_cast<float>(had_e);
                row.true_e_lep_gev = static_cast<float>(lep_e);

                double pt_l = std::hypot(lep_px, lep_py);
                double pt_h = std::hypot(had_px, had_py);
                if (pt_l > 1e-4 && pt_h > 1e-4) {
                    row.true_nomad_cos_philH = static_cast<float>(
                        std::clamp((lep_px * had_px + lep_py * had_py) / (pt_l * pt_h), -1.0, 1.0)
                    );
                } else {
                    row.true_nomad_cos_philH = 0.0f;
                }
                res->sig44_label.push_back(compute_sig44_label(row, ev.fslPDG));
            } else if (extract_truth) {
                // Missing event-tree truth sentinel (255 = ignore_index; never collides with class 0!)
                res->sig44_label.push_back(255);
            }

            res->events.push_back(row);
            res->ev_sim_diffusion_um.push_back(sim_diffusion_um);
            res->ev_mc_provenance_id.push_back(prov_id);
            res->pix_indptr.push_back(static_cast<uint32_t>(res->pix_plane.size()));
            res->bar_indptr.push_back(static_cast<uint32_t>(res->bar_station.size()));
            res->spec_indptr.push_back(static_cast<uint32_t>(res->spec_station.size()));
            if (export_r3_uncapped) {
                res->r3_ev_cl_ptr.push_back(static_cast<int64_t>(res->r3_clusters.size()));
                res->r3_ev_raw_ptr.push_back(static_cast<int64_t>(res->r3_raw_subpix.size()));
            }
        }

        res->status = 0;
    } catch (const std::exception& ex) {
        res->status = -1;
        res->error_msg = ex.what();
    } catch (...) {
        res->status = -2;
        res->error_msg = "Unknown C++ exception during RDataFrame extraction";
    }
    return res;
}

} // namespace gen5

// ---------------------------------------------------------------------------
// Exported C ABI for zero-overhead Python ctypes integration
// Define GEN5_RDF_IMPLEMENTATION in exactly one translation unit to compile .so
// ---------------------------------------------------------------------------
#ifdef GEN5_RDF_IMPLEMENTATION
#define GEN5_API __attribute__((visibility("default")))
extern "C" {

GEN5_API void gen5_init_mt(int32_t n_threads) {
    static std::once_flag mt_flag;
    std::call_once(mt_flag, [n_threads]() {
        if (n_threads > 1) {
            ROOT::EnableImplicitMT(static_cast<unsigned int>(n_threads));
        } else {
            ROOT::EnableThreadSafety();
        }
    });
}

GEN5_API void* gen5_extract_chunk(
    const char* root_path,
    const gen5::Gen5GeomC* geom,
    int32_t extract_truth,
    int32_t store_csr,
    int32_t store_csr_truth,
    int32_t allow_holdout,
    const int32_t* sel_evt_ids,
    int32_t n_sel_evts
) {
    std::vector<int32_t> sel_vec;
    const std::vector<int32_t>* sel_ptr = nullptr;
    if (sel_evt_ids != nullptr && n_sel_evts > 0) {
        sel_vec.assign(sel_evt_ids, sel_evt_ids + n_sel_evts);
        sel_ptr = &sel_vec;
    }
    auto res = gen5::extract_single_chunk_rdf(
        std::string(root_path),
        *geom,
        extract_truth != 0,
        store_csr != 0,
        store_csr_truth != 0,
        allow_holdout != 0,
        sel_ptr
    );
    return static_cast<void*>(res.release());
}

GEN5_API void gen5_free_result(void* handle) {
    delete static_cast<gen5::Gen5ChunkResult*>(handle);
}

GEN5_API int32_t gen5_result_status(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->status;
}

GEN5_API const char* gen5_result_error(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->error_msg.c_str();
}

GEN5_API int64_t gen5_event_row_size() {
    return static_cast<int64_t>(sizeof(gen5::Gen5EventRow));
}

GEN5_API int64_t gen5_n_events(const void* handle) {
    return static_cast<int64_t>(static_cast<const gen5::Gen5ChunkResult*>(handle)->events.size());
}

GEN5_API const void* gen5_events_ptr(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->events;
    return v.empty() ? nullptr : static_cast<const void*>(v.data());
}

GEN5_API int64_t gen5_n_pix(const void* handle) {
    return static_cast<int64_t>(static_cast<const gen5::Gen5ChunkResult*>(handle)->pix_plane.size());
}
GEN5_API const uint32_t* gen5_pix_indptr(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->pix_indptr.data();
}
GEN5_API const uint8_t* gen5_pix_plane(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->pix_plane.data();
}
GEN5_API const uint16_t* gen5_pix_row_q(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->pix_row_q.data();
}
GEN5_API const uint16_t* gen5_pix_col_q(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->pix_col_q.data();
}
GEN5_API const uint8_t* gen5_pix_n_pix(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->pix_n_pix.data();
}
GEN5_API const float* gen5_pix_edep_mip(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->pix_edep_mip.data();
}
GEN5_API const uint8_t* gen5_pix_origin(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->pix_origin;
    return v.empty() ? nullptr : v.data();
}
GEN5_API const int32_t* gen5_pix_dom_tid(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->pix_dom_tid;
    return v.empty() ? nullptr : v.data();
}

GEN5_API int64_t gen5_n_bars(const void* handle) {
    return static_cast<int64_t>(static_cast<const gen5::Gen5ChunkResult*>(handle)->bar_station.size());
}
GEN5_API const uint32_t* gen5_bar_indptr(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->bar_indptr.data();
}
GEN5_API const uint8_t* gen5_bar_station(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->bar_station.data();
}
GEN5_API const uint8_t* gen5_bar_view_idx(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->bar_view_idx.data();
}
GEN5_API const uint16_t* gen5_bar_pe_sat(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->bar_pe_sat.data();
}
GEN5_API const float* gen5_bar_time_ns(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->bar_time_ns.data();
}
GEN5_API const uint16_t* gen5_bar_flank_near_pe(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->bar_flank_near_pe.data();
}
GEN5_API const uint16_t* gen5_bar_flank_far_pe(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->bar_flank_far_pe.data();
}
GEN5_API const uint16_t* gen5_bar_flank_long_pe(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->bar_flank_long_pe.data();
}
GEN5_API const float* gen5_bar_true_edep_mev(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->bar_true_edep_mev;
    return v.empty() ? nullptr : v.data();
}

GEN5_API int64_t gen5_n_spec(const void* handle) {
    return static_cast<int64_t>(static_cast<const gen5::Gen5ChunkResult*>(handle)->spec_station.size());
}
GEN5_API const uint32_t* gen5_spec_indptr(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->spec_indptr.data();
}
GEN5_API const uint8_t* gen5_spec_station(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->spec_station.data();
}
GEN5_API const int8_t* gen5_spec_zone(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->spec_zone.data();
}
GEN5_API const float* gen5_spec_x_mm(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->spec_x_mm.data();
}
GEN5_API const float* gen5_spec_y_mm(const void* handle) {
    return static_cast<const gen5::Gen5ChunkResult*>(handle)->spec_y_mm.data();
}

// ---------------------------------------------------------------------------
// Gen6 Priority-#1 Lossless R3 & Provenance-Guarded C ABI Extensions
// ---------------------------------------------------------------------------
GEN5_API void* gen6_extract_chunk(
    const char* root_path,
    const gen5::Gen5GeomC* geom,
    int32_t extract_truth,
    int32_t store_csr,
    int32_t store_csr_truth,
    int32_t allow_holdout,
    const int32_t* sel_evt_ids,
    int32_t n_sel_evts,
    int32_t input_already_saturated,
    int32_t input_already_has_enc,
    float sim_diffusion_um,
    int32_t export_r3_uncapped,
    int32_t apply_spec_dedup_0p1mm,
    int32_t r3_dark_safe_filter
) {
    std::vector<int32_t> sel_vec;
    const std::vector<int32_t>* sel_ptr = nullptr;
    if (sel_evt_ids != nullptr && n_sel_evts > 0) {
        sel_vec.assign(sel_evt_ids, sel_evt_ids + n_sel_evts);
        sel_ptr = &sel_vec;
    }
    auto res = gen5::extract_single_chunk_rdf(
        std::string(root_path),
        *geom,
        extract_truth != 0,
        store_csr != 0,
        store_csr_truth != 0,
        allow_holdout != 0,
        sel_ptr,
        input_already_saturated != 0,
        input_already_has_enc != 0,
        sim_diffusion_um,
        export_r3_uncapped != 0,
        apply_spec_dedup_0p1mm != 0,
        r3_dark_safe_filter != 0,
        true  // gen6_mode: blocks retired r==15, r==13, and r==12 unless allow_holdout
    );
    return static_cast<void*>(res.release());
}

GEN5_API int64_t gen6_r3_cluster_size() {
    return static_cast<int64_t>(sizeof(gen5::R3Cluster14B));
}
GEN5_API int64_t gen6_r3_subpix_size() {
    return static_cast<int64_t>(sizeof(gen5::R3SubPix4B));
}
GEN5_API int64_t gen6_n_r3_clusters(const void* handle) {
    return static_cast<int64_t>(static_cast<const gen5::Gen5ChunkResult*>(handle)->r3_clusters.size());
}
GEN5_API const void* gen6_r3_clusters_ptr(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->r3_clusters;
    return v.empty() ? nullptr : static_cast<const void*>(v.data());
}
GEN5_API const int64_t* gen6_r3_ev_cl_ptr(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->r3_ev_cl_ptr;
    return v.empty() ? nullptr : v.data();
}
GEN5_API int64_t gen6_n_r3_subpix(const void* handle) {
    return static_cast<int64_t>(static_cast<const gen5::Gen5ChunkResult*>(handle)->r3_raw_subpix.size());
}
GEN5_API const void* gen6_r3_subpix_ptr(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->r3_raw_subpix;
    return v.empty() ? nullptr : static_cast<const void*>(v.data());
}
GEN5_API const int64_t* gen6_r3_ev_raw_ptr(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->r3_ev_raw_ptr;
    return v.empty() ? nullptr : v.data();
}
GEN5_API const int32_t* gen6_pix_parent_tid(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->pix_parent_tid;
    return v.empty() ? nullptr : v.data();
}
GEN5_API const int32_t* gen6_pix_dom_pdg(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->pix_dom_pdg;
    return v.empty() ? nullptr : v.data();
}
GEN5_API const uint8_t* gen6_sig44_label(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->sig44_label;
    return v.empty() ? nullptr : v.data();
}
GEN5_API const float* gen6_ev_sim_diffusion_um(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->ev_sim_diffusion_um;
    return v.empty() ? nullptr : v.data();
}
GEN5_API const uint8_t* gen6_ev_mc_provenance_id(const void* handle) {
    const auto& v = static_cast<const gen5::Gen5ChunkResult*>(handle)->ev_mc_provenance_id;
    return v.empty() ? nullptr : v.data();
}

} // extern "C"
#endif // GEN5_RDF_IMPLEMENTATION
